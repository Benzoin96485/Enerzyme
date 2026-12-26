"""Compare repeated fits of two fixed designs on one held-out protocol."""

import argparse
import json
from pathlib import Path
from statistics import median

from enerzyme.diagnostics import compare_assessments


def _units(report):
    """Allow run-specific normalization, but catch a dropped conversion within a design."""
    stats = report["model"].get("normalization", {})
    keys = [("energy_scale", "std")]
    if "energy_mae_per_atom" in report["metrics"]:
        keys.append(("energy_shift", "mean"))
    return [name if name in stats and report.get(k) == stats[name] else report.get(k) for k, name in keys]


def summarize(pairs, metrics):
    """Keep failed budgets visible and withhold aggregates for incomplete comparisons."""
    runs, problems = {}, {}
    first, seen = {}, {"baseline": set(), "candidate": set()}
    seeds = {"baseline": set(), "candidate": set()}
    trajectory_metrics = {k for k in metrics if k.startswith(("contact_", "swap_"))}
    needs_sample = bool(set(metrics) - trajectory_metrics)
    for key, before, after in pairs:
        key = str(key)
        if key in runs:
            raise ValueError(f"Duplicate pair {key}.")
        row = runs[key] = {}
        for side, report in (("baseline", before), ("candidate", after)):
            model = report["model"]
            fit = model.get("fit", {})
            seed = fit.get("seed")
            matches = report.get("sample", {}).get("fit_id_matches", {})
            trajectory = report.get("contacts", report.get("swaps", {})).get("fit_id_matches", {})
            policy = report.get("sample", {}).get("policy_graph_matches", {})
            reordered = report.get("sample", {}).get("policy_reordered_graph_matches", {})
            if any(policy.values()) or any(reordered.values()):
                problems[f"{key}.{side}"] = "Evaluation graphs overlap precision selection or validation."
            if needs_sample and any(matches.values()):
                problems[f"{key}.{side}"] = "Evaluation IDs overlap the recorded training or validation set."
            if trajectory_metrics and any(trajectory.values()):
                problems[f"{key}.{side}"] = "Trajectory IDs overlap the recorded training or validation set."
            if seed is not None:
                if type(seed) is not int or seed in seeds[side]:
                    problems[f"{key}.{side}"] = "Invalid or repeated fit seed on this side."
                seeds[side].add(seed)
            digest = model.get("tensors_sha256")
            row[side] = dict(
                status=report["status"], tensors_sha256=digest,
                fit=fit, fit_id_matches=matches, trajectory_fit_id_matches=trajectory,
                policy_graph_matches=policy, policy_reordered_graph_matches=reordered, units=_units(report),
                **{k: report.get(k, []) for k in ("exceeded", "invalid", "review", "missing")},
            )
            if not digest or model.get("weights", "").startswith("untrained"):
                problems[f"{key}.{side}"] = "Need checkpoint tensors."
            elif model.get("weights_changed"):
                problems[f"{key}.{side}"] = "Weights changed after loading. Reload the matching checkpoint."
            elif needs_sample and report.get("sample", {}).get("label_errors") != "measured":
                problems[f"{key}.{side}"] = "Need measured label errors."
            elif digest in seen[side]:
                problems[f"{key}.{side}"] = "Repeated weights on this side."
            seen[side].add(digest)
            if report.get("invalid") or report.get("missing"):
                problems[f"{key}.{side}"] = "Invalid or missing measurements."
            ref = first.setdefault(side, report)
            if not (model.get("config_sha256") or (model.get("program_sha256") and model.get("options_sha256"))):
                problems[f"{key}.{side}"] = "Missing model definition. Reassess with this version."
            if (ref["trainable_parameters"] != report["trainable_parameters"]
                    or _units(ref) != _units(report)
                    or any(ref["model"].get(k) != model.get(k) for k in
                           ("architecture", "config_sha256", "program_sha256", "options_sha256",
                            "ff_id", "block_backend", "test_mode", "weights"))):
                problems[f"{key}.{side}"] = "Model definition, weight selection or unit conversion changed."
        left, right = (row[s]["fit"] for s in ("baseline", "candidate"))
        row["unverified"] = []
        for field in ("seed", "train", "valid"):
            if left.get(field) is None or right.get(field) is None:
                row["unverified"].append(field)
            elif left[field] != right[field]:
                problems[key] = f"Checkpoint {field} differs within this pair."
        if needs_sample and not all({"train", "valid"} <= row[side]["fit_id_matches"].keys() for side in seeds):
            row["unverified"].append("held_out_ids")
        if trajectory_metrics and not all({"train", "valid"} <= row[s]["trajectory_fit_id_matches"].keys()
                                          for s in seeds):
            row["unverified"].append("trajectory_ids")
        for side, report in (("baseline", before), ("candidate", after)):
            if report.get("precision_policy") and not row[side]["policy_graph_matches"]:
                row["unverified"].append(f"{side}.policy_graphs")
        try:
            # Validate the same experimental setting across and within pairs.
            compare_assessments(first["baseline"], before)
            compare_assessments(first["candidate"], after)
            comparison = compare_assessments(before, after)
        except ValueError as error:
            problems[key] = str(error)
            continue
        delta = comparison["candidate_minus_baseline"]
        missing = sorted(set(metrics) - delta.keys())
        if missing:
            problems[key] = f"Missing metrics {missing}."
            continue
        row["delta"] = {m: delta[m] for m in metrics}
    if not runs or not metrics:
        raise ValueError("Supply pairs and the metrics to compare.")
    summary = {}
    if not problems:
        for name in metrics:
            values = [r["delta"][name] for r in runs.values()]
            summary[name] = dict(median_delta=median(values), minimum=min(values), maximum=max(values),
                                 lower=sum(v < 0 for v in values), tied=values.count(0),
                                 higher=sum(v > 0 for v in values))
    return dict(pairs=runs, incomplete=problems, summary=summary)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metrics", nargs="+")
    parser.add_argument("--pair", action="append", nargs=3, metavar=("ID", "BASE", "CANDIDATE"), required=True)
    args = parser.parse_args(argv)
    pairs = ((key, json.loads(Path(a).read_text()), json.loads(Path(b).read_text())) for key, a, b in args.pair)
    try:
        result = summarize(pairs, args.metrics)
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2, allow_nan=False))
    return int(bool(result["incomplete"]))


if __name__ == "__main__":
    raise SystemExit(main())
