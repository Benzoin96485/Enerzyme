"""Compare repeated fits of two fixed designs on one held-out protocol."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from statistics import median

from enerzyme.diagnostics import compare_assessments
from enerzyme.diagnostics.assessment import _normalization_keys, _unused_normalization

_NO_PARAMETERS = sha256().hexdigest()


def _units(report, metrics, common):
    """Keep the conversions consistent with all fits of this design."""
    stats = report["model"].get("normalization", {})
    units, consistent = [], True
    for key, name in _normalization_keys(report, metrics):
        value = report.get(key)
        # Reports store the resolved number. A scale of 1 can also match
        # this fit's std, so a pairwise check against this fit is ambiguous.
        label = name if name in stats and value == stats[name] else value
        choices = {value, label}
        if remaining := common.get(key, choices) & choices:
            common[key] = remaining
        else:
            consistent = False
        units.append(label)
    return units, consistent


def summarize(pairs, metrics, *, require_provenance=False):
    """Keep failed budgets visible. Optionally require all recorded provenance checks."""
    runs, problems = {}, {}
    first, seen, parameter_runs = {}, {}, {}
    seeds = {"baseline": set(), "candidate": set()}
    common_units = {side: {} for side in seeds}
    trajectory_metrics = {k for k in metrics if k.startswith(("contact_", "swap_"))}
    needs_sample = bool(set(metrics) - trajectory_metrics)
    needs_labels = bool(set(metrics) & {"energy_mae_per_atom", "force_mae", "stress_mae"})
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
            cast = report.get("sample", {}).get("policy_input_graph_matches", {})
            if needs_sample and (any(policy.values()) or any(reordered.values()) or any(cast.values())):
                problems[f"{key}.{side}"] = "Evaluation graphs overlap precision or fusion policy checks."
            if needs_sample and any(matches.values()):
                problems[f"{key}.{side}"] = "Evaluation IDs overlap the recorded training or validation set."
            if trajectory_metrics and any(trajectory.values()):
                problems[f"{key}.{side}"] = "Trajectory IDs overlap the recorded training or validation set."
            if seed is not None:
                if type(seed) is not int or seed in seeds[side]:
                    problems[f"{key}.{side}"] = "Invalid or repeated fit seed on this side."
                seeds[side].add(seed)
            digest = model.get("tensors_sha256")
            parameters = model.get("parameters_sha256")
            units, consistent = _units(report, metrics, common_units[side])
            row[side] = dict(
                status=report["status"], tensors_sha256=digest,
                fit=fit, fit_id_matches=matches, trajectory_fit_id_matches=trajectory,
                policy_graph_matches=policy, policy_reordered_graph_matches=reordered,
                policy_input_graph_matches=cast, units=units,
                **{k: report.get(k, []) for k in ("exceeded", "invalid", "review", "missing")},
            )
            if not digest or model.get("weights", "").startswith("untrained"):
                problems[f"{key}.{side}"] = "Need checkpoint tensors."
            elif model.get("weights_changed"):
                problems[f"{key}.{side}"] = "Weights changed after loading. Reload the matching checkpoint."
            elif fit.get("train_valid_overlap"):
                problems[f"{key}.{side}"] = "Training and validation IDs overlap."
            elif needs_labels and report.get("sample", {}).get("label_errors") != "measured":
                problems[f"{key}.{side}"] = "Need measured label errors."
            elif seen.setdefault(digest, key) != key:
                problems[f"{key}.{side}"] = "Repeated weights across pairs."
            # Recalibrating running statistics changes the combined digest
            # without fitting new parameters. Keep the old check for legacy reports.
            elif (parameters and parameters != _NO_PARAMETERS
                  and parameter_runs.setdefault(parameters, key) != key):
                problems[f"{key}.{side}"] = "Repeated parameters across pairs despite changed buffers."
            if report.get("invalid") or report.get("missing"):
                problems[f"{key}.{side}"] = "Invalid or missing measurements."
            ref = first.setdefault(side, report)
            if not (model.get("config_sha256") or (model.get("program_sha256") and model.get("options_sha256"))):
                problems[f"{key}.{side}"] = "Missing model definition. Reassess with this version."
            definition = ("definition_sha256" if model.get("definition_sha256")
                          and ref["model"].get("definition_sha256") else "config_sha256")
            if (ref["trainable_parameters"] != report["trainable_parameters"]
                    or not consistent
                    or any(ref["model"].get(k) != model.get(k) for k in
                           ("architecture", definition, "program_sha256", "options_sha256",
                            "dispatch_sha256", "ff_id", "block_backend", "test_mode", "weights"))):
                problems[f"{key}.{side}"] = "Model definition, weight selection or unit conversion changed."
        left, right = (row[s]["fit"] for s in ("baseline", "candidate"))
        # A shared checkpoint can measure an intervention. Its delta is
        # not evidence from fitting both designs independently.
        row["same_tensors"] = row["baseline"]["tensors_sha256"] == row["candidate"]["tensors_sha256"]
        row["unverified"] = []
        for field in ("seed", "train", "valid"):
            if left.get(field) is None or right.get(field) is None:
                row["unverified"].append(field)
            elif left[field] != right[field]:
                problems[key] = f"Checkpoint {field} differs within this pair."
        if (all("train" in fit and "valid" in fit for fit in (left, right))
                and any("train_valid_overlap" not in fit for fit in (left, right))):
            row["unverified"].append("split_disjointness")
        if needs_sample and not all({"train", "valid"} <= row[side]["fit_id_matches"].keys() for side in seeds):
            row["unverified"].append("held_out_ids")
        if trajectory_metrics and not all({"train", "valid"} <= row[s]["trajectory_fit_id_matches"].keys()
                                          for s in seeds):
            row["unverified"].append("trajectory_ids")
        for side, report, other in (("baseline", before, after), ("candidate", after, before)):
            for stat in _unused_normalization(report, metrics):
                row["unverified"].append(f"{side}.unused_{stat}")
                keyname, flag, default = (("energy_scale", "--energy-scale", 1) if stat == "std" else
                                          ("energy_shift", "--energy-shift", 0))
                if stat in other["model"].get("normalization", {}) and other.get(keyname, default) != default:
                    problems.setdefault(f"{key}.{side}", f"Unused checkpoint {stat} on only this side. "
                                        f"Check {flag} {stat} or specify {flag} {default} if already converted.")
            if trajectory_metrics and (report.get("precision_policy") or report.get("fusion_policy")):
                row["unverified"].append(f"{side}.trajectory_policy_graphs")
            if needs_sample and report.get("fusion_inputs_unverified"):
                row["unverified"].append(f"{side}.fusion_graphs")
            if needs_sample and report.get("precision_policy") and "calibration" not in row[side]["policy_graph_matches"]:
                row["unverified"].append(f"{side}.policy_graphs")
        try:
            # Validate the same experimental setting across and within pairs.
            compare_assessments(first["baseline"], before)
            compare_assessments(first["candidate"], after)
            comparison = compare_assessments(before, after)
        except ValueError as error:
            problems[key] = str(error)
            continue
        if parts := comparison.get("same_tensors"):
            row.update(same_parameters=parts["parameters"], same_buffers=parts["buffers"])
        else:
            row["unverified"].append("parameter_identity")
        delta = comparison["candidate_minus_baseline"]
        missing = sorted(set(metrics) - delta.keys())
        if missing:
            problems[key] = f"Missing metrics {missing}."
            continue
        row["delta"] = {m: delta[m] for m in metrics}
        if require_provenance and row["unverified"]:
            problems.setdefault(key, "Unverified " + ", ".join(row["unverified"]) + ".")
    if not runs or not metrics:
        raise ValueError("Supply pairs and the metrics to compare.")
    same = {r["same_tensors"] for r in runs.values()}
    if len(same) > 1 or len({r["same_parameters"] for r in runs.values() if "same_parameters" in r}) > 1:
        problems["weights"] = "Separate unchanged tensors, buffer-only changes and distinct parameter sets."
    summary = {}
    if not problems:
        for name in metrics:
            values = [r["delta"][name] for r in runs.values()]
            summary[name] = dict(median_delta=median(values), minimum=min(values), maximum=max(values),
                                 lower=sum(v < 0 for v in values), tied=values.count(0),
                                 higher=sum(v > 0 for v in values))
    relation = ("shared" if True in same else "different") if len(same) == 1 else "mixed"
    return dict(pairs=runs, incomplete=problems, summary=summary, tensors_within_pairs=relation)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metrics", nargs="+")
    parser.add_argument("--require-provenance", action="store_true",
                        help="Withhold the summary and exit 1 if any pair lists unverified evidence.")
    parser.add_argument("--pair", action="append", nargs=3, metavar=("ID", "BASE", "CANDIDATE"), required=True)
    args = parser.parse_args(argv)
    pairs = ((key, json.loads(Path(a).read_text()), json.loads(Path(b).read_text())) for key, a, b in args.pair)
    try:
        result = summarize(pairs, args.metrics, require_provenance=args.require_provenance)
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2, allow_nan=False))
    return int(bool(result["incomplete"]))


if __name__ == "__main__":
    raise SystemExit(main())
