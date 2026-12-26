"""Compare repeated fits of two fixed designs on one held-out protocol."""

import argparse
import json
from pathlib import Path
from statistics import median

from enerzyme.diagnostics import compare_assessments


def summarize(pairs, metrics):
    """Keep failed budgets visible and withhold aggregates for incomplete comparisons."""
    runs, problems = {}, {}
    first, seen = {}, {"baseline": set(), "candidate": set()}
    for key, before, after in pairs:
        key = str(key)
        if key in runs:
            raise ValueError(f"Duplicate pair {key}.")
        row = runs[key] = {}
        for side, report in (("baseline", before), ("candidate", after)):
            model = report["model"]
            digest = model.get("tensors_sha256")
            row[side] = dict(
                status=report["status"], tensors_sha256=digest,
                **{k: report.get(k, []) for k in ("exceeded", "invalid", "review", "missing")},
            )
            if report.get("sample", {}).get("label_errors") != "measured" or not digest:
                problems[f"{key}.{side}"] = "Need checkpoint tensors and measured label errors."
            elif digest in seen[side]:
                problems[f"{key}.{side}"] = "Repeated weights on this side."
            seen[side].add(digest)
            if report.get("invalid") or report.get("missing"):
                problems[f"{key}.{side}"] = "Invalid or missing measurements."
            ref = first.setdefault(side, report)
            if not (model.get("config_sha256") or (model.get("program_sha256") and model.get("options_sha256"))):
                problems[f"{key}.{side}"] = "Missing model definition. Reassess with this version."
            if (ref["trainable_parameters"] != report["trainable_parameters"]
                    or any(ref["model"].get(k) != model.get(k) for k in
                           ("architecture", "config_sha256", "program_sha256", "options_sha256",
                            "ff_id", "block_backend", "test_mode", "weights"))):
                problems[f"{key}.{side}"] = "Model definition or weight selection changed."
        try:
            # Validate the same experimental setting across and within pairs.
            compare_assessments(first["baseline"], before)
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
