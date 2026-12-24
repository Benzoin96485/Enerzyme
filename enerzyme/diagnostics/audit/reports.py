"""Summarize results saved by enerzyme certify --output or inspect one frame."""

import argparse
import json
from pathlib import Path

from ...certification import read_reports, summarize_reports
from ...certification.cli import _limits
from ...certification.report import ERROR_FIELDS


def _counts(scope, outcomes, n):
    if n is None:
        yield f"  {scope}  {outcomes}"
        return
    for outcome, item in outcomes.items():
        first = item["first_frame"]
        location = "" if first is None else f"  first at frame {first}"
        yield f"  {scope}  {outcome}  {item['count']}/{n}{location}"


def _replacement(test, n):
    yield f"  Worst-case same-pose change threshold {test['change_threshold']}"
    yield from _counts("replacement", test["status" if n is None else "statuses"], n)
    for key, label in (("change_lower", "Required change if the diameter limit holds"),
                       ("diameter_lower", "Required diameter if the change limit holds")):
        if n is None and key in test:
            yield f"  {label} >= {test[key]}"
        elif n is not None and key in test["maxima"]:
            item = test["maxima"][key]
            where = "" if item["frame"] is None else f" at frame {item['frame']}"
            yield f"  {label} >= {item['value']}{where}"


def _budgets(fields, n=None, *, rotation=False):
    if rotation:
        yield "Real SO(3) diameter budgets in model units"
    else:
        yield "Frobenius error budgets in model units"
    for key, entry in fields.items():
        yield f"{key}  threshold {entry['threshold']}"
        for scope, outcomes in entry.items():
            if scope == "replacement":
                yield from _replacement(outcomes, n)
            elif scope != "threshold":
                yield from _counts(scope, outcomes, n)
    if rotation:
        yield "Applies only to the saved graphs and assumptions. Device rounding is excluded."
    else:
        yield "An estimate is empirical. A conditional upper bound above the limit is inconclusive."


def _text(summary):
    n = summary["records"]
    yield f"{summary['architecture']}  {summary['method']}  {n} saved record(s)"
    if summary["first_frame"] is not None:
        yield f"First frame {summary['first_frame']}  last frame {summary['last_frame']}"
    for field, outcomes in (("Overall", summary["statuses"]), *summary["checks"].items()):
        for name, item in outcomes.items():
            first = item["first_frame"]
            location = "" if first is None else f"  first at frame {first}"
            yield f"{field}  {name}  {item['count']}/{n}{location}"
    if summary["maxima"]:
        yield "Largest reported values in model units"
        for key, item in summary["maxima"].items():
            where = "" if item["frame"] is None else f" at frame {item['frame']}"
            yield f"{key}  {item['value']}{where}  present in {item['count']}/{n}"
    if "bound_ratios" in summary:
        yield "Largest conditional bound divided by the same frame's observed upper endpoint"
        for key, item in summary["bound_ratios"].items():
            where = "" if item["frame"] is None else f" at frame {item['frame']}"
            yield (f"{key}  {item['value']:.6g}x{where}  "
                   f"({item['bound']} / {item['observed_upper']})  comparable in {item['count']}/{n}")
        yield "Ratios use resolved positive gaps and finite quotients only. Budgets use absolute errors."
    if "error_budget" in summary:
        yield from _budgets(summary["error_budget"], n)
    if "rotation_budget" in summary:
        yield from _budgets(summary["rotation_budget"], n, rotation=True)
    yield "Counts cover saved records only. Confidence statements retain their original scope."


def main(argv=None):
    parser = argparse.ArgumentParser(prog="enerzyme audit reports", description=__doc__)
    parser.add_argument("path", type=Path, help="a report or per-frame JSON Lines file")
    parser.add_argument("--frame", type=int, help="inspect a zero-based dataset frame index")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--error-budget", action="append", default=[], metavar="FIELD=VALUE",
                       help="compare saved arithmetic errors in model units. Repeat for " + ", ".join(ERROR_FIELDS))
    group.add_argument("--rotation-budget", action="append", default=[], metavar="FIELD=VALUE",
                       help="compare a rigorous SO(3) enclosure in model units. Repeat for E and Fa")
    parser.add_argument("--change-budget", action="append", default=[], metavar="FIELD=VALUE",
                        help="test a worst-case same-pose change limit for each --rotation-budget field")
    parser.add_argument("--json", action="store_true", help="emit the summary or selected report as JSON")
    args = parser.parse_args(argv)
    try:
        rotation = bool(args.rotation_budget)
        key = "rotation_budget" if rotation else "error_budget"
        limits = (_limits(args.rotation_budget, ("E", "Fa")) if rotation
                  else _limits(args.error_budget, ERROR_FIELDS)) or None
        change = _limits(args.change_budget, ("E", "Fa")) or None
        if change is not None and not rotation:
            parser.error("--change-budget requires --rotation-budget.")
        if args.frame is None:
            result = summarize_reports(args.path, change_budget=change, **{key: limits})
            print(json.dumps(result, allow_nan=False) if args.json else "\n".join(_text(result)))
        else:
            found = None
            # Check the whole file before returning a result from a mixed or damaged run.
            for row in read_reports(args.path):
                if row.metadata.get("frame") == args.frame:
                    found = row
            if found is None:
                parser.error(f"No individual record for frame {args.frame}.")
            if limits is None:
                print(found.to_json() if args.json else found.summary())
            else:
                fields = (found.compare_rotations(limits, change_budget=change) if rotation
                          else found.compare_errors(limits))
                if args.json:
                    print(json.dumps({"report": found.to_dict(), key: fields}, allow_nan=False))
                else:
                    print(found.summary(), *_budgets(fields, rotation=rotation), sep="\n")
    except (OSError, ValueError, TypeError, ArithmeticError, LookupError) as exc:
        parser.error(str(exc))
