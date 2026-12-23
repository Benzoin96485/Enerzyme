"""Summarize results saved by enerzyme certify --output or inspect one frame."""

import argparse
import json
from pathlib import Path

from ...certification import read_reports, summarize_reports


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
    yield "Counts cover saved records only. Confidence statements retain their original scope."


def main(argv=None):
    parser = argparse.ArgumentParser(prog="enerzyme audit reports", description=__doc__)
    parser.add_argument("path", type=Path, help="a report or per-frame JSON Lines file")
    parser.add_argument("--frame", type=int, help="inspect a zero-based dataset frame index")
    parser.add_argument("--json", action="store_true", help="emit the summary or selected report as JSON")
    args = parser.parse_args(argv)
    try:
        if args.frame is None:
            result = summarize_reports(args.path)
            print(json.dumps(result, allow_nan=False) if args.json else "\n".join(_text(result)))
        else:
            found = None
            # Check the whole file before returning a result from a mixed or damaged run.
            for row in read_reports(args.path):
                if row.metadata.get("frame") == args.frame:
                    found = row
            if found is None:
                parser.error(f"No individual record for frame {args.frame}.")
            print(found.to_json() if args.json else found.summary())
    except (OSError, ValueError, TypeError, ArithmeticError, LookupError) as exc:
        parser.error(str(exc))
