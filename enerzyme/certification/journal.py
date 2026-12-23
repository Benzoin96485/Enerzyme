"""Read saved certification results without loading a model or a numerical backend."""

from hashlib import sha256
import json
import math
from pathlib import Path

from .report import CertificationReport


def _digest(value):
    # Normalize tuples and non-string JSON keys before sorting.
    normalized = json.loads(json.dumps(value, allow_nan=False))
    return sha256(json.dumps(normalized, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _decode(line):
    if not line.endswith("\n"):
        raise ValueError("Incomplete final report line. Preserve the file and copy complete lines to a new file.")
    try:
        item = json.loads(line)
        meta = item["metadata"]
        if not isinstance(meta, dict):
            raise TypeError
        if any(key in meta for key in ("frame", "record_sha256", "request_sha256")):
            frame = meta["frame"]
            if type(frame) is not int or frame < 0:
                raise ValueError("Invalid report frame index.")
            if "record_sha256" not in meta:
                raise ValueError("Missing frame checksum. Save per-frame reports with --output.")
            checksum = meta.pop("record_sha256")
            if checksum != _digest(item):
                raise ValueError("Invalid report checksum.")
            meta["record_sha256"] = checksum
            if not all(isinstance(meta[key], str) and len(meta[key]) == 64
                       for key in ("graph_sha256", "request_sha256")):
                raise ValueError("Invalid graph or request digest.")
        else:
            json.dumps(item, allow_nan=False)
        version = item.pop("schema_version")
        if type(version) is not int or version != 1:
            raise ValueError("Invalid report schema version.")
        if (not all(isinstance(item[key], str) for key in ("method", "status", "scope"))
                or not all(isinstance(item[key], dict) for key in ("checks", "evidence"))
                or not isinstance(item["assumptions"], list)):
            raise TypeError
        return CertificationReport(**item)
    except (TypeError, KeyError, json.JSONDecodeError) as exc:
        raise ValueError("Expected an intact Enerzyme JSON Lines report.") from exc


def read_reports(path):
    """Yield records written by certify with output, checking each line as it is read.

    A frame journal must have valid checksums, one request and strictly
    increasing frame indices. A standalone static or joint report has no
    frame checksum. This reads trusted output and cannot check completeness
    against an external dataset or verify the model behind a result.
    """
    previous = identity = None
    with Path(path).open(encoding="utf8") as file:
        for number, line in enumerate(file, 1):
            try:
                report = _decode(line)
                meta = report.metadata
                frame = meta.get("frame")
                key = (report.method, meta.get("request_sha256"))
                if number > 1:
                    if key != identity or frame is None or previous is None:
                        raise ValueError("Expected one certification request per file.")
                    if frame <= previous:
                        raise ValueError("Frame indices must be strictly increasing.")
                identity, previous = key, frame
            except ValueError as exc:
                raise ValueError(f"Line {number} in {path}. {exc}") from exc
            yield report
    if identity is None:
        raise ValueError("The report file is empty.")


def _metrics(report):
    method = report.method
    for key, item in report.checks.items():
        if method in ("sampled", "risk"):
            yield f"{key}.sample_max", item["max"]
        elif method == "trace":
            yield f"{key}.estimated", item["frobenius"]
            if "dispatch" in report.evidence:
                yield f"{key}.dispatch", report.evidence["dispatch"][key]["frobenius"]
        elif method == "rigorous":
            for metric in ("lower", "upper"):
                if metric in item:
                    yield f"{key}.{metric}", item[metric]
        elif method in ("roundoff", "vjp"):
            yield f"{key}.observed_upper", item["observed"]["frobenius"]
            if "conditional" in item:
                yield f"{key}.conditional", item["conditional"]["frobenius"]
        elif method == "sensitivity":
            for metric in ("observed", "predicted", "residual"):
                yield f"{key}.{metric}", item[metric]
        elif method == "response" and key == "Fa":
            yield "Fa.omitted_response", item["gap"]
    if method in ("trace", "roundoff") and "Fa" in report.checks:
        saved = report.evidence.get("saved_forward", {})
        suffix = "estimated" if method == "trace" else "observed_upper"
        for part in ("forward", "reverse"):
            if part in saved:
                yield f"Fa.{part}.{suffix}", saved[part]["frobenius"]


def summarize_reports(path, *, error_budget=None, rotation_budget=None):
    """Count saved outcomes and locate peak errors in one pass with bounded memory.

    The maximum of a reported upper endpoint is not an observed maximum.
    No confidence statement is inferred across records. Counts refer only
    to the rows present, which can be a prefix of an interrupted run.
    Use error_budget for arithmetic gaps or rotation_budget for rigorous
    orbit enclosures. The original status counts remain unchanged.
    """
    if error_budget is not None and rotation_budget is not None:
        raise ValueError("Choose either an arithmetic error budget or a rotation budget.")
    statuses, fields, maxima = {}, {}, {}

    def count(counter, status, frame):
        counter.setdefault(status, dict(count=0, first_frame=frame))["count"] += 1

    for index, report in enumerate(read_reports(path), 1):
        meta = report.metadata
        frame = meta.get("frame")
        if index == 1:
            summary = dict(method=report.method, architecture=meta.get("architecture"), units=meta.get("units"),
                           first_frame=frame, statuses=statuses, checks=fields, maxima=maxima,
                           request_sha256=meta.get("request_sha256"))
        count(statuses, report.status, frame)
        if error_budget is not None or rotation_budget is not None:
            if rotation_budget is not None:
                comparisons = summary.setdefault("rotation_budget", {})
                entries = report.compare_rotations(rotation_budget)
            else:
                comparisons = summary.setdefault("error_budget", {})
                entries = report.compare_errors(error_budget)
            for key, entry in entries.items():
                threshold = entry.pop("threshold")
                field = comparisons.setdefault(key, {"threshold": threshold})
                for scope, outcome in entry.items():
                    count(field.setdefault(scope, {}), outcome, frame)
        for key, check in report.checks.items():
            if "status" in check:
                count(fields.setdefault(key, {}), check["status"], frame)
            if report.method in ("roundoff", "vjp") and not check["observed"]["resolved"]:
                count(fields.setdefault(key, {}), "unresolved_reference", frame)
        for key, value in _metrics(report):
            if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
                raise ValueError(f"Invalid {key} in report {index}.")
            item = maxima.setdefault(key, dict(value=value, frame=frame, count=0))
            item["count"] += 1
            if value > item["value"]:
                item.update(value=value, frame=frame)
    return dict(summary, records=index, last_frame=frame)
