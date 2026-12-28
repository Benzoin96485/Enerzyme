"""Machine-readable output with a short human-facing summary."""

import json
import math
from dataclasses import asdict, dataclass, field
from fractions import Fraction


ERROR_FIELDS = ("E", "Fa", "forward_Fa", "reverse_Fa", "dispatch_E", "dispatch_Fa")


def _gap(value):
    if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
        raise ValueError("Expected a finite, nonnegative absolute error or threshold.")
    return value


def _saved_bound(saved, field):
    """Tightest bound given only the saved operands."""
    parts = (saved.get(name, {}) for name in ("propagated", "transfer"))
    return min((_gap(part[field]["frobenius"]) for part in parts
                if part.get("status") == "conditional_on_saved_forward" and part.get(field) is not None), default=None)


def _bound(value, threshold):
    # A large upper bound cannot show that a tolerance was exceeded.
    if value is None:
        return "unavailable"
    return "within" if _gap(value) <= threshold else "undetermined"


def _compare_error(row, key, threshold):
    saved = row.evidence.get("saved_forward", {})
    if row.method not in ("trace", "roundoff", "vjp"):
        raise ValueError("An arithmetic error budget requires a trace, roundoff or vjp report.")
    if row.method == "vjp" and key != "reverse_Fa":
        raise ValueError("A vjp report only accepts a reverse_Fa budget.")
    split = key in ("forward_Fa", "reverse_Fa") and row.method != "vjp"
    if split:
        part = key.split("_")[0]
        # A failed optional cut is recorded separately from a successful
        # full trace. Count that frame even if its split is unavailable.
        failed = row.method == "roundoff" and saved.get("status") == "unknown"
        if "Fa" not in row.checks or (part not in saved and not failed):
            raise ValueError(f"Missing {key}. Request Fa with --split-vjp.")
        gap = None if failed else saved[part]
    elif key.startswith("dispatch_"):
        name = key.removeprefix("dispatch_")
        if row.method != "trace" or name not in row.checks or name not in row.evidence.get("dispatch", {}):
            raise ValueError(f"Missing {key}. Request {name} with trace and --fp64-mode eager_trace.")
        gap = row.evidence["dispatch"][name]
    else:
        if key not in row.checks:
            raise ValueError(f"The report does not include {key}.")
        gap = row.checks[key] if row.method == "trace" else row.checks[key]["observed"]
    if row.method == "trace":
        return {"estimated": "within" if _gap(gap["frobenius"]) <= threshold else "above"}
    result = {"observed": "unavailable"}
    if gap is not None:
        lo, hi = _gap(gap.get("frobenius_lower", 0.)), _gap(gap["frobenius"])
        if lo > hi:
            raise ValueError("Invalid arithmetic error enclosure.")
        result["observed"] = "within" if hi <= threshold else "exceeded" if lo > threshold else "undetermined"
    if not split:
        scope = "conditional_on_saved_forward" if row.method == "vjp" else "conditional"
        bound = row.checks[key].get("conditional")
        result[scope] = _bound(bound["frobenius"] if bound is not None else None, threshold)
    if row.method == "roundoff" and saved and key in ("Fa", "reverse_Fa"):
        # A total conditional on a particular forward run also includes
        # its measured forward contribution.
        field = "Fa" if key == "Fa" else "reverse"
        result["conditional_on_saved_forward"] = _bound(_saved_bound(saved, field), threshold)
    return result


def budget(upper, threshold, pair=None):
    """Enclose a supremum. A replayed *lower* endpoint can disprove a tolerance."""
    lower = 0. if pair is None else pair[0]
    return _orbit_budget(lower, upper, threshold)


def _orbit_budget(lower, upper, threshold):
    if threshold is not None and (not math.isfinite(threshold) or threshold < 0):
        raise ValueError("A tolerance must be finite and nonnegative.")
    if upper is None:
        _gap(lower)
        status = "violated" if threshold is not None and lower > threshold else "undetermined"
    elif not 0 <= lower <= upper or not math.isfinite(upper):
        raise ArithmeticError("The replayed lower bound contradicts the orbit enclosure.")
    elif threshold is None:
        status = "bounded"
    else:
        status = "certified" if upper <= threshold else "violated" if lower > threshold else "undetermined"
    return dict(status=status, threshold=threshold, lower=lower, upper=upper)


def _down(value):
    """Clip at zero and round down, including subnormal results."""
    if value <= 0:
        return 0.
    rounded = float(value)
    return math.nextafter(rounded, 0.) if rounded > value else rounded


def _replacement(lower, rotation, change):
    """D(source) <= D(replacement) + 2 sup_pose ||replacement - source||."""
    result = dict(change_threshold=_gap(change), status="unavailable")
    if lower is not None:
        # Compare the stored binary numbers exactly. Rounding either the sum
        # or the displayed floors first can hide a strict incompatibility.
        lo, r, c = map(Fraction, (lower, rotation, change))
        result.update(status="incompatible" if lo > r + 2*c else "undetermined",
                      change_lower=_down((lo-r)/2), diameter_lower=_down(lo-2*c))
    return result


@dataclass
class CertificationReport:
    """Result for one fixed model and, where applicable, one molecular graph.

    Only an unconditional source derivation or a proved orbit budget can
    have status 'certified'. All statements are restricted to their scope
    and assumptions. Numerical tolerances are absolute, in model units.
    """

    method: str
    status: str
    scope: str
    checks: dict = field(default_factory=dict)
    evidence: dict = field(default_factory=dict)
    assumptions: list = field(default_factory=list)
    metadata: dict = field(default_factory=dict)
    schema_version: int = field(default=1, init=False)

    def to_dict(self):
        """Return an independent copy suitable for a JSON record."""
        return asdict(self)

    def to_json(self, *, indent=None):
        """Serialize without nonstandard NaNs or infinite bounds."""
        return json.dumps(self.to_dict(), ensure_ascii=False, allow_nan=False, indent=indent)

    def compare_errors(self, limits):
        """Compare saved Frobenius errors with absolute budgets in model units.

        Use E, Fa, forward_Fa, reverse_Fa or a recorded dispatch_E or
        dispatch_Fa. Estimates, observed enclosures and conditional bounds
        have different scopes. Only an observed lower endpoint above the
        limit establishes an exceedance. No rotation claim follows.
        """
        if not isinstance(limits, dict) or not limits or not limits.keys() <= set(ERROR_FIELDS):
            raise ValueError("Provide a nonempty mapping with fields from " + ", ".join(ERROR_FIELDS) + ".")
        return {key: dict(threshold=_gap(value), **_compare_error(self, key, value))
                for key, value in limits.items()}

    def compare_rotations(self, limits, *, change_budget=None):
        """Compare a saved real SO(3) diameter enclosure with new E or Fa limits.

        The limits use model units on the original graph. A recorded lower
        witness can prove a violation. Do not reuse confidence statements
        from sampled or risk reports with different events. Optionally
        supply a same-pose change budget for the same fields to rule out
        incompatible requirements for any replacement on this orbit.
        change_lower assumes the new diameter limit and diameter_lower
        assumes the change limit. Neither proves that a replacement exists.
        """
        if self.method != "rigorous":
            raise ValueError("A saved rotation budget requires a rigorous report.")
        if not isinstance(limits, dict) or not limits or not limits.keys() <= {"E", "Fa"}:
            raise ValueError("Provide a nonempty mapping of E or Fa to rotation limits.")
        if change_budget is not None and (not isinstance(change_budget, dict)
                                          or change_budget.keys() != limits.keys()):
            raise ValueError("Provide a change budget for exactly the same fields as the rotation budget.")
        results = {}
        for key, value in limits.items():
            threshold = _gap(value)
            if self.status == "unsupported":
                lo = None
                outcome = "unavailable"
            elif key in self.checks:
                item = self.checks[key]
                lo = _gap(item["lower"])
                hi = None if item["upper"] is None else _gap(item["upper"])
                outcome = _orbit_budget(lo, hi, threshold)["status"]
            else:
                raise ValueError(f"The report does not include {key}.")
            results[key] = dict(threshold=threshold, orbit=outcome)
            if change_budget is not None:
                results[key]["replacement"] = _replacement(lo, threshold, change_budget[key])
        return results

    def summary(self):
        """Render the scope alongside the result, keeping diagnostics distinct."""
        meta = self.metadata
        name = meta.get("architecture", "model")
        if "frame" in meta:
            name += f" [{meta['frame']}]"
        lines = [f"{name}  {self.method}  {self.status}", self.scope]
        if self.evidence.get("fp64_control"):
            lines.append(self.evidence["fp64_control"]["scope"])
        if meta.get("block_backend"):
            lines.append(f"Block backend  {meta['block_backend']}")
        if meta.get("weights"):
            lines.append(f"Weights  {meta['weights']}")
        if self.method == "static":
            lines.extend(f"{key}  {item['status']}" for key, item in self.checks.items())
            lines.extend(_source_reasons(self.checks, self.evidence.get("reason")))
            if "gradient_consistency" in self.evidence and "gradient_consistency" not in self.checks:
                lines.append(f"Energy gradient  {self.evidence['gradient_consistency']}")
            if "local_bounds" in self.evidence:
                lines.extend(_local_summary(self.evidence["local_bounds"]))
            lines.append("Defined inputs on fixed differentiable branches. Use --json for the full assumptions.")
        elif self.method == "rigorous":
            for key, item in self.checks.items():
                # JSON carries the exact floating endpoints. Use round-trip decimals here too.
                limit = item.get("threshold")
                comparison = "" if limit is None else f"  tolerance {limit}"
                interval = (f"lower bound {item['lower']}" if item["upper"] is None
                            else f"[{item['lower']}, {item['upper']}]")
                lines.append(f"{key}  {interval}  {item['status']}{comparison}")
            lines.extend(self.assumptions)
        elif self.method == "sampled" and self.checks:
            lines.append(f"{self.evidence['pairs']} independent pairs, "
                         f"{self.evidence['probability']['confidence']} simultaneous confidence")
            for key, item in self.checks.items():
                line = f"{key}  max {item['max']:.6g}  p95 {item['p95']:.6g}"
                if "threshold" in item:
                    line += (f"  above {item['threshold']} in {item['exceedances']} pairs"
                             f"  probability <= {item['exceedance_probability_upper']}")
                lines.append(line)
            if "controls" in self.evidence:
                lines.append("Fixed controls against the original pose")
                for name, errors in self.evidence["controls"]["errors"].items():
                    lines.append(f"{name}  " + "  ".join(f"{k} {v:.6g}" for k, v in errors.items()))
        elif self.method == "risk":
            e = self.evidence
            kind = "mean probability" if e.get("frame_sampling") == "uniform" else "joint probability"
            lines.append(f"{e['failures']}/{e['pairs']} failed pairs, {kind} "
                         f"<= {e['probability_upper']} at {e['confidence']} confidence, "
                         f"budget {e['max_probability']}")
            if e.get("frame_sampling") == "uniform":
                covered = sum(n > 0 for n in e["pairs_per_frame"])
                lines.append(f"Independent frame draws with replacement  {covered}/{e['frames']} frames visited")
            for key, item in self.checks.items():
                lines.append(f"{key}  max {item['max']:.6g}  tolerance {item['threshold']}")
        elif self.method == "trace":
            if self.evidence.get("reuse"):
                lines.append(f"ATen trace  {self.evidence['reuse']['action']}")
            for key, item in self.checks.items():
                lines.append(f"{key}  estimated gap {item['frobenius']:.6g}  max component {item['max_abs']:.6g}")
                if "dispatch" in self.evidence:
                    lines.append(f"{key}  gap from changing kernels {self.evidence['dispatch'][key]['frobenius']:.6g}")
            saved = self.evidence.get("saved_forward")
            if saved and "Fa" in self.checks:
                lines.append(f"Fa  estimated contributions from saved operands {saved['forward']['frobenius']:.6g}"
                             f"  reverse arithmetic {saved['reverse']['frobenius']:.6g}")
        elif self.method in ("roundoff", "vjp"):
            reference = self.evidence["real_reference"]
            lines.append(f"Real reference  {reference['bits']} bits")
            signs = reference["attempts"][-1].get("sign_cancellation")
            if signs:
                lines.append(f"Tracked {sum(signs['ambiguous'].values())} ambiguous signs through repeated uses")
                for key in self.checks:
                    lines.append(f"{key}  reference radius {signs['initial_radius'][key]}"
                                 f" to {self.checks[key]['observed']['reference_radius']}")
            lines.append(self.evidence["control"])
            units = self.evidence["arithmetic"]["elementary_units"]
            if units is not None:
                lines.append(f"Conditional CPU arithmetic model  {units} elementary units, gradual underflow")
            propagated = self.evidence.get("propagated", {})
            if "ellipsoids" in propagated:
                stats = propagated["ellipsoids"]
                lines.append(f"Joint forward and backward analysis  up to {stats['block_size']} channels per block"
                             f"  {stats['tightened']} intervals tightened")
            for key, item in self.checks.items():
                result = item["observed"]
                line = f"{key}  observed gap [{result['frobenius_lower']}, {result['frobenius']}]"
                if not result["resolved"]:
                    line += "  unresolved reference, increase --max-reference-bits"
                if "conditional" in item:
                    line += f"  conditional bound {item['conditional']['frobenius']}"
                lines.append(line)
            promoted = self.evidence.get("fp64_control")
            if promoted:
                for key in self.checks:
                    gap, error = promoted["vs_cpu"][key], promoted["vs_real"][key]
                    lines.append(f"{key}  gap to FP64 [{gap['frobenius_lower']}, {gap['frobenius']}]"
                                 f"  proxy error <= {error['frobenius']}  {promoted['status']}")
            comparison = self.evidence.get("comparison")
            if comparison:
                lines.append(f"{comparison['target']['location']}  {comparison['repeats']} recorded runs"
                             f"  {comparison['status']}  CPU bounds do not apply to other devices")
                for key in self.checks:
                    real, cpu, first = (comparison["maxima"][k][key] for k in ("vs_real", "vs_cpu", "vs_first"))
                    lines.append(f"{key}  max gap vs real CPU trace [{real['frobenius_lower']}, {real['frobenius']}]"
                                 f"  vs CPU <= {cpu['frobenius']}  vs first run <= {first['frobenius']}")
            saved = self.evidence.get("saved_forward")
            if saved and "Fa" in self.checks and saved.get("status") == "unknown":
                lines.append(f"Saved forward unavailable  {saved['reason']}")
            elif saved and ("Fa" in self.checks or self.method == "vjp"):
                if "forward" in saved:
                    for key, label in (("forward", "Saved forward"), ("reverse", "Reverse arithmetic")):
                        part = saved[key]
                        if "frobenius_lower" in part:
                            lines.append(f"{label}  gap [{part['frobenius_lower']}, {part['frobenius']}]"
                                         + ("" if part["resolved"] else "  unresolved reference"))
                        else:
                            lines.append(f"{label}  gap <= {part['frobenius']}")
                # Preserve the assumptions when displaying older reports.
                for name in ("propagated", "transfer", "capped_transfer"):
                    if name in saved:
                        part = saved[name]
                        lines.append(f"Backward bound on saved operands ({name})  "
                                     + (part["reason"] if "reason" in part else str(part["reverse"]["frobenius"])))
                        if "ellipsoids" in part:
                            stats = part["ellipsoids"]
                            lines.append(f"Directional bounds  up to {stats['block_size']} channels per block"
                                         f"  {stats['tightened']} intervals tightened")
                        if "assumption" in part:
                            lines.append(part["assumption"])
        elif self.method == "response" and self.checks:
            item = self.checks["Fa"]
            lines.append(f"Fa  estimated omitted response {item['gap']:.6g}  "
                         f"{item['sites']} sites  {item['held_poles']} held polar rows")
            if "slope" in self.evidence:
                slope = self.evidence["slope"]
                lines.append(f"Energy slope  finite difference {slope['finite_difference']:.8g}  "
                             f"executed {slope['executed']:.8g}  restored {slope['restored']:.8g}")
                if "left" in slope:
                    lines.append(f"One-sided slopes  left {slope['left']:.8g}  right {slope['right']:.8g}")
        elif self.method == "sensitivity":
            for key, item in self.checks.items():
                lines.append(f"{key}  max observed {item['observed']:.6g}  "
                             f"linearization residual {item['residual']:.6g}")
        if self.method != "static" and self.evidence.get("reason"):
            lines.append(self.evidence["reason"])
        return "\n".join(lines)


def _source_reasons(checks, unsupported):
    """One live site for each requested action, with local counterexamples first."""
    if unsupported:
        yield f"  Unsupported source  {unsupported}"
    notes = {}
    for key, check in checks.items():
        if "actions" not in check or not check.get("issues"):
            if (reason := check.get("reason")) and reason != unsupported:
                notes.setdefault((True, reason), []).append(key)
            continue
        pending = dict(check["actions"])
        for issue in check["issues"]:
            status = issue["status"]
            actions = [a for a in issue["actions"] if pending.get(a) == status]
            if actions:
                for action in actions:
                    del pending[action]
                count = issue.get("occurrences", 1)
                repeated = f" [{count} occurrences]" if count > 1 else ""
                reason = (f"Local rule  {', '.join(actions)} {status} at {issue['location']} "
                          f"({issue['operation']}){repeated} — {issue['reason']}")
                notes.setdefault((status != "violated", reason), []).append(key)
    for (_, reason), fields in sorted(notes.items(), key=lambda row: row[0][0]):
        yield f"  {', '.join(fields)}  {reason}"


def _local_summary(evidence):
    yield evidence["scope"]
    radius, length = evidence["spherical_radius"], evidence["frame_min_length"]
    if radius is not None:
        yield f"Assumed coefficient radius  {radius}"
    if length is not None:
        yield f"Assumed minimum chart input length  {length}"
    emitted = False
    for key, site in evidence["spherical_quadrature"].items():
        for kind, prefix in (("silu_bound", ""), ("product_bound", "unit_")):
            if kind in site:
                emitted = True
                item = site[kind]
                if "reason" in item:
                    yield f"{key}  {item['status']}  {item['reason']}"
                else:
                    label = "unit product" if prefix else "SiLU"
                    yield (f"{key}  {label}  {item['group']}  value <= {item[prefix + 'value_bound']}"
                           f"  Jacobian <= {item[prefix + 'jacobian_bound']}")
    for frame in evidence["frames"]:
        emitted = True
        if frame["status"] == "bounded":
            yield (f"{frame['backend']} frame  value <= {frame['value_bound']}"
                   f"  Jacobian <= {frame['jacobian_bound']}")
        else:
            yield f"{frame['backend']} frame  {frame['status']}  {frame['reason']}"
    if not emitted:
        yield "No matching local bounds reported."
