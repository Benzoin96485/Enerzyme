"""Enclose all orientations and replay individual rotation witnesses."""

import math

from flint import arb
import numpy as np
import torch

from .compiled import evaluate as reference
from .jets import balls, maximum


def upward(value):
    hi = value.upper()
    result = float(hi)
    if not math.isfinite(result) or not hi >= 0:
        raise ValueError("invalid enclosure")
    return result if arb(result) >= hi else math.nextafter(result, math.inf)


def radii(rows):
    return dict(value=upward(2 * maximum(x.r for x in rows)), jacobian=upward(2 * maximum(x.g for x in rows)))


def max_response(model, data, frozen):
    """Enclose the base force gap separately from the two rotation defects."""
    from .compiled import evaluate as execute
    from .jets import norm

    branches = []
    total = execute(model, data, max_response=branches)
    if not total.v[0].overlaps(frozen.v[0]):
        raise ValueError("Restoring maximum responses changed the reference energy.")
    delta = total.j - frozen.j
    lo = sum((v.abs_lower() ** 2 for v in delta.flat), arb(0)).sqrt().lower()
    lower = float(lo)
    if arb(lower) > lo:
        lower = math.nextafter(lower, 0.)
    ambiguous = sum(n > 1 for n in branches)
    return dict(status="branch_envelope" if ambiguous else "smooth_branch", heads=len(branches),
                ambiguous=ambiguous, base_force_gap=[lower, upward(norm(delta))],
                uniform_force_gap=upward(total.gap), executed_rotation=upward(2*frozen.g),
                total_rotation=upward(2*total.g))


def grid_bounds(result, scale=1):
    """Keep the independent forward bound and itemize the reverse proof."""
    from .angular_output import reverse_remainder

    if result.terms:
        raise ValueError("Use output_bounds for affine plane-wave sources.")
    budget = {}
    r, g = reverse_remainder(result, budget=budget, pair=True)

    def report(v, j):
        return dict(value=upward(2*arb(scale)*v), jacobian=upward(2*arb(scale)*j))

    return dict(**report(result.r.min(r), result.g.min(g)), forward=report(result.r, result.g),
                reverse=report(r, g), contributions={k: report(*a) for k, a in budget.items()})


def compiled_reference(model, data, report, *, response=None):
    from .compiled import evaluate as execute

    def record(call, block, step, key, rows):
        report[f"{call}.{block}.{key}"] = dict(rule=step.rule, **radii(rows))

    result = execute(model, data, record, trace=True)
    report["energy"] = grid_bounds(result) if result.traced else radii([result])
    if result.terms:
        from .angular_output import output_bounds

        tight = output_bounds(result)
        if tight["waves"]:
            row = report["energy"]
            row["independent"] = dict(row)
            row.update(value=upward(tight["value"]), jacobian=upward(tight["jacobian"]),
                       angular_sources=tight["waves"], angular_tables=tight["tables"],
                       forward_remainder=dict(value=upward(2*result.rem.r), jacobian=upward(2*result.rem.g)))
            for section in ("angular", "reverse"):
                row[section] = {k: upward(tight[f"{section}_{k}"]) for k in ("value", "jacobian")}
    if response is not None:
        response.update(max_response(model, data, result))
        response["executed_rotation"] = report["energy"]["jacobian"]
    return float(result.v[0]), -torch.tensor(result.j.astype(float).reshape(data["Ra"].shape))


def rotation(pose):
    """Specify an exact element of SO(3) by two dyadic seed vectors."""
    def unit(x):
        length = (x @ x).sqrt()
        if not length > 0:
            raise ValueError("Degenerate rotation seeds.")
        return x / length

    a, b, _ = balls(pose)
    u = unit(a)
    w = unit(np.cross(u, b))
    return np.stack([u, np.cross(w, u), w])


def enclose(model, data, poses):
    """Two singleton evaluations give a lower bound on the orbit diameter."""
    a, b = (rotation(p) for p in poses)
    x, y = (reference(model, data, orientation=q) for q in (a, b))

    def interval(diff, error):
        d = sum(v*v for v in diff.flat)
        lo = max(arb(0), (max(arb(0), d.lower()).sqrt()-error).lower())
        lower = float(lo)
        if arb(lower) > lo:
            lower = math.nextafter(lower, 0.)
        return [lower, upward(d.abs_upper().sqrt()+error)]

    df = x.j.reshape(-1, 3) @ a.T - y.j.reshape(-1, 3) @ b.T
    return dict(energy=interval(x.v-y.v, x.r+y.r), force=interval(df, x.g+y.g))
