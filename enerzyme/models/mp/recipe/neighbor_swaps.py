"""Measure a directed nearest-neighbor substitution at one fixed geometry."""

from __future__ import annotations

from collections import Counter
from hashlib import sha256
import json

import numpy as np

from .contacts import Pairs, _intervals, _pipeline_evaluator, _StrainedPairs, requires_cell


def _tie(a, b):
    """Locate a reversal by bisecting the difference of two squared lengths."""
    # Each displacement, including the periodic image, is affine. Opposite
    # strict endpoint signs imply exactly one interior root of this quadratic.
    d = b - a

    def dot(u, v):
        return u[0] @ v[0] - u[1] @ v[1]

    c, m, q = dot(a, a), 2 * dot(a, d), dot(d, d)
    if not c < 0 < dot(b, b):
        return
    lo, hi = 0., 1.
    for _ in range(54):
        mid = (lo + hi) / 2
        if (q * mid + m) * mid + c < 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def _changes(pairs, states, cap, remaining, inner_radii=()):
    """Inspect single replacements visible between consecutive sampled frames."""
    i = np.r_[pairs.i, pairs.j]
    j = np.r_[pairs.j, pairs.i]
    shifts = np.vstack((pairs.shifts, -pairs.shifts))
    counts = np.bincount(i, minlength=len(pairs.initial))
    rank = np.arange(len(i)) - np.repeat(counts.cumsum() - counts, counts)
    radius = pairs.cutoff
    boundaries = (radius, *inner_radii)

    def geometry(state):
        v = pairs.vectors(state)
        v = np.vstack((v, -v))
        d = np.linalg.norm(v, axis=1)
        order = np.lexsort((d, i))
        selected = np.zeros(len(i), bool)
        ordered = d[order]
        selected[order] = (rank < cap) & (ordered < radius)
        tol = 128 * np.finfo(float).eps * max(1., radius, abs(state).max())
        critical = np.flatnonzero((rank == cap) & (ordered < radius))
        ties = critical[ordered[critical] - ordered[critical - 1] <= tol]
        return v, d, order, selected, tol, ties

    def endpoint(state):
        v, _, order, keep, _, ties = geometry(state)
        return v, keep, set(i[order[ties]])

    old, left, left_tied = endpoint(states[0])
    for step in range(1, len(states)):
        new, right, right_tied = endpoint(states[step])
        diff = np.flatnonzero(left != right)
        changed = diff[i[diff].argsort(kind="stable")]
        for ids in np.split(changed, np.flatnonzero(np.diff(i[changed])) + 1):
            drop, add = ids[left[ids]], ids[right[ids]]
            if not len(drop) or not len(add):
                continue
            # Count every changed receiver, but bound the number of
            # full graph sorts at ties as well as the network calls.
            if remaining == 0:
                yield None
                continue
            if remaining is not None:
                remaining -= 1
            if len(drop) != 1 or len(add) != 1:
                yield "multiple_replacements"
                continue
            u, v = drop[0], add[0]
            alpha = _tie(old[[u, v]], new[[u, v]])
            if alpha is None or not 0. < alpha < 1.:
                yield "no_strict_reversal"
                continue
            state = states[step - 1] + alpha * (states[step] - states[step - 1])
            _, d, order, keep, tol, ties = geometry(state)
            # Exactly the requested two images must straddle rank K.
            # Reject a third tie, another simultaneous Kth choice, and
            # a selected or selectable edge sitting on a radial cutoff.
            r = d[u]
            if not tol < r < radius - tol:
                yield "outside_active_range"
                continue
            nearest = d[order[rank < cap]]
            if any(np.any(abs(nearest - boundary) <= tol) for boundary in boundaries):
                yield "cutoff_coincidence"
                continue
            if len(ties) > 1:
                yield "other_receiver_tie"
                continue
            # A third sender tied at either endpoint can make the
            # nominated replacement depend on the input atom ordering.
            if (i[u] in left_tied or i[u] in right_tied
                    or not len(ties) or {order[ties[0]], order[ties[0] - 1]} != {u, v}
                    or np.count_nonzero((i == i[u]) & (abs(d - r) <= tol)) != 2):
                yield "ambiguous_rank"
                continue
            info = dict(step=step, alpha=alpha, distance=float(r), receiver=int(i[u]),
                        outgoing=dict(atom=int(j[u]), shift=shifts[u].tolist()),
                        incoming=dict(atom=int(j[v]), shift=shifts[v].tolist()))
            keep[[u, v]] = False
            yield info, state, keep, (u, v), i, j, shifts
        old, left, left_tied = new, right, right_tied


def probe_swaps(model, report, x, z, cell, inputs, cap, cutoff, scale, limit, stress):
    """Hold all other directed input edges fixed. Never infer coverage between observations."""
    from ase import Atoms
    from ..fusion import direct_range

    prefix = direct_range(model)
    requires = getattr(model, "requires", None)
    if (prefix is None or type(cutoff) not in (int, float) or not 0 < cutoff < np.inf
            or getattr(requires, "edge_set", "sr") != "sr"
            or prefix[1].cutoff_sr != cutoff or report.get("input_pair_consumers")
            or any(c["graph"] == "long" for c in report["checks"])
            or sum(c["reason"] == "neighbor_cap" for c in report["checks"]) != 1):
        raise ValueError("Swap probes require a direct range split at the given cutoff, one external cap "
                         "and no independent long-range pair term.")
    swap = getattr(requires, "edge_convention", "receiver_i") == "swap"
    if cell is not None and not stress and requires_cell(model):
        raise ValueError("Use stress=True for a periodic potential that consumes cell or PBC fields.")

    # At an inner graph boundary the branch taken at equality need not
    # agree with either one-sided limit of the replacement.
    inner_radii = {
        c["cutoff"] for c in report["checks"] if c["cutoff"] is not None and c["cutoff"] < cutoff
        and c["graph"].partition(":")[0] in {"short", "triplet", "bond", "bond_angle", "edges", "angles", "torsions"}
    }
    states = np.concatenate((x, cell), axis=1) if stress else x
    kind = _StrainedPairs if stress else Pairs
    excluded = Counter()
    replacements = measured = 0
    evaluate = None
    worst = {}
    digest = sha256()
    for first, stop, skin in _intervals(states, outer=cutoff if stress else None):
        atoms = Atoms(numbers=z, positions=x[first], cell=cell[first] if stress else cell, pbc=cell is not None)
        pairs = kind(atoms, cutoff, skin, sparse=True)
        remaining = None if limit is None else max(0, limit - replacements)
        for event in _changes(pairs, states[first:stop], cap, remaining, inner_radii):
            replacements += 1
            if event is None:
                continue
            if isinstance(event, str):
                excluded[event] += 1
                continue
            info, state, keep, choice, i, j, shifts = event
            info["step"] += first
            lattice = state[-3:] if stress else atoms.cell.array
            graphs = []
            shared = np.flatnonzero(keep)
            for edge in choice:
                ids = np.r_[shared, edge]
                send, recv = j[ids], i[ids]
                offsets = shifts[ids] @ lattice
                if swap:
                    send, recv, offsets = recv, send, -offsets
                graphs.append((np.stack((send, recv)), offsets))
            if evaluate is None:
                evaluate = _pipeline_evaluator(model, z, pairs, cutoff, scale, inputs)
            e, f, *s = evaluate([state[:len(z)]] * 2, [lattice] * 2 if stress else None, directed=graphs)
            delta = dict(swap_E=abs(e[1] - e[0]), swap_Fa=float(abs(f[1] - f[0]).max()))
            if s:
                delta["swap_stress"] = float(abs(s[0][1] - s[0][0]).max())
            if not all(np.isfinite(v) for v in delta.values()):
                raise ValueError("Nonfinite neighbor swap measurement.")
            digest.update(json.dumps(info, sort_keys=True, allow_nan=False).encode())
            measured += 1
            for k, value in delta.items():
                if k not in worst or value > worst[k][k]:
                    worst[k] = dict(info, **delta)
    examined = replacements if limit is None else min(limit, replacements)
    return dict(cutoff=cutoff, max_neighbors=cap, frames=len(x), replacements=replacements, examined=examined,
                excluded=sum(excluded.values()), exclusions=dict(excluded), probed=measured,
                probes_sha256=digest.hexdigest(), worst=worst)
