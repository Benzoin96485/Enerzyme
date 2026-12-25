"""Observe radius crossings on an unwrapped trajectory at fixed cell.

A contact includes both directed edges and the lattice image. Energies and
forces must be in consistent units. The caller owns the model and its graph.
"""

from __future__ import annotations

import numpy as np

from .continuity import explain_continuity


_PROBES = (1e-3, 1e-6)


def requires_cell(model):
    """An offset-only evaluator cannot reproduce these periodic field inputs."""
    return any({"pbc", "cell"}.intersection(getattr(layer, "_input_fields", ()))
               for layer in (model, *getattr(model, "pre_sequence", ()), *getattr(model, "post_sequence", ())))


class Pairs:
    """Track each undirected contact by atom numbers AND lattice shift."""

    def __init__(self, atoms, cutoff=6.0, skin=2.0, *, outer=None, sparse=False):
        self.cutoff = cutoff
        self.initial = atoms.positions.copy()
        self.periodic = bool(atoms.pbc.any())
        self.skin = skin if self.periodic or sparse else np.inf
        if sparse or self.periodic:
            from ....data.neighbor_list import cutoff_neighbor_list

            cell = atoms.cell.array
            i, j, offsets = cutoff_neighbor_list(
                atoms.positions, max(cutoff, outer or cutoff) + skin, cell, atoms.pbc,
            )
            # Only fully periodic fixed cells are used for calibration.
            if self.periodic:
                s = np.rint(offsets @ np.linalg.inv(atoms.cell.complete().array)).astype(np.int64)
            else:
                s = np.zeros_like(offsets, dtype=np.int64)
            # Self images have constant length in the fixed cell. Keep one
            # member of every reciprocal pair and expand it below.
            keep = (i < j) | ((i == j) & (s[np.arange(len(s)), np.argmax(s != 0, axis=1)] > 0))
            i, j, s = i[keep], j[keep], s[keep]
            order = np.lexsort((s[:, 2], s[:, 1], s[:, 0], j, i))
            self.i, self.j, self.shifts = i[order], j[order], s[order]
        else:
            self.i, self.j = np.triu_indices(len(atoms), 1)
            self.shifts = np.zeros((len(self.i), 3), int)
        self.offsets = self.shifts @ atoms.cell.array

    def vectors(self, pos):
        if 2 * np.linalg.norm(pos - self.initial, axis=1).max() >= self.skin:
            raise ValueError("trajectory exceeded the candidate list skin")
        return pos[self.j] - pos[self.i] + self.offsets

    def active(self, pos, radius=None):
        return np.flatnonzero(
            np.linalg.norm(self.vectors(pos), axis=1) < (self.cutoff if radius is None else radius)
        )

    def directed(self, ids):
        i, j = self.i[ids], self.j[ids]
        return np.stack([np.r_[j, i], np.r_[i, j]]), np.vstack([self.offsets[ids], -self.offsets[ids]])

    def _roots(self, frames, radius):
        """Both simple roots of |d + t v|² = rc², including short reentries."""

        def dot(u, w):
            return np.einsum("ij,ij->i", u, w)

        radius = self.cutoff if radius is None else radius
        a = self.vectors(frames[0])
        for step, pos in enumerate(frames[1:], 1):
            b = self.vectors(pos)
            v = b - a

            aa = dot(v, v)
            av = dot(a, v)
            c = dot(a, a) - radius**2
            disc = av * av - aa * c
            ids = np.flatnonzero((aa > 0) & (disc > 0))
            switches = []
            for sign in (-1, 1):
                alpha = (-av[ids] + sign * np.sqrt(disc[ids])) / aa[ids]
                inside = (0 <= alpha) & (alpha < 1) if sign < 0 else (0 < alpha) & (alpha <= 1)
                switches.append((alpha[inside], ids[inside], sign > 0))
            yield step, switches
            a = b

    def events(self, frames, radius=None):
        for step, switches in self._roots(frames, radius):
            events = ((float(t), int(k), leaving) for times, ids, leaving in switches for t, k in zip(times, ids))
            for t, k, leaving in sorted(events):
                yield dict(
                    step=step,
                    alpha=t,
                    pair=k,
                    leaving=leaving,
                    i=int(self.i[k]),
                    j=int(self.j[k]),
                    shift=self.shifts[k].tolist(),
                )


def epsilon_effect(scores, weights, row, eps=1e-16):
    """Hold survivor logits fixed, take the vanishing window to zero exactly.

    Return the maximum logit advantage, winning head count and maximum induced
    change in any surviving post-window weight. Avoid subtracting near-equals.
    """
    keep = np.arange(len(scores)) != row
    if not keep.any():
        raise ValueError("last-neighbor removal has no surviving rows")
    live = scores[keep]
    w = weights[keep].reshape(-1, *([1] * (live.ndim - 1)))
    peak = live.max(axis=0)
    gap = scores[row] - peak
    values = w * np.exp(live - peak)
    denom = values.sum(axis=0) + eps
    if eps < 0 or np.any(denom <= 0):
        raise ValueError("undefined normalization")
    # Scale both terms by exp(-advantage) to handle very large logit gaps.
    advantage = np.maximum(gap, 0)
    extra = -eps * np.expm1(-advantage)
    fraction = extra / (denom * np.exp(-advantage) + extra) if eps else 0.0
    change = (values * w).max(axis=0) / denom * fraction
    return dict(
        gap=float(gap.max()),
        winners=int(np.count_nonzero(gap > 0)),
        heads=int(gap.size),
        max_delta_weight=float(change.max()),
    )


def probe_events(pairs, frames, evaluate, *, other_radii=(), events=None):
    if events is None:
        events = list(pairs.events(frames))
    for event in events:
        event["probes"] = []
    # Bound the coordinate batch even for trajectories with many switches.
    for start in range(0, len(events), 32):
        for eps in _PROBES:
            samples = []
            for event in events[start : start + 32]:
                t = event["step"]
                d = frames[t] - frames[t - 1]
                r = frames[t - 1] + event["alpha"] * d
                x, y = r - eps * d, r + eps * d
                diff = np.setxor1d(pairs.active(x), pairs.active(y))
                # A second pair could enter and leave within the probe, so
                # comparing only the endpoint masks does not establish isolation.
                if (
                    not np.array_equal(diff, [event["pair"]])
                    or sum(1 for _ in pairs.events((x, y))) != 1
                    or any(next(pairs.events((x, y), radius), None) is not None for radius in other_radii)
                ):
                    event["probes"].append(dict(eps=eps, isolated=False))
                    continue
                samples.append((event, x, y, d))
            if not samples:
                continue
            rows, x, y, d = zip(*samples)
            positions = np.concatenate((x, y))
            energy, force = (np.asarray(v, dtype=float) for v in evaluate(positions))
            if energy.shape != (len(positions),) or force.shape != positions.shape:
                raise ValueError("expected one energy and one force array per input frame")
            if not np.isfinite(energy).all() or not np.isfinite(force).all():
                raise ValueError("nonfinite energy or force")
            e0, e1 = np.split(energy, 2)
            f0, f1 = np.split(force, 2)
            jump = e1 - e0 + eps * np.sum((f0 + f1) * d, axis=(1, 2))
            for row, j, df in zip(rows, jump, np.abs(f0 - f1).max(axis=(1, 2))):
                row["probes"].append(dict(eps=eps, isolated=True, jump=float(j), max_dF=float(df)))
    return events


def balance(data, events):
    total = data["K"] + data["U"]
    series = np.zeros(len(total))
    for event in events:
        fine = event["probes"][-1]
        if not fine["isolated"]:
            return None
        series[event["step"]] += fine["jump"]
    delta = total - total[0]
    residual = delta - np.cumsum(series)
    return dict(
        net_jump=float(series.sum()),
        end_delta=float(delta[-1]),
        end_residual=float(residual[-1]),
        rms_delta=float(np.sqrt(np.mean(delta**2))),
        rms_residual=float(np.sqrt(np.mean(residual**2))),
        max_abs_residual=float(np.abs(residual).max()),
    )


def _pipeline_evaluator(model, numbers, pairs, radius, scale, hoh_o_mask=None):
    """Isolate training state, precision, mode and gradients from probing."""
    import torch
    from ..calibration import _copy_model

    if isinstance(model, dict) or not getattr(model, "pre_sequence", None):
        raise ValueError("provide a built layer pipeline or an evaluate callback")
    probe = _copy_model(model).double().eval().requires_grad_(False)
    device = next(probe.parameters(), torch.empty(0)).device
    z = torch.tensor(numbers, device=device, dtype=torch.long)
    mask = None if hoh_o_mask is None else torch.tensor(hoh_o_mask, device=device, dtype=torch.bool)

    def evaluate(frames):
        energies, forces = [], []
        for frame in frames:
            edges, offsets = pairs.directed(pairs.active(frame, radius))
            source, target = edges
            order = np.lexsort((source, target))
            x = torch.tensor(frame, device=device, dtype=torch.float64, requires_grad=True)
            data = dict(
                Ra=x,
                Za=z,
                N=[len(z)],
                batch_seg=torch.zeros_like(z),
                idx_i=torch.as_tensor(target[order], device=device),
                idx_j=torch.as_tensor(source[order], device=device),
            )
            if mask is not None:
                data["hoh_o_mask"] = mask
            if pairs.periodic:
                data["offsets"] = torch.as_tensor(offsets[order], device=device)
            with torch.enable_grad():
                result = probe(data)
                value = result.get("E")
                if value is None or value.numel() != 1:
                    raise ValueError("expected a single total energy E, or provide an evaluate callback")
                force = result.get("Fa")
                if force is None:
                    force = -torch.autograd.grad(value, x)[0]
            if force.shape != x.shape:
                raise ValueError("expected a single force vector per atom")
            energies.append(value.detach().item() * scale)
            forces.append(force.detach().cpu().numpy() * scale)
        return energies, forces

    return evaluate


def _intervals(x):
    """Cover whole time intervals and both probing poses by a reusable neighbor list."""
    # If both endpoints are at distance <= d from the start, extrapolating
    # by epsilon changes either atom's bound to (1+2*epsilon)*d. The two
    # atoms can move in opposite directions. Increase the skin for a large
    # single step, otherwise rebuild before an interval could be missed.
    factor = 2 * (1 + 2 * max(_PROBES))
    start = 0
    skin = 2.
    for t in range(1, len(x)):
        required = factor * np.linalg.norm(x[t] - x[start], axis=-1).max()
        if required >= skin:
            if t > start + 1:
                yield start, t, skin
                start = t - 1
                required = factor * np.linalg.norm(x[t] - x[start], axis=-1).max()
            skin = max(2., required * 1.01)
    yield start, len(x), skin


def _calibrate_file(model, path, *, energy_balance=False, **options):
    """Read only the geometry and explicitly requested energy history."""
    with np.load(path, allow_pickle=False) as data:
        required = {"R", "z"}
        if energy_balance:
            required.update({"U", "K"})
        if not required.issubset(data.files):
            raise ValueError(f"missing trajectory fields: {sorted(required-set(data.files))}")
        if {"cells", "lattice", "offsets", "idx_i", "idx_j"} & set(data.files):
            raise ValueError("Contact probes require unwrapped R with at most one fixed cell.")
        if "pbc" in data.files:
            pbc = data["pbc"]
            if (pbc.shape not in ((), (3,)) or pbc.dtype.kind not in "biu"
                    or not np.all(pbc == int("cell" in data.files))):
                raise ValueError("Contact probes require an isolated molecule or a fully periodic fixed cell.")
        return calibrate_continuity(
            model, data["R"], atomic_numbers=data["z"], cell=data.get("cell"),
            hoh_o_mask=data.get("hoh_o_mask"), total_energy=data["U"] + data["K"] if energy_balance else None,
            **options,
        )


def calibrate_continuity(
    model,
    frames,
    *,
    atomic_numbers=None,
    cell=None,
    hoh_o_mask=None,
    cutoff=None,
    evaluate=None,
    energy_scale=1.0,
    energy_tolerance=None,
    force_tolerance=None,
    total_energy=None,
    order=1,
    max_neighbors=None,
    external_cutoff=None,
    max_probes=None,
    suggest=False,
):
    """Measure isolated radius crossings without changing the static verdict.

    Supply unwrapped [frame, atom, 3] coordinates, and optionally a fixed
    periodic [3,3] row-vector cell. The default evaluator uses a private
    FP64 copy of an atomic layer pipeline and requires atomic_numbers.
    For water-dependent role graphs supply the fixed oxygen mask hoh_o_mask.
    A custom evaluate(batch) must return energies [B] and forces [B,N,3]
    in mutually consistent units, rebuilding its own graph for each frame.
    total_energy, when supplied, includes kinetic energy. Its units and those
    of the optional absolute tolerances must match the returned predictions.

    Scores are for the entire model at a radius, not for individual paths.
    With max_probes, count all events but probe only the first K in time
    order. Set it to zero for a geometric census with no network calls.
    A zero event count carries no evidence. Hessian continuity is static only.
    """
    from itertools import islice

    from ase import Atoms

    if max_probes is not None and (type(max_probes) is not int or max_probes < 0):
        raise ValueError("max_probes must be a nonnegative integer")

    report = explain_continuity(
        model, order=order, max_neighbors=max_neighbors, external_cutoff=external_cutoff, suggest=suggest
    )
    x = np.asarray(frames, dtype=np.float64)
    if x.ndim != 3 or x.shape[0] < 2 or not x.shape[1] or x.shape[2] != 3 or not np.isfinite(x).all():
        raise ValueError("expected finite [frames, atoms, 3] positions and at least two frames")
    if cell is not None:
        cell = np.asarray(cell, dtype=np.float64)
        if cell.shape != (3, 3) or not np.isfinite(cell).all() or np.linalg.matrix_rank(cell) != 3:
            raise ValueError("expected one nonsingular fixed 3x3 cell")
    for tolerance in (energy_tolerance, force_tolerance):
        if tolerance is not None and (not np.isfinite(tolerance) or tolerance < 0):
            raise ValueError("tolerances must be finite and non-negative")
    if not np.isfinite(energy_scale) or energy_scale <= 0:
        raise ValueError("energy_scale must be finite and positive")
    if total_energy is not None:
        total_energy = np.asarray(total_energy, dtype=float)
        if total_energy.shape != (len(x),) or not np.isfinite(total_energy).all():
            raise ValueError("expected finite total energy for every frame")
    if atomic_numbers is None:
        if evaluate is None:
            raise ValueError("atomic_numbers are required for built-in evaluation")
        atomic_numbers = np.ones(x.shape[1], dtype=int)
    z = np.asarray(atomic_numbers)
    if z.shape != (x.shape[1],) or not np.issubdtype(z.dtype, np.integer) or np.any(z <= 0):
        raise ValueError("expected positive integer atomic numbers for each atom")
    if hoh_o_mask is not None:
        hoh_o_mask = np.asarray(hoh_o_mask)
        if (
            evaluate is not None
            or hoh_o_mask.shape != z.shape
            or not np.all((hoh_o_mask == 0) | ((hoh_o_mask == 1) & (z == 8)))
        ):
            raise ValueError("hoh_o_mask must mark fixed oxygen atoms for built-in evaluation")
    # All these incidences are rebuilt by the pipeline from the full parent
    # list. Several legs can refer to a single physical crossing.
    atomic = {
        i: c
        for i, c in enumerate(report["checks"])
        if c["graph"] in {"short", "triplet", "bond_angle"}
        or c["graph"].startswith(("edges:", "angles:", "torsions:"))
        or c["reason"] == "hard_multipole_cutoff"
        or (c["graph"] == "long" and external_cutoff is not None)
    }
    cutoffs = {c["cutoff"] for c in atomic.values() if c["cutoff"] is not None}
    if cutoff is None:
        if len(cutoffs) != 1:
            raise ValueError("choose one atomic cutoff explicitly")
        cutoff = next(iter(cutoffs))
    if cutoff not in cutoffs or not np.isfinite(cutoff) or cutoff <= 0:
        raise ValueError("cutoff must identify a reported atomic boundary")
    radius = max(cutoffs)
    if evaluate is None:
        if len(atomic) != len(report["checks"]) or any(
            c["reason"] == "neighbor_cap" for c in atomic.values()
        ):
            raise ValueError("capped or additional graphs require a graph-aware evaluate callback")
        # An inner block can disappear while the outer graph still needs edges.
        radius = external_cutoff or max(
            radius, (getattr(model, "recipe_spec", None) or {}).get("cutoff", 0.0)
        )
    elif energy_scale != 1.0:
        raise ValueError("scale predictions in the evaluate callback")
    # A Core can have finite range while its physical readout needs
    # the complete molecule. Trimming all inputs to the Core radius would
    # introduce an artificial discontinuity in the contact measurement.
    full = evaluate is None and bool(report.get("input_pair_consumers")) and external_cutoff is None
    if evaluate is None and cell is not None and requires_cell(model):
        raise ValueError("This model reads the cell or PBC flags. Supply a periodic evaluate callback.")
    if full:
        if cell is not None:
            raise ValueError("Periodic pair terms require an explicit external_cutoff or an evaluate callback.")
        radius = np.inf
    events, count = [], 0
    for start, stop, skin in _intervals(x):
        atoms = Atoms(numbers=z, positions=x[start], cell=cell, pbc=cell is not None)
        pairs = Pairs(atoms, cutoff, outer=radius, skin=skin, sparse=not full)
        frames = x[start:stop]
        if max_probes is not None:
            count += sum(len(ids) for _, roots in pairs._roots(frames, cutoff) for _, ids, _ in roots)
            rows = list(islice(pairs.events(frames), max_probes - len(events)))
        else:
            rows = list(pairs.events(frames))
            count += len(rows)
        if rows:
            evaluator = evaluate if evaluate is not None else _pipeline_evaluator(
                model, z, pairs, radius, energy_scale, hoh_o_mask
            )
            probe_events(pairs, frames, evaluator, other_radii=cutoffs - {cutoff}, events=rows)
            for row in rows:
                row["step"] += start
                row["list_start"] = start
            events.extend(rows)
    fine = [row["probes"][-1] for row in events if row["probes"][-1]["isolated"]]
    exceed = sum(
        (energy_tolerance is not None and abs(p["jump"]) > energy_tolerance)
        or (force_tolerance is not None and p["max_dF"] > force_tolerance)
        for p in fine
    )
    summary = []
    for index in range(len(events[0]["probes"]) if events else 0):
        probes = [r["probes"][index] for r in events if r["probes"][index]["isolated"]]
        if probes:
            jumps = [abs(p["jump"]) for p in probes]
            summary.append(
                dict(
                    eps=probes[0]["eps"],
                    isolated=len(probes),
                    max_jump=max(jumps),
                    median_jump=float(np.median(jumps)),
                    max_dF=max(p["max_dF"] for p in probes),
                )
            )
    complete = len(fine) == count and bool(fine)
    related = [i for i, c in atomic.items() if c["cutoff"] == cutoff]
    graphs = sorted({atomic[i]["graph"] for i in related})
    if suggest and exceed:
        # Evidence ranks a boundary. Multiple paths can contribute, cancel,
        # or amplify each other. Never assign a measured jump to one row.
        report["design"]["actions"].insert(
            0,
            dict(
                action="review_boundary",
                checks=related,
                advice="Probe the flagged radius with smaller displacements and compare a separately trained candidate.",
            ),
        )
    report["calibration"] = dict(
        input_pairs="callback" if evaluate is not None else "all" if full else radius,
        graph=graphs[0] if len(graphs) == 1 else "shared",
        cutoff=cutoff,
        frames=len(x),
        events=count,
        probed=len(events),
        isolated=len(fine),
        coverage="complete" if complete else "partial" if fine else "unresolved" if count else "no_events",
        energy_tolerance=energy_tolerance,
        force_tolerance=force_tolerance,
        above_tolerance=exceed
        if fine and (energy_tolerance is not None or force_tolerance is not None)
        else None,
        checks=related,
        summary=summary,
        measurements=events,
        net_jump=sum(p["jump"] for p in fine) if complete else None,
        balance=balance({"U": total_energy, "K": 0.0}, events)
        if total_energy is not None and complete
        else None,
    )
    return report
