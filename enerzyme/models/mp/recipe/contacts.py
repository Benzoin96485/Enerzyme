"""Observe radius crossings on an unwrapped trajectory, including periodic strain.

A contact includes both directed edges and the lattice image. Energies and
forces must be in consistent units. The caller owns the model and its graph.
"""

from __future__ import annotations

from functools import partial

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
            if self.periodic:
                s = np.rint(offsets @ np.linalg.inv(atoms.cell.complete().array)).astype(np.int64)
            else:
                s = np.zeros_like(offsets, dtype=np.int64)
            # Keep one member of every reciprocal pair, including self
            # images. They too can cross a radius under strain.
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

    def directed(self, ids, cell=None):
        i, j = self.i[ids], self.j[ids]
        offsets = self.offsets[ids] if cell is None else self.shifts[ids] @ cell
        return np.stack([np.r_[j, i], np.r_[i, j]]), np.vstack([offsets, -offsets])

    def _roots(self, frames, radius):
        """Both simple roots of |d + t v|² = rc², including short reentries."""

        def dot(u, w):
            return np.einsum("ij,ij->i", u, w)

        radius = self.cutoff if radius is None else radius
        a = self.vectors(frames[0])
        da = np.linalg.norm(a, axis=1)
        for step, pos in enumerate(frames[1:], 1):
            b = self.vectors(pos)
            db = np.linalg.norm(b, axis=1)
            v = b - a

            # The strict masks own the endpoints. A root rounded just past
            # 1 can otherwise lose an exit or double-count the next entry.
            aa = dot(v, v)
            av, bv = dot(a, v), dot(b, v)
            changed = (da < radius) != (db < radius)
            # Evaluate the discriminant at an inside point (positive sum).
            near = np.minimum(da, db)
            disc = np.where(da < db, av, bv)**2 + aa * (radius - near) * (radius + near)
            # Two outside endpoints can enclose a strict interior interval.
            # Test its minimum directly so a tangent gives no switches.
            twice = (da >= radius) & (db >= radius) & (av < 0) & (bv > 0)
            ids = np.flatnonzero(twice)
            if len(ids):
                closest = a[ids] - (av[ids] / aa[ids])[:, None] * v[ids]
                minimum = np.linalg.norm(closest, axis=1)
                twice[ids] = minimum < radius
                disc[ids] = aa[ids] * (radius - minimum) * (radius + minimum)
            # Solve from each outside endpoint with the conjugate root.
            switches = []
            for leaving, distance, slope in ((False, da, -av), (True, db, bv)):
                ids = np.flatnonzero((changed | twice) & (distance >= radius))
                r = distance[ids]
                t = (r - radius) * (r + radius) / (slope[ids] + np.sqrt(disc[ids]))
                if not np.all((0 <= t) & (t < 1)):
                    raise ValueError("Unresolved cutoff crossing. Use closer trajectory frames.")
                switches.append((1 - t if leaving else t, ids, leaving))
            yield step, switches
            a, da = b, db

    def events(self, frames, radius=None):
        for step, switches in self._roots(frames, radius):
            yield from self._step_events(step, switches)

    def _step_events(self, step, switches):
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


class _StrainedPairs(Pairs):
    """Interpolate Cartesian positions and the three lattice rows together."""

    def vectors(self, frame):
        return frame[self.j] - frame[self.i] + self.shifts @ frame[-3:]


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


def _strain_events(rows):
    """Group exact coincidences only. A partial group fails the isolation test."""
    from itertools import groupby

    for (step, alpha), hits in groupby(rows, key=lambda r: (r["step"], r["alpha"])):
        same = list(hits)
        if len(same) == 1:
            yield same[0]
        else:
            members = [{k: row[k] for k in ("pair", "i", "j", "shift", "leaving")} for row in same]
            yield dict(step=step, alpha=alpha, group=members)


def _strain_probe(evaluate, frames):
    """Return energies and all conjugate forces for a changing row lattice."""
    r, cell = frames[:, :-3], frames[:, -3:]
    energy, force, stress = (np.asarray(t, dtype=float) for t in evaluate(r, cell))
    if force.shape != r.shape or stress.shape != cell.shape or not np.isfinite(stress).all():
        raise ValueError("expected atomic forces and a finite full stress tensor for every cell")
    # V sigma = -R^T F + H^T dE/dH. The last three rows carry minus
    # the lattice derivative at fixed Cartesian positions. This removes
    # the atomic virial already accounted for by the position work.
    volume = np.abs(np.linalg.det(cell))[:, None, None]
    derivative = np.linalg.solve(cell.transpose(0, 2, 1), volume * stress + r.transpose(0, 2, 1) @ force)
    force = np.concatenate((force, -derivative), axis=1)
    return energy, force, stress


def probe_events(pairs, frames, evaluate, *, other_radii=(), events=None, fractions=_PROBES, masks=None):
    """Probe displacements on both sides of a crossing, in fractions of one frame step."""
    from .contact_resolution import compare_masks

    if events is None:
        events = list(pairs.events(frames))
    for event in events:
        event["probes"] = []
    # Bound the coordinate batch even for trajectories with many switches.
    for start in range(0, len(events), 32):
        for eps in fractions:
            samples = []
            for event in events[start : start + 32]:
                t = event["step"]
                d = frames[t] - frames[t - 1]
                r = frames[t - 1] + event["alpha"] * d
                x, y = r - eps * d, r + eps * d
                diff = np.setxor1d(pairs.active(x), pairs.active(y))
                # A second pair could enter and leave within the probe, so
                # comparing only the endpoint masks does not establish isolation.
                wanted = sorted(m["pair"] for m in event.get("group", [event]))
                if (
                    not np.array_equal(diff, wanted)
                    or sum(1 for _ in pairs.events((x, y))) != len(wanted)
                    or any(next(pairs.events((x, y), radius), None) is not None for radius in other_radii)
                ):
                    event["probes"].append(dict(eps=eps, isolated=False))
                    continue
                samples.append((event, x, y, d))
            if not samples:
                continue
            rows, x, y, d = zip(*samples)
            positions = np.concatenate((x, y))
            if masks is not None:
                masks.clear()
            stress = None
            if isinstance(pairs, _StrainedPairs):
                energy, force, stress = _strain_probe(evaluate, positions)
            else:
                energy, force = (np.asarray(v, dtype=float) for v in evaluate(positions))
            if energy.shape != (len(positions),) or force.shape != positions.shape:
                raise ValueError("expected one energy and one force array per input frame")
            if not np.isfinite(energy).all() or not np.isfinite(force).all():
                raise ValueError("nonfinite energy or force")
            e0, e1 = np.split(energy, 2)
            f0, f1 = np.split(force, 2)
            jump = e1 - e0 + eps * np.sum((f0 + f1) * d, axis=(1, 2))
            df = np.abs(f0 - f1)[:, :len(pairs.initial)].max(axis=(1, 2))
            if stress is not None:
                s0, s1 = np.split(stress, 2)
                ds = np.abs(s1 - s0).max(axis=(1, 2))
            for i, row in enumerate(rows):
                probe = dict(eps=eps, isolated=True, jump=float(jump[i]), max_dF=float(df[i]))
                # A scale for deciding when to spend an extra evaluation.
                # This heuristic is not a bound on network roundoff.
                probe["roundoff"] = float(64 * np.finfo(float).eps * max(abs(e0[i]), abs(e1[i])))
                if masks is not None:
                    probe["masks"] = compare_masks(masks[i], masks[i + len(rows)])
                if stress is not None:
                    probe["max_dstress"] = float(ds[i])
                row["probes"].append(probe)
    return events


def _cutoff_dtype(model, input_dtype):
    """Precision seen by the strict predicate after a direct distance layer."""
    # BaseFFCore can narrow every geometry field between the first two
    # layers, including the lengths used to select the short-range graph.
    boundary = getattr(model, "_precision_after_geometry", None)
    return input_dtype if boundary is None else boundary.dtype


def _input_resolution(model, events, states, cell, cutoff):
    """Replay both directions through the first strict cutoff, including graph casts."""
    import torch
    from ..fusion import coverage_range
    from .precision_report import _format

    prefix = coverage_range(model)
    if prefix is None or prefix[1].cutoff_sr != cutoff:
        return None
    try:
        device, dtype = _format(model)
    except ValueError:
        return None
    if dtype not in (torch.float32, torch.float64):
        return None
    distance_dtype = _cutoff_dtype(model, dtype)
    summary = []
    for index, eps in enumerate(_PROBES):
        cases = [(r, m) for r in events if r["probes"][index]["isolated"] for m in r.get("group", [r])]
        if not cases:
            continue
        # Gather only the two endpoints, not a full frame per contact. As in
        # the evaluator, interpolate image offsets before casting graph inputs.
        step = np.array([r["step"] for r, _ in cases])
        alpha = np.array([r["alpha"] for r, _ in cases])[:, None, None]
        ids = np.array([[m["i"], m["j"]] for _, m in cases])
        a, b = states[step[:, None] - 1, ids], states[step[:, None], ids]
        delta = b - a
        x = a + alpha * delta
        offsets = None
        if cell is not None:
            lattice = np.broadcast_to(cell, (len(states), 3, 3))
            dc = lattice[step] - lattice[step - 1]
            c = lattice[step - 1] + alpha * dc
            shifts = np.array([m["shift"] for _, m in cases])
            image = np.einsum("ni,nsij->nsj", shifts, np.stack((c - eps * dc, c + eps * dc), 1))
            offsets = torch.tensor(np.stack((image, -image), 2).reshape(-1, 3), device=device, dtype=dtype)
        xyz = np.stack((x - eps * delta, x + eps * delta), 1)
        pos = torch.tensor(xyz.reshape(-1, 3), device=device, dtype=dtype)
        i = torch.arange(len(pos), device=device)
        expected = torch.tensor([m["leaving"] for _, m in cases], device=device)
        inside = torch.stack((expected, ~expected), 1)[:, :, None]

        def check(coords, images, comparison_dtype):
            raw = prefix[0].get_output(coords, i, i ^ 1, images)["Dij"]
            distance = raw.to(dtype=comparison_dtype).reshape(-1, 2, 2)
            good = (torch.isfinite(distance) & ((distance < cutoff) == inside)).all(dim=(1, 2))
            return good.cpu().numpy(), distance

        resolved, distances = check(pos, offsets, distance_dtype)
        # Isolate input rounding by evaluating the stored coordinates and
        # image offsets in FP64 without narrowing the resulting distances.
        rounded = resolved if dtype == distance_dtype == torch.float64 else check(
            pos.double(), None if offsets is None else offsets.double(), torch.float64
        )[0]
        row = dict(eps=eps, tested=len(cases), rounded=int(rounded.sum()), resolved=int(resolved.sum()))
        if not resolved.all():
            k = int(np.flatnonzero(~resolved)[0])
            event, member = cases[k]
            d = distances[k]
            row["first_unresolved"] = dict(
                step=event["step"], alpha=event["alpha"], i=member["i"], j=member["j"],
                shift=member["shift"], leaving=member["leaving"], rounded=bool(rounded[k]),
                distances=d.tolist() if torch.isfinite(d).all() else None,
            )
        summary.append(row)
    if summary:
        result = dict(dtype=str(dtype), summary=summary)
        if distance_dtype != dtype:
            result["distance_dtype"] = str(distance_dtype)
        return result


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


def _pipeline_evaluator(model, numbers, pairs, radius, scale, inputs, *, masks=None):
    """Isolate training state, precision, mode and gradients from probing."""
    from contextlib import nullcontext

    import torch
    from ..calibration import _copy_model

    if isinstance(model, dict) or not getattr(model, "pre_sequence", None):
        raise ValueError("provide a built layer pipeline or an evaluate callback")

    probe = device = z = None
    observe = None

    def evaluate(frames, cells=None, *, directed=None, selector=None):
        nonlocal probe, device, z, inputs, observe
        # A window with only unresolved crossings never needs a model copy.
        if probe is None:
            probe = _copy_model(model).double().eval().requires_grad_(False)
            if masks is not None:
                from .contact_resolution import observe_masks

                observe = observe_masks(probe, pairs.cutoff)
            device = next(probe.parameters(), torch.empty(0)).device
            z = torch.tensor(numbers, device=device, dtype=torch.long)
            inputs = {k: value.to(device=device) for k, value in inputs.items()}
        energies, forces, stresses = [], [], []
        for index, frame in enumerate(frames):
            cell = None if cells is None else cells[index]
            if directed is None:
                state = frame if cell is None else np.vstack((frame, cell))
                edges, offsets = pairs.directed(pairs.active(state, radius), cell)
            else:
                edges, offsets = directed[index]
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
            data.update(inputs)
            if pairs.periodic:
                data["offsets"] = torch.as_tensor(offsets[order], device=device)
            select = partial(selector, index) if selector is not None else None
            recording = observe.frame(masks, select) if observe is not None else nullcontext()
            with torch.enable_grad(), recording:
                if cell is None:
                    result = probe(data)
                else:
                    from ..stress import energy_forces_stress

                    data.update(cell=torch.as_tensor(cell, device=device), pbc=z.new_ones(3, dtype=torch.bool))
                    result = energy_forces_stress(probe, data)
                    stresses.append(result["stress"].detach().cpu().numpy() * scale)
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
        return (energies, forces) if cells is None else (energies, forces, stresses)

    return evaluate


def _sample_selector(pairs, frames, evaluator, row, eps, select):
    """Run one isolated bracket with an intervention on the private model."""
    probe, = probe_events(pairs, frames, partial(evaluator, selector=select),
                          events=[dict(row)], fractions=(eps,))
    return probe["probes"][0]


def _intervals(x, *, outer=None):
    """Cover whole time intervals and both probing poses by a reusable neighbor list."""
    factor = 1 + 2 * max(_PROBES)

    def needed(initial, current):
        delta = current - initial
        strain = 0.
        if outer is not None:
            # For every (even unlisted) image, d(t) = d0 (I + A) + qj - qi.
            # The perturbations A and q interpolate linearly. Inflate both
            # bounds for probes extending beyond the segment endpoints.
            a = np.linalg.solve(initial[-3:], delta[-3:])
            strain = factor * np.linalg.norm(a, ord=2)
            if strain >= 1.:
                return np.inf
            delta = delta[:-3] - initial[:-3] @ a
        motion = 2 * factor * np.linalg.norm(delta, axis=-1).max()
        return motion if outer is None else (motion + outer * strain) / (1 - strain)

    start = 0
    skin = 2.
    for t in range(1, len(x)):
        required = needed(x[start], x[t])
        if required >= skin:
            if t > start + 1:
                yield start, t, skin
                start = t - 1
                required = needed(x[start], x[t])
            if not np.isfinite(required):
                raise ValueError("Use closer trajectory frames to bound cell distortion over each step.")
            skin = max(2., required * 1.01)
    yield start, len(x), skin


def _calibrate_file(model, path, *, energy_balance=False, source_ids=None, **options):
    """Read geometry, fixed network inputs and explicitly requested energy history."""
    from ....certification.inputs import _npz_inputs

    with np.load(path, allow_pickle=False) as data:
        required = {"R", "z"}
        if energy_balance:
            required.update({"U", "K"})
        if not required.issubset(data.files):
            raise ValueError(f"missing trajectory fields: {sorted(required-set(data.files))}")
        if {"cells", "lattice", "offsets", "idx_i", "idx_j"} & set(data.files):
            raise ValueError("Contact probes require unwrapped R and optional row lattices in cell.")
        if "pbc" in data.files:
            pbc = data["pbc"]
            if (pbc.shape not in ((), (3,)) or pbc.dtype.kind not in "biu"
                    or not np.all(pbc == int("cell" in data.files))):
                raise ValueError("Contact probes require an isolated molecule or fully periodic cells.")
        x, z = data["R"], data["z"]
        if x.ndim != 3 or z.ndim != 1:
            raise ValueError("Expected R[frames, atoms, 3] and z[atoms].")
        inputs, _ = _npz_inputs(data, len(x), len(z), fixed=True, source_ids=source_ids)
        return calibrate_continuity(
            model, x, atomic_numbers=z, cell=data.get("cell"), graph_inputs=inputs,
            total_energy=data["U"] + data["K"] if energy_balance else None,
            **options,
        )


def calibrate_continuity(
    model,
    frames,
    *,
    atomic_numbers=None,
    cell=None,
    hoh_o_mask=None,
    graph_inputs=None,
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
    stress=False,
):
    """Measure isolated radius crossings without changing the static verdict.

    Supply unwrapped [frame, atom, 3] coordinates. For periodic systems
    use a fixed [3,3] lattice or one row lattice per frame [frame,3,3]. The default evaluator uses a private
    FP64 copy of an atomic layer pipeline and requires atomic_numbers.
    For a direct distance and range split in evaluation mode, input_resolution
    separately checks both directed contact distances at the graph input
    precision. It does not evaluate the network or rebuild an external list.
    For water-dependent role graphs supply the fixed oxygen mask hoh_o_mask.
    graph_inputs can supply fixed Q, S, Q_init_a, S_init_a, cluster_ids
    and hoh_o_mask for the built-in evaluator.
    With both max_neighbors and an explicit cutoff, the built-in
    evaluator tests directed nearest-neighbor replacements at equal
    distance. Results are under swaps instead of radius calibration.
    A custom evaluate(batch) must return energies [B] and forces [B,N,3]
    in mutually consistent units, rebuilding its own graph for each frame.
    With one cell per frame or stress=True, evaluate(positions, cells)
    must also return [B,3,3] full stress, positive in tension.
    total_energy, when supplied, includes kinetic energy. Its units and those
    of the optional absolute tolerances must match the returned predictions.

    Scores are for the entire model at a radius, not for individual paths.
    resolution compares each event across displacements and can perform an
    extra bracket when the signal collapses. The built-in evaluator observes
    window and branch activity in its private FP64 copy. A larger plateau
    needs matching work or force evidence when the lost decisions are
    restored at the fine coordinates. input_resolution independently tests
    the model's declared geometry precision.
    The fields max_jump, max_dF and optionally max_dstress in resolution
    are the resulting per-event maxima for assessment. A lost switch
    counts towards unresolved even if two brackets confirm a violation.
    Such events preclude a cumulative net_jump or balance.
    With max_probes, count all events but examine only the first K radius
    crossings in time order or K swap candidates in frame and receiver
    order. Excluded candidates consume the same budget. Set it to zero
    for a geometric census with no network calls.
    A zero event count carries no evidence. Hessian continuity is static only.
    """
    from itertools import islice

    from ase import Atoms

    from .contact_resolution import needs_recheck, resolve, summarize

    if max_probes is not None and (type(max_probes) is not int or max_probes < 0):
        raise ValueError("max_probes must be a nonnegative integer")

    report = explain_continuity(
        model, order=order, max_neighbors=max_neighbors, external_cutoff=external_cutoff, suggest=suggest
    )
    x = np.asarray(frames, dtype=np.float64)
    if x.ndim != 3 or x.shape[0] < 2 or not x.shape[1] or x.shape[2] != 3 or not np.isfinite(x).all():
        raise ValueError("expected finite [frames, atoms, 3] positions and at least two frames")
    if type(stress) is not bool or (stress and cell is None):
        raise ValueError("Stress probes require a fully periodic cell and a boolean stress flag.")
    moving = False
    if cell is not None:
        cell = np.asarray(cell, dtype=np.float64)
        if (cell.shape not in ((3, 3), (len(x), 3, 3)) or not np.isfinite(cell).all()
                or np.any(np.linalg.matrix_rank(cell) != 3)):
            raise ValueError("expected a nonsingular 3x3 cell or one per frame")
        moving = cell.ndim == 3 and np.any(cell != cell[0])
        if moving and total_energy is not None:
            raise ValueError("A variable cell exchanges work. Use a fixed cell for energy balance.")
        stress = stress or cell.ndim == 3
        if stress:
            cell = np.broadcast_to(cell, (len(x), 3, 3))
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
    from ....certification.inputs import _AUX_INPUTS, _aux_inputs

    inputs = {} if graph_inputs is None else dict(graph_inputs)
    if hoh_o_mask is not None:
        if "hoh_o_mask" in inputs:
            raise ValueError("Provide hoh_o_mask only once.")
        inputs["hoh_o_mask"] = hoh_o_mask
    if inputs.keys() - set(_AUX_INPUTS) or (inputs and evaluate is not None):
        raise ValueError("Use only supported fixed graph_inputs with the built-in evaluator.")
    if inputs:
        import torch

        inputs = _aux_inputs(inputs, torch.as_tensor(z))
    if max_neighbors is not None and evaluate is None and cutoff is not None:
        from .neighbor_swaps import probe_swaps

        if any(v is not None for v in (total_energy, energy_tolerance, force_tolerance, external_cutoff)):
            raise ValueError("Swap probes do not support a second radius, energy balance or contact tolerances.")
        report["swaps"] = probe_swaps(
            model, report, x, z, cell, inputs, max_neighbors, cutoff, energy_scale, max_probes, stress
        )
        return report
    # All these incidences are rebuilt by the pipeline from the full parent
    # list. Several legs can refer to a single physical crossing.
    atomic = {
        i: c
        for i, c in enumerate(report["checks"])
        if c["graph"] in {"short", "triplet", "bond_angle"}
        or c["graph"].startswith(("edges:", "angles:", "torsions:"))
        or c.get("operation") == "multipole_field" or c.get("role") == "pair_energy"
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
        # Scalar thresholds (e.g. a receiver mass floor) are recomputed
        # inside the model. Neither these nor fixed-branch proof gaps
        # introduce another geometric graph or a candidate crossing radius.
        extra = (c for i, c in enumerate(report["checks"]) if i not in atomic)
        if any(c["graph"] not in {"scalar", "source", "fixed"} or c["cutoff"] is not None for c in extra) or any(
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
    # A multipole field has a known finite kernel radius already in cutoffs.
    full = evaluate is None and external_cutoff is None and any(
        reader["layer"] != "multipole_field" for reader in report.get("input_pair_consumers", ())
    )
    if evaluate is None and cell is not None and not stress and requires_cell(model):
        raise ValueError("This model reads the cell or PBC flags. Supply a periodic evaluate callback or request stress.")
    if evaluate is None and cell is not None and report.get("molecular_pair_outputs"):
        raise ValueError("All-to-all molecular interactions do not use periodic images. Provide an evaluate callback.")
    if full:
        if cell is not None:
            raise ValueError("Periodic pair terms require an explicit external_cutoff or an evaluate callback.")
        radius = np.inf
    events, count, probed = [], 0, 0
    states = np.concatenate((x, cell), axis=1) if stress else x
    kind = _StrainedPairs if stress else Pairs
    outer = max(radius, *cutoffs)
    for start, stop, skin in _intervals(states, outer=outer if stress else None):
        atoms = Atoms(numbers=z, positions=x[start], cell=cell[start] if stress else cell, pbc=cell is not None)
        pairs = kind(atoms, cutoff, outer=outer, skin=skin, sparse=not full)
        frames = states[start:stop]
        rows = []
        for step, switches in pairs._roots(frames, cutoff):
            # Count every crossing, sorting and materializing only steps still in budget.
            remaining = None if max_probes is None else max(0, max_probes - count)
            rows.extend(islice(pairs._step_events(step, switches), remaining))
            count += sum(len(ids) for _, ids, _ in switches)
        if rows:
            probed += len(rows)
            if stress:
                rows = list(_strain_events(rows))
            masks = [] if evaluate is None else None
            evaluator = evaluate if evaluate is not None else _pipeline_evaluator(
                model, z, pairs, radius, energy_scale, inputs, masks=masks
            )
            options = dict(other_radii=cutoffs - {cutoff}, masks=masks)
            probe_events(pairs, frames, evaluator, events=rows, **options)
            # Recheck the very same contact, never aggregate maxima across
            # events. Keep the two public endpoint summaries comparable.
            pending = [row for row in rows if needs_recheck(row)]
            if pending:
                probes = probe_events(pairs, frames, evaluator, events=[dict(row) for row in pending],
                                      fractions=(_PROBES[0] / 10,), **options)
                for row, check in zip(pending, probes):
                    row["recheck"] = check["probes"][0]
            for row in rows:
                if row["probes"][-1]["isolated"]:
                    sample = partial(_sample_selector, pairs, frames, evaluator, row) if masks is not None else None
                    row["resolution"] = resolve(row, sample)
                row["step"] += start
                row["list_start"] = start
            events.extend(rows)
    measured = [row for row in events if row["probes"][-1]["isolated"]]
    resolution = summarize(measured)
    fine = [row["probes"][-1] for row in measured]
    groups = sum("group" in row for row in measured)
    singles = len(fine) - groups
    exceed = sum(
        (energy_tolerance is not None and row["resolution"]["max_jump"] > energy_tolerance)
        or (force_tolerance is not None and row["resolution"]["max_dF"] > force_tolerance)
        for row in measured
    )
    summary = []
    for index in range(len(events[0]["probes"]) if events else 0):
        valid = [row for row in events if row["probes"][index]["isolated"]]
        probes = [row["probes"][index] for row in valid]
        if probes:
            jumps = [abs(p["jump"]) for p in probes]
            summary.append(
                dict(
                    eps=probes[0]["eps"],
                    isolated=sum("group" not in r for r in valid),
                    max_jump=max(jumps),
                    median_jump=float(np.median(jumps)),
                    max_dF=max(p["max_dF"] for p in probes),
                )
            )
            if stress:
                summary[-1]["coincident_groups"] = len(valid) - summary[-1]["isolated"]
                summary[-1]["max_dstress"] = max(p["max_dstress"] for p in probes)
    # A collective result can violate a budget. Even a zero result
    # cannot resolve the individual edges or rule out cancellation.
    complete = singles == count and bool(fine)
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
        cell_path="linear" if moving else "fixed" if cell is not None else "isolated",
        input_pairs="callback" if evaluate is not None else "all" if full else radius,
        graph=graphs[0] if len(graphs) == 1 else "shared",
        cutoff=cutoff,
        frames=len(x),
        events=count,
        probed=probed,
        isolated=singles,
        coincident_groups=groups,
        coverage="complete" if complete else "partial" if fine else "unresolved" if count else "no_events",
        energy_tolerance=energy_tolerance,
        force_tolerance=force_tolerance,
        above_tolerance=exceed
        if fine and (energy_tolerance is not None or force_tolerance is not None)
        else None,
        checks=related,
        summary=summary,
        measurements=events,
        resolution=resolution,
        net_jump=sum(p["jump"] for p in fine) if complete and not resolution["unresolved"] else None,
        balance=balance({"U": total_energy, "K": 0.0}, events)
        if total_energy is not None and complete and not resolution["unresolved"]
        else None,
    )
    if evaluate is None and fine:
        resolution = _input_resolution(model, events, states, cell, cutoff)
        if resolution is not None:
            report["calibration"]["input_resolution"] = resolution
    return report
