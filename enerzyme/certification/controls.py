"""Fixed-pose diagnostics outside the random rotation confidence statement."""

import math

from .inputs import _ATOM_INPUTS, embedding_inputs


_TRANSLATION = (.25, -.5, .75)
_ACTIONS = ("rotation", "inversion", "translation", "reverse_atoms", "shuffle_atoms", "reverse_edges")


def _reverse_edges(data, dtype):
    """Change edge order only, declining an identical input at model precision."""
    reverse = dict(data, **{k: data[k].flip(0) for k in ("idx_i", "idx_j", "offsets")})
    if (not data["idx_i"].equal(reverse["idx_i"]) or not data["idx_j"].equal(reverse["idx_j"])
            or not data["offsets"].to(dtype).equal(reverse["offsets"].to(dtype))):
        return reverse


def _reimage(data, dtype):
    """Change one periodic representative, keeping each Rj - Ri + offset fixed."""
    import torch

    x, i, j, offsets = (data[k] for k in ("Ra", "idx_i", "idx_j", "offsets"))
    if len(x) < 2:  # Moving the only atom is just a global translation.
        return
    cell = data["cell"].reshape(3, 3)
    if "pbc" in data:
        cell = cell[data["pbc"].reshape(-1).bool().expand(3)]
        if not len(cell):
            return
    # Prefer turning an existing image into a direct neighbor. Even with
    # no real-space edges, reciprocal interactions can depend on the sites.
    pairs = i != j
    crossing = pairs & offsets.ne(0).any(1)
    atom, shift = 0, cell[0]
    if pairs.any():
        # Neighbor list backends may return the same edges in different orders.
        # Select the lexicographic minimum without sorting the model inputs.
        rows, = torch.where(crossing if crossing.any() else pairs)
        for key in (i, j, *offsets.T):
            if rows.numel() == 1:
                break
            values = key.index_select(0, rows)
            rows = rows[values == values.min()]
        edge = int(rows[0])
        atom = int(j[edge])
        if crossing[edge]:
            # Slabs and wires need only the independent periodic rows.
            lattice = (torch.linalg.solve(cell.T, offsets[edge]) if len(cell) == 3 else
                       torch.linalg.lstsq(cell.T, offsets[edge]).solution).round()
            if lattice.any():
                shift = lattice @ cell
    moved = x.clone()
    moved[atom] += shift
    sign = (i == atom).to(x) - (j == atom).to(x)
    images = offsets + sign[:, None] * shift
    if moved[atom].to(dtype).equal(x[atom].to(dtype)) and images.to(dtype).equal(offsets.to(dtype)):
        return
    return (dict(data, Ra=moved, offsets=images),
            dict(atom=atom, shift=shift.tolist(), incident_rows=int(sign.count_nonzero())))


def _reindex(data, order, *, scalars=None):
    """Reindex atom attributes and edge endpoints, leaving edge rows in place."""
    inverse = order.argsort()
    moved = dict(data)
    atoms = [k for k, scope in (scalars or {}).items() if scope == "atom"]
    for key in ("Ra", "Za", "batch_seg", *_ATOM_INPUTS, *atoms):
        if key in data:
            moved[key] = data[key][order]
    for key in ("idx_i", "idx_j"):
        moved[key] = inverse[data[key]]
    return moved, inverse


def fixed_controls(model, data, actions, *, seed, fields, autocast_dtype):
    from ..models.mp.recipe.precision_report import _fixed_execution, _format

    with _fixed_execution(_format(model), models=(model,)):
        return _probe(model, data, actions, seed=seed, fields=fields, autocast_dtype=autocast_dtype)[0]


def _pose(model, args, q, autocast_dtype=None, *, stress, require_double=False):
    """Align observations for a molecule or a single right-deformed cell."""
    import torch

    from ..models.mp.recipe.precision_report import NonfinitePrediction, _aligned, _evaluate

    if not stress:
        return _evaluate(model, args, q, autocast_dtype, require_double=require_double)
    from ..models.mp.stress import energy_forces_stress

    out = energy_forces_stress(model, args)
    e, f = _aligned(out, args["Ra"].shape, q, require_double=require_double)
    if require_double and out["stress"].dtype != torch.float64:
        raise ValueError("FP64 control needs double precision stress.")
    tensor = out["stress"].detach().cpu().double()
    if not torch.isfinite(tensor).all():
        raise NonfinitePrediction("stress", tensor)
    return e, f, q @ tensor @ q.T


def _member_gaps(base, other):
    from ..models.mp.recipe.precision_report import _worst_member
    from ._dyadic import distance_upper

    yield _worst_member(base[0], other[0])
    yield _worst_member(base[1], other[1])
    if len(base) == 3:
        yield None, distance_upper(base[2].flatten(), other[2].flatten())


def _gaps(base, other):
    return tuple(gap for _, gap in _member_gaps(base, other))


def _cross_force(energies, coordinates, other):
    """Worst member's dE_i/dR_j for the *other* molecule, before summing energies."""
    import torch

    from ..certification._dyadic import distance_upper

    if not energies.requires_grad:
        return
    worst = 0.
    for member, value in enumerate(energies.reshape(-1)):
        grad, = torch.autograd.grad(value, coordinates, retain_graph=True, allow_unused=True)
        if grad is None:
            return
        part = grad[other].detach().double().cpu().flatten()
        if not torch.isfinite(part).all():
            from ..models.mp.recipe.precision_report import NonfinitePrediction

            exc = NonfinitePrediction("cross_Fa", part)
            exc.witness["member"] = member
            raise exc
        worst = max(worst, distance_upper(part, torch.zeros_like(part)))
    return worst


def _check_pair(model, fmt, previous, current, scale, report):
    """Compare against actual collated predictions, including local fragment indices."""
    import torch

    from ..models.mp.recipe.precision_report import NonfinitePrediction, _aligned, _prepare
    from ..diagnostics.harness import pack_graphs

    if previous[1].keys() != current[1].keys():
        report.setdefault("reason", f"Frames {previous[0]} and {current[0]} have different optional inputs.")
        return

    complete = True
    for pair in ((previous, current), (current, previous)):
        packed = pack_graphs([g for _, g, _ in pair], scalars=embedding_inputs(model))
        inputs = _prepare(packed, *fmt, None)
        xyz = inputs["Ra"]
        with torch.autocast(fmt[0].type, enabled=False):
            out = model(inputs)
        if out["E"].shape[:1] != (2,) or out["Fa"].shape[:1] != (sum(packed["N"]),):
            report.setdefault("reason", "Expected one energy per structure and one force per atom per member.")
            complete = False
            continue
        start = 0
        for slot, (index, graph, alone) in enumerate(pair):
            end = start + len(graph["Za"])
            part = dict(E=out["E"][slot:slot + 1], Fa=out["Fa"][start:end])
            key = dict(frame=index, partner=pair[1 - slot][0], slot=slot)
            other = slice(0, start) if slot else slice(end, None)
            try:
                joined = _aligned(part, graph["Ra"].shape, None)
                cross = _cross_force(part["E"], xyz, other)
            except NonfinitePrediction as exc:
                exc.witness.update(action="batch", **key)
                raise
            gaps = dict(zip(("E", "Fa"), _gaps(alone, joined), strict=True))
            if cross is None:
                report.setdefault("disconnected", key)
            else:
                gaps["cross_Fa"] = cross
            for field, gap in gaps.items():
                if field not in report or scale * gap > report[field]["value"]:
                    report[field] = dict(key, value=scale * gap)
                    if field == "Fa":
                        report[field]["reference_norm"] = alone[1].flatten(1).norm(dim=1).max().item() * scale
            start = end
    if complete:
        report["pairs"] += 1


def _probe(model, data, actions, *, seed, fields=("E", "Fa"), autocast_dtype=None, rotate=False,
           monitor=None, witness=None, translation=None):
    """Evaluate one graph inside the caller's fixed execution context."""
    import torch

    from ..models.mp.recipe.precision_report import NonfinitePrediction, _format, _prepare

    eye = torch.eye(3, dtype=torch.double)
    fmt = _format(model)
    results = {}
    controls = dict(errors=results, reference="identity_pose", scope="fixed_controls_without_probability_limits")

    original = None

    def evaluate(label, graph, q):
        nonlocal original
        args = _prepare(graph, *fmt, q)
        if translation is not None and label == "identity":
            original = args["Ra"].detach()
        if translation is not None and label == "translation":
            # Compare the two executed inputs relative to atom zero. Recenter
            # only this diagnostic copy. Preserve both model calls and VJPs.
            x, y = original.double(), args["Ra"].detach().double()
            delta = ((y - y[:1]) - (x - x[:1])).abs().max().item()
            if not math.isfinite(delta):
                raise ValueError("Nonfinite translated coordinates at the model input precision.")
            controls["relative_input_max"] = delta
            controls["unresolved_translation"] = torch.equal(x, y)
        if monitor is not None:
            monitor(label, args)
        try:
            return _pose(model, args, q, autocast_dtype, stress="stress" in fields)
        except NonfinitePrediction as exc:
            exc.witness.update(action=label, seed=seed)
            if label == "reimage":
                exc.witness.update(controls["reimage"])
            if label == "translation":
                exc.witness["shift"] = shift.tolist()
            raise

    def observe(label, graph, q=eye, inverse=None):
        e, f, *extra = evaluate(label, graph, q)
        if inverse is not None:
            f = f[:, inverse]
        members, delta = zip(*_member_gaps(base, (e, f, *extra)))
        if not all(map(math.isfinite, delta)):
            raise ValueError(f"Non-finite difference in {label} control.")
        if witness is not None and label in _ACTIONS:
            # Match the report's ties in action order, then frame order.
            # Save just this pair and its *observed* residual, including
            # any device noise. Never rerun the candidate to explain it.
            rank = (delta[1], -_ACTIONS.index(label))
            if not witness or rank > witness["rank"]:
                witness.update(rank=rank, base=data, transformed=graph, q=q,
                               inverse=inverse, residual=f - base[1], action=label, member=members[1])
        results[label] = {k: v for k, v in zip(("E", "Fa", "stress"), delta) if k in fields}
        return e, f, *extra

    base = evaluate("identity", data, eye)
    repeat = observe("repeat", data)
    if rotate:
        from ..models.mp.recipe.precision_report import _haar

        rotation = _haar(torch.Generator().manual_seed(seed))
        observe("rotation", data, rotation)
    if "inversion" in actions:
        observe("inversion", data, -eye)
    if "translation" in actions:
        shift = data["Ra"].new_tensor(_TRANSLATION if translation is None else translation)
        observe("translation", dict(data, Ra=data["Ra"] + shift))
    if "permutation" in actions:
        n = len(data["Ra"])
        controls["shuffle_seed"] = seed
        original = torch.arange(n)
        reverse = original.flip(0)
        shuffle = torch.randperm(n, generator=torch.Generator().manual_seed(seed))
        # A random draw can repeat a control we already ran. Move every
        # atom by one position when a third distinct order is possible.
        if n >= 3 and (shuffle.equal(original) or shuffle.equal(reverse)):
            controls["shuffle_shift"] = 1 if shuffle[0] == 0 else -1
            shuffle = original.roll(controls["shuffle_shift"])
        for name, order in (("reverse_atoms", reverse), ("shuffle_atoms", shuffle)):
            if order.equal(original) or (name == "shuffle_atoms" and order.equal(reverse)):
                controls.setdefault("skipped_permutations", []).append(name)
                continue
            graph, inverse = _reindex(data, order, scalars=embedding_inputs(model))
            observe(name, graph, inverse=inverse)
        reversed_edges = _reverse_edges(data, fmt[1])
        if reversed_edges is None:
            controls.setdefault("skipped_permutations", []).append("reverse_edges")
        else:
            observe("reverse_edges", reversed_edges)
    if "reimage" in actions and "cell" in data:
        changed = _reimage(data, fmt[1])
        if changed is not None:
            graph, controls["reimage"] = changed
            observe("reimage", graph)
    if rotate:
        controls["poses"] = [eye.tolist(), rotation.tolist()]
    if "translation" in actions:
        controls["translation"] = shift.tolist()
    # Reuse both observed identities. Repeating a forward later could
    # miss a transient discrepancy in a target or kernel comparison.
    return controls, base, repeat
