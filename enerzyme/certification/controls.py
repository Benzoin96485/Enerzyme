"""Fixed-pose diagnostics outside the random rotation confidence statement."""

import math


def _reindex(data, order):
    """Reindex atom attributes and edge endpoints, leaving edge rows in place."""
    inverse = order.argsort()
    moved = dict(data)
    for key in ("Ra", "Za", "batch_seg", "hoh_o_mask", "cluster_ids", "Q_init_a", "S_init_a"):
        if key in data:
            moved[key] = data[key][order]
    for key in ("idx_i", "idx_j"):
        moved[key] = inverse[data[key]]
    return moved, inverse


def fixed_controls(model, data, actions, *, seed, fields, autocast_dtype):
    from ..models.mp.recipe.precision_report import _fixed_execution, _format

    with _fixed_execution(_format(model), models=(model,)):
        return _probe(model, data, actions, seed=seed, fields=fields, autocast_dtype=autocast_dtype)[0]


def _pose(model, args, q, autocast_dtype=None, *, require_double=False):
    """Align observations for a molecule or a single right-deformed cell."""
    import torch

    from ..models.mp.recipe.precision_report import _aligned, _evaluate

    if "cell" not in args:
        return _evaluate(model, args, q, autocast_dtype, require_double=require_double)
    from ..models.mp.stress import energy_forces_stress

    out = energy_forces_stress(model, args)
    e, f = _aligned(out, args["Ra"].shape, q, require_double=require_double)
    stress = out["stress"].detach().cpu().double()
    if not torch.isfinite(stress).all():
        raise ValueError("Nonfinite periodic stress.")
    return e, f, q @ stress @ q.T


def _gaps(base, other):
    from ..models.mp.recipe.precision_report import _distance
    from ._dyadic import distance_upper

    errors = _distance(*base[:2], *other[:2])
    if len(base) == 3:
        errors += (distance_upper(base[2].flatten(), other[2].flatten()),)
    return errors


def _probe(model, data, actions, *, seed, fields=("E", "Fa"), autocast_dtype=None, rotate=False,
           monitor=None, witness=None):
    """Evaluate one graph inside the caller's fixed execution context."""
    import torch

    from ..models.mp.recipe.precision_report import _format, _prepare

    eye = torch.eye(3, dtype=torch.double)
    fmt = _format(model)
    results = {}

    def evaluate(label, graph, q):
        args = _prepare(graph, *fmt, q)
        if monitor is not None:
            monitor(label, args)
        return _pose(model, args, q, autocast_dtype)

    def observe(label, graph, q=eye, inverse=None):
        e, f, *extra = evaluate(label, graph, q)
        if inverse is not None:
            f = f[:, inverse]
        delta = _gaps(base, (e, f, *extra))
        if not all(map(math.isfinite, delta)):
            raise ValueError(f"Non-finite difference in {label} control.")
        if witness is not None and label != "repeat":
            # Match the report's ties in action order, then frame order.
            # Save just this pair and its *observed* residual, including
            # any device noise. Never rerun the candidate to explain it.
            rank = (delta[1], -len(results))
            if not witness or rank > witness["rank"]:
                witness.update(rank=rank, base=data, transformed=graph, q=q,
                               inverse=inverse, residual=f - base[1], action=label)
        results[label] = {k: v for k, v in zip(("E", "Fa", "stress"), delta) if k in fields}

    base = evaluate("identity", data, eye)
    observe("repeat", data)
    if rotate:
        from ..models.mp.recipe.precision_report import _haar

        rotation = _haar(torch.Generator().manual_seed(seed))
        observe("rotation", data, rotation)
    if "inversion" in actions:
        observe("inversion", data, -eye)
    if "translation" in actions:
        shift = data["Ra"].new_tensor([.25, -.5, .75])
        observe("translation", dict(data, Ra=data["Ra"] + shift))
    if "permutation" in actions:
        n = len(data["Ra"])
        for name, order in (("reverse_atoms", torch.arange(n-1, -1, -1)),
                            ("shuffle_atoms", torch.randperm(n, generator=torch.Generator().manual_seed(seed)))):
            graph, inverse = _reindex(data, order)
            observe(name, graph, inverse=inverse)
        edges = {k: data[k].flip(0) for k in ("idx_i", "idx_j", "offsets")}
        observe("reverse_edges", dict(data, **edges))
    controls = dict(errors=results, reference="identity_pose", scope="fixed_controls_without_probability_limits")
    if rotate:
        controls["poses"] = [eye.tolist(), rotation.tolist()]
    if "translation" in actions:
        controls["translation"] = shift.tolist()
    if "permutation" in actions:
        controls["shuffle_seed"] = seed
    return controls, base
