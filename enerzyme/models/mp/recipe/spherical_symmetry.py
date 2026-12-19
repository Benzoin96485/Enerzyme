"""Proof rules for complete typed spherical sample / pointwise map / projection paths.

The ideal quadrature has a degree of exactness. A pointwise operation has
an angular bandwidth, independent of its degree in the learned features.
All coefficient inputs and angularly constant gates remain proof premises.
"""

GRIDS = {"s2_grid", "s2_project", "s2_swiglu"}
_NONLINEAR = {"silu", "shifted_softplus", "sigmoid", "gelu"}
GRID_MAPS = _NONLINEAR | {
    "linear", "linear_no_bias", "mul", "add", "sub", "split", "split_widths", "concat", "scale", "divide",
}
RULES = {
    "spherical_quadrature": "The ideal quadrature integrates the band-limited product with each output basis "
                            "function exactly. The resulting projection intertwines the indicated action.",
    "spherical_antipodes": "On a world grid, inversion permutes equal-weight antipodes. Shared pointwise "
                           "operations commute with this permutation and projection recovers natural parity.",
}
ASSUMPTION = (
    "Spherical quadrature uses ideal harmonics, directions and weights of the specified rule in real arithmetic. "
    "The check excludes rounded tables, floating-point execution and errors at frame switches."
)


def _grid_path(values, root, output, degree):
    """Visit a shared grid DAG in postorder. Stop at coefficients and invariant gates."""
    layout = values[root]["port"]["irrep"]
    if not layout.startswith(f"grid:{output.irrep}:"):
        return None
    pending, boundary, bands = [root], {}, {}
    nonlinear = False
    while pending:
        key = pending[-1]
        if key in bands:
            pending.pop()
            continue
        node = values[key]
        port, kind, args = node["port"], node["operation"], node["inputs"]
        if port["domain"] != output.domain:
            return None
        if port["irrep"] == "0e":
            boundary[key] = None
            bands[key] = 0
        elif port["irrep"] != layout:
            return None
        elif kind == "s2_grid":
            source, = args
            if values[source]["port"]["irrep"] != output.irrep:
                return None
            boundary[source] = None
            bands[key] = degree
        elif kind in GRID_MAPS:
            if any(k not in bands for k in args):
                pending.extend(k for k in args if k not in bands)
                continue
            terms = [bands[k] for k in args]
            if kind in _NONLINEAR:
                nonlinear = True
                bands[key] = 0 if terms == [0] else None
            elif kind == "mul":
                nonlinear |= all(values[k]["port"]["irrep"] == layout for k in args)
                bands[key] = None if None in terms else sum(terms)
            else:
                bands[key] = None if None in terms else max(terms)
        else:
            return None
        pending.pop()
    return list(boundary), {k: v for k, v in bands.items() if k not in boundary}, nonlinear


def quadrature(values, op, inputs, output, sphere):
    """Return the local proof, including failed sufficient conditions, for a complete projection."""
    if op.kind not in ("s2_project", "s2_swiglu"):
        return None
    local = output.irrep == "local"
    degree = sphere.mmax if local else sphere.lmax
    if op.kind == "s2_swiglu":
        # The SiLU and sigmoid consume angularly constant channels. Only the
        # product of the two sampled halves contributes to the angular band.
        boundary, bands, nonlinear = inputs, {}, True
        band = 2 * degree
    else:
        path = _grid_path(values, inputs[0], output, degree)
        if path is None:
            return None
        boundary, bands, nonlinear = path
        band = bands[inputs[0]]

    if op.literal.get("quadrature") == "lebedev":
        from ..equivariant.s2.lebedev import resolve_lebedev_precision

        limit = resolve_lebedev_precision(sphere.lmax)
        grid = dict(family="lebedev", points=values[inputs[0]]["port"]["coefficients"], table_dtype="float32")
        antipodes = True
    else:
        n, m = op.literal["grid" if op.kind == "s2_swiglu" else "resolution"]
        # The type checker already ensures even latitudes and matching layouts.
        # Local SO(2) requires only exact Fourier sums on each latitude.
        limit = (m if local else min(n, m)) - 1
        grid = dict(family="equiangular", resolution=[n, m], table_dtype=op.literal.get("table_dtype", "default"))
        antipodes = not local and m % 2 == 0
    total = None if band is None else band + degree
    if total is not None and total <= limit:
        actions = ["rotation", "inversion"]
    elif antipodes:
        actions = ["inversion"]
    else:
        actions = []
    return dict(operation=op.kind, frame=output.irrep, inputs=boundary, grid_values=list(bands), bands=bands,
                nonlinear=nonlinear, grid=grid, group="SO(2)" if local else "SO(3)", grid_band=band,
                projection_band=degree, integrand_band=total, exact_through=limit, exact_actions=actions)


def decision(site, assume):
    """Discharge only the actions proved by the rule. Preserve the other obligations."""
    missing = tuple(a for a in ("rotation", "inversion") if a not in site["exact_actions"])
    if not missing:
        return "spherical_quadrature", None
    if assume and site["nonlinear"]:
        return "spherical_activation", ("assumed", missing,
                                        "Assume the remaining actions of this spherical activation.")
    rule = "spherical_antipodes" if site["exact_actions"] else None
    band, limit = site["integrand_band"], site["exact_through"]
    reason = ("no finite angular bandwidth was established for the pointwise nonlinearity."
              if band is None else f"integrand band {band} exceeds the guaranteed order {limit}.")
    return rule, ("unknown", missing, "Finite spherical sampling via s2_grid and projection: " + reason)


def checked_tables(program, fn):
    """Check the live lowered bindings, including fused sample-after-concat ownership.

    Return the stored tables for each complete projection. Never infer a
    quadrature rule merely from the dimensions of a user-supplied matrix.
    """
    import torch

    from ..equivariant.s2.activation_v3 import SeparableGateS2Activation_SwiGLU_Merge, SwiGLU
    from ..equivariant.s2.grid import SO3Grid
    from ..nn.activation import ShiftedSoftplus
    from .lower_v2 import _ScalarDivisor
    from .spherical import _GridMap

    pointwise = dict(linear=torch.nn.Linear, linear_no_bias=torch.nn.Linear, silu=torch.nn.SiLU,
                     sigmoid=torch.nn.Sigmoid, gelu=torch.nn.GELU, shifted_softplus=ShiftedSoftplus)

    def check(matrix, expected):
        if (not isinstance(matrix, torch.Tensor) or not matrix.is_floating_point()
                or matrix.requires_grad or matrix.device.type == "meta"
                or not torch.isfinite(expected.to(dtype=matrix.dtype)).all()
                or not torch.equal(matrix.detach().cpu(), expected.to(dtype=matrix.dtype))):
            raise ValueError(f"Noncanonical spherical table at {key}.")

    sphere = program.sphere
    samples, pairs = {}, {}
    for op in program.ops:
        if op.kind not in GRIDS:
            if op.kind in GRID_MAPS and program.ports[op.name].irrep.startswith("grid:"):
                kind = pointwise.get(op.kind)
                if op.kind == "divide" and isinstance(op.literal, dict):
                    kind = _ScalarDivisor
                if kind and type(getattr(fn, "op_" + op.name.lstrip("_"), None)) is not kind:
                    raise ValueError(f"Unverified spherical pointwise map at {op.name}.")
            continue
        opt = dict(op.literal)
        key = "op_" + opt.pop("projector", op.name).lstrip("_")
        layer = getattr(fn, key, None)
        if op.kind == "s2_swiglu":
            if (type(layer) is not SeparableGateS2Activation_SwiGLU_Merge
                    or type(layer.grid_drop) is not torch.nn.Identity or type(layer.so3_grid) is not SO3Grid
                    or type(layer.gate_act) is not torch.nn.Sigmoid or type(layer.scalar_act) is not SwiGLU):
                raise ValueError(f"Unverified spherical gate or grid dropout at {key}.")
            grid = layer.so3_grid
            expected = SO3Grid(sphere.lmax, sphere.mmax, resolution_list=opt["grid"], use_m_primary=True)
            check(grid.to_grid_mat, expected.to_grid_mat)
            check(grid.from_grid_mat, expected.from_grid_mat)
            pairs[op.name] = (grid.to_grid_mat, grid.from_grid_mat)
        else:
            forward = op.kind == "s2_grid"
            if type(layer) is not _GridMap or layer.lebedev != (opt.get("quadrature") == "lebedev"):
                raise ValueError(f"Unverified spherical projector at {key}.")
            check(layer.matrix, _GridMap(sphere, forward, **opt).matrix)
            if forward:
                layout = program.ports[op.name].irrep
                if layout in samples and samples[layout].dtype != layer.matrix.dtype:
                    raise ValueError(f"Mixed sampling table precisions for {layout}.")
                samples[layout] = layer.matrix
            else:
                layout = program.ports[op.inputs[0]].irrep
                if layout in samples:
                    pairs[op.name] = (samples[layout], layer.matrix)
    return pairs
