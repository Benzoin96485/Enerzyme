"""Proof rules for complete typed spherical sample / pointwise map / projection paths.

The ideal quadrature has a degree of exactness. A pointwise operation has
an angular bandwidth, independent of its degree in the learned features.
All coefficient inputs and angularly constant gates remain proof premises.
"""

GRIDS = {"s2_grid", "s2_project", "s2_swiglu"}
TABLE_OPS = GRIDS | {"lebedev_product"}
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
    if op.kind not in ("s2_project", "s2_swiglu", "lebedev_product"):
        return None
    local = output.irrep == "local"
    degree = sphere.mmax if local else sphere.lmax
    if op.kind in ("s2_swiglu", "lebedev_product"):
        # Gates and additive shifts are angularly constant. Only the
        # product of the two sampled halves contributes to the angular band.
        boundary, bands, nonlinear = inputs, {}, True
        band = 2 * degree
    else:
        path = _grid_path(values, inputs[0], output, degree)
        if path is None:
            return None
        boundary, bands, nonlinear = path
        band = bands[inputs[0]]

    if op.kind == "lebedev_product" or op.literal.get("quadrature") == "lebedev":
        from ..equivariant.s2.lebedev import LEBEDEV_PRECISION_TO_NPOINTS, resolve_lebedev_precision

        product = op.kind == "lebedev_product"
        limit = resolve_lebedev_precision(sphere.lmax)
        if not product:
            limit = op.literal.get("precision", limit)
        grid = dict(family="lebedev", points=LEBEDEV_PRECISION_TO_NPOINTS[limit],
                    table_dtype="float64" if product else op.literal.get("table_dtype", "float32"))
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


def checked_tables(program, fn, *, paths=None, weights=None, antipodal=None):
    """Check the live lowered bindings, including fused sample-after-concat ownership.

    Return the stored tables for each complete projection. Never infer a
    quadrature rule merely from the dimensions of a user-supplied matrix.
    """
    import torch

    from ..equivariant.s2.activation_v3 import (
        SeparableGateS2Activation_SwiGLU_Merge,
        SeparableGateS2Activation_SwiGLU_Merge_MemoryEfficient,
        SwiGLU,
    )
    from ..equivariant.s2.grid import SO3Grid
    from ..equivariant.s2.lebedev import S2LebedevProjector
    from ..nn.activation import ShiftedSoftplus
    from .lower_v2 import _ScalarDivisor
    from .spherical import _GridMap

    pointwise = dict(linear=torch.nn.Linear, linear_no_bias=torch.nn.Linear, silu=torch.nn.SiLU,
                     sigmoid=torch.nn.Sigmoid, gelu=torch.nn.GELU, shifted_softplus=ShiftedSoftplus)

    def resolve(name):
        if paths is None:
            return getattr(fn, "op_" + name.lstrip("_"), None)
        path = paths.get(name)
        if isinstance(path, str):
            try:
                return fn.get_submodule(path)
            except AttributeError:
                pass
        return None

    def check(matrix, expected, precise=None):
        if (not isinstance(matrix, torch.Tensor) or not matrix.is_floating_point()
                or matrix.requires_grad or matrix.device.type == "meta"
                or not torch.isfinite(expected.to(dtype=matrix.dtype)).all()
                or not (torch.equal(matrix.detach().cpu(), expected.to(dtype=matrix.dtype))
                        or (precise is not None
                            and torch.equal(matrix.detach().cpu(), precise().to(dtype=matrix.dtype))))):
            raise ValueError(f"Noncanonical spherical table at {key}.")

    sphere = program.sphere
    samples, pairs = {}, {}
    for op in program.ops:
        if op.kind == "lebedev_product":
            from .polar import _LebedevProduct

            key = op.name
            # A checked polar embedding shares one set of antipodal
            # tables across its interactions. Inline blocks own theirs.
            layer = antipodal if antipodal is not None else resolve(key)
            if antipodal is None and type(layer) is not _LebedevProduct:
                raise ValueError(f"Unverified antipodal product at {key}.")
            expected = _LebedevProduct(sphere.lmax)
            for name in ("even", "odd", "weights"):
                check(getattr(layer, name), getattr(expected, name))
            for name in ("order", "restore"):
                index = getattr(layer, name)
                if (index.dtype != torch.long or index.device.type == "meta"
                        or not torch.equal(index.cpu(), getattr(expected, name))):
                    raise ValueError(f"Noncanonical antipodal indices at {key}.")
            # Expand the compressed pairs only for certification. Use the
            # same weighted transpose as grid_product before halving each
            # pair weight in double precision. Bound the bilinear part.
            even, odd, mass = (t.detach().cpu() for t in (layer.even, layer.odd, layer.weights))
            restore = layer.restore.cpu()
            sample = torch.cat((torch.cat((even, odd), 1), torch.cat((even, -odd), 1)), 0)[:, restore]
            project = (sample.T * mass.repeat(2)).double() * 0.5
            pairs[key] = sample, project
            continue
        if op.kind not in GRIDS:
            if op.kind in GRID_MAPS and program.ports[op.name].irrep.startswith("grid:"):
                kind = pointwise.get(op.kind)
                if op.kind == "divide" and isinstance(op.literal, dict):
                    kind = _ScalarDivisor
                # Bound programs can implement scalar activations as functions.
                if paths is not None and op.name not in paths and op.kind in _NONLINEAR | {"divide"}:
                    continue
                if kind and type(resolve(op.name)) is not kind:
                    raise ValueError(f"Unverified spherical pointwise map at {op.name}.")
                if weights is not None and op.kind == "linear_no_bias":
                    layer = resolve(op.name)
                    expected = (program.ports[op.name].width, program.ports[op.inputs[0]].width)
                    if (layer.bias is None and layer.weight.shape == expected and layer.weight.is_floating_point()
                            and layer.weight.device.type != "meta" and torch.isfinite(layer.weight).all()):
                        weights[op.name] = layer.weight
            continue
        opt = dict(op.literal)
        name = opt.pop("projector", op.name)
        key = "op_" + name.lstrip("_") if paths is None else paths.get(name, name)
        layer = resolve(name)
        if op.kind == "s2_swiglu":
            if (type(layer) not in (SeparableGateS2Activation_SwiGLU_Merge,
                                    SeparableGateS2Activation_SwiGLU_Merge_MemoryEfficient)
                    or type(layer.grid_drop) is not torch.nn.Identity or type(layer.so3_grid) is not SO3Grid
                    or type(layer.gate_act) is not torch.nn.Sigmoid or type(layer.scalar_act) is not SwiGLU):
                raise ValueError(f"Unverified spherical gate or grid dropout at {key}.")
            grid = layer.so3_grid
            expected = SO3Grid(sphere.lmax, sphere.mmax, resolution_list=opt["grid"], use_m_primary=True)
            def precise_gate(resolution=opt["grid"]):
                return SO3Grid(sphere.lmax, sphere.mmax, resolution_list=resolution,
                               use_m_primary=True, table_dtype=torch.float64)

            check(grid.to_grid_mat, expected.to_grid_mat, lambda: precise_gate().to_grid_mat)
            check(grid.from_grid_mat, expected.from_grid_mat, lambda: precise_gate().from_grid_mat)
            pairs[op.name] = (grid.to_grid_mat, grid.from_grid_mat)
        else:
            forward = op.kind == "s2_grid"
            if paths is not None and type(layer) is SO3Grid and opt.get("quadrature") != "lebedev":
                matrix = layer.to_grid_mat if forward else layer.from_grid_mat
                if opt["local"]:
                    # bind_so2._grid changes degree-major native columns to
                    # the order-major representation used in the typed IR.
                    from ..equivariant.so2.program import OrderLayout

                    order = OrderLayout(sphere.lmax, sphere.mmax).order_index
                    layout = getattr(fn, "layout", None)
                    if not isinstance(matrix, torch.Tensor) or matrix.ndim != 2 or (
                            matrix.shape[int(forward)] != order.numel()):
                        raise ValueError(f"Noncanonical spherical table at {key}.")
                    if layout is not None and (type(layout) is not OrderLayout
                                               or not torch.equal(order, layout.order_index.cpu())):
                        raise ValueError(f"Noncanonical order mapping at {key}.")
                    matrix = matrix.index_select(int(forward), order.to(matrix.device))
            elif paths is not None and type(layer) is S2LebedevProjector and opt.get("quadrature") == "lebedev":
                matrix = layer.to_grid_mat if forward else layer.from_grid_mat
            elif type(layer) is _GridMap and layer.lebedev == (opt.get("quadrature") == "lebedev"):
                matrix = layer.matrix
            else:
                raise ValueError(f"Unverified spherical projector at {key}.")
            # A precision pass may regenerate the same quadrature with
            # FP64 coefficients. Require an exact canonical match, including
            # layout, normalization and sample count. An explicitly precise
            # source must never accept a legacy widened FP32 table.
            precise = None
            if "table_dtype" not in opt:
                def precise(direction=forward, options=opt):
                    return _GridMap(sphere, direction, **options, table_dtype="float64").matrix

            check(matrix, _GridMap(sphere, forward, **opt).matrix, precise)
            if forward:
                layout = program.ports[op.name].irrep
                if layout in samples and samples[layout].dtype != matrix.dtype:
                    raise ValueError(f"Mixed sampling table precisions for {layout}.")
                samples[layout] = matrix
            else:
                layout = program.ports[op.inputs[0]].irrep
                if layout in samples:
                    pairs[op.name] = (samples[layout], matrix)
    return pairs
