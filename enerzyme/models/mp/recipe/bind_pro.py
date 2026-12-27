"""Lower a HyFF Pro layer to independent radial, signed-order and quadrature operations."""

import operator

import torch

from ..equivariant.sph.polar import grid_product
from .bind import _fn, _instrumented, _sender_indices, bind_interactions
from .lower import lower


def _layer(block, depth, mmax):
    n, e = block.lmax + 1, block.e
    ops, paths = [], {}

    def op(label, kind, *args, path=None):
        ops.append([label, kind, *args])
        if path is not None:
            paths[label] = path
        return label

    def linear(name, value, path=None):
        path = path or name
        layer = block.get_submodule(path)
        kind = "linear_no_bias" if layer.bias is None else "linear"
        return op(name, kind, value, dict(width=layer.out_features, init="torch"), path=path)

    def project(name, value, scale=1.0):
        layer = getattr(block, name)
        opts = dict(width=layer.weight.shape[-1], scale=scale)
        if layer.eps is not None:
            opts.update(eps=layer.eps)
        return op(name, "degree_projection", value, opts, path=name)

    def endpoints(name, value):
        left, right = op([name + "_left", name + "_right"], "split", value)
        return op(name + "_src", "sender", left), op(name + "_dst", "receiver", right)

    op("env", "switch_window", "bond_length", dict(cutoff=block.cutoff, width=1.0, order=3 if block.c3 else 2))
    op("count", "sum_receiver", "env")
    op("coord", "coordination", "count", block.typical)
    op("norm", "layer_norm", "x", path="norm")
    left, right = endpoints("radial", linear("condition", "norm"))
    base = op("base", "add", linear("rbf_hidden", "rbf", "rbf"), left)
    rad = op("pair", "add", base, right)
    for j in range(4):
        key, path = f"filter{j}", f"filter.{j}"
        rad = op(key, "silu", rad, path=path) if j % 2 == 0 else linear(key, rad, path)
    weights = block.filter[-1].out_features - e
    op(["receiver_weight", "order_weights"], "split_widths", rad, [e, weights])
    src = op("src", "sender", linear("sender", "norm"))
    dst = op("dst", "receiver", linear("receiver", "norm"))
    scalar = op("pair_scalar", "add", src, op("weighted_dst", "mul", dst, "receiver_weight"))

    if block.first:
        axial = op("axial_input", "mul", scalar, "order_weights")
    else:
        left, right = endpoints("harmonic", project("project", "s"))
        local = op("local", "rotate", op("both", "add", left, right))
        scalar = op("shifted", "add", op("local_scalar", "degree", local, 0), scalar)
        injected = op("injected", "replace_scalar", local, scalar)
        weighted = op("weighted", "so2_modulate", injected, "order_weights")
        axial, *transverse = op([f"order{m}" for m in range(mmax + 1)], "so2_split", weighted)

    axial = linear("axial", axial)
    if n > 1:
        head, tail = op(["head", "tail"], "split_widths", axial, [e, (n - 1) * e])
        axial = op("biased", "concat", op("bias", "channel_bias", head, path="bias"), tail)
    else:
        axial = op("bias", "channel_bias", axial, path="bias")
    scale = op("weight", "divide", "env", block.avg)
    if block.first:
        # Apply the common edge weight before padding so zonal_inverse can
        # rotate only the m=0 rows of the initial scalar transport.
        message = op("zonal", "zonal_seed", op("weighted_axis", "mul", scale, axial), e)
    else:
        streams = [linear(f"order_map{m}", v, f"transverse.{m - 1}.fc") for m, v in enumerate(transverse, 1)]
        result = op("merged", "so2_merge", axial, *streams)
        # One head shared by every channel permits the same fused weighted
        # inverse and receiver sum used by multi-head spherical attention.
        message = op("message", "head_mul", scale, result)
    op("total", "sum_receiver", op("global_message", "rotate_inv", message))

    # The degree-zero contraction is a scalar product with no magnetic axis.
    left, right = op(["u", "w"], "split", project("inv", "total"))
    features = op("features", "concat", "norm", op("l0", "degree", "total", 0))
    for j in range(n):
        a = op(f"u{j}", "degree", left, j)
        b = op(f"w{j}", "degree", right, j)
        dot = op(f"dot{j}", "dot" if j else "mul", a, b)
        features = op(f"invariants{j}", "concat", features, dot)
    conditioned = op("conditioned", "concat", op("environment", "concat", features, "coord"), "electronic_state")
    a, b = op(["gate", "value"], "split", linear("up", conditioned))
    update = linear("down", op("hidden", "mul", op("active", "silu", a), b))
    op(["delta", "gates"], "split_widths", update, [block.h, n * block.t])
    op("updated", "add", "x", "delta")
    gates = op("multiplier", "add", op("ones", "ones_like", "gates"), "gates")
    x = op("gated", "degree_gate", project("agg", "total", depth ** -0.5), gates, path="degree")
    if not block.first:
        x = op("residual", "add", x, "s")
    shift = linear("grid_scalar", op("post_norm", "layer_norm", "updated", dict(share="norm")))
    product = op("product", "lebedev_product", project("grid_in", x), shift)
    norm = op("squared", "dot", product, product)
    inverse = op("inverse", "rsqrt_offset", op("scaled", "divide", norm, 16), 1.0)
    field = op("field", "mul", inverse, product)
    equivariant = x
    if block.grid_out is not None:
        equivariant = op("next_s", "add", x, project("grid_out", field, 0.1))
    delta = linear("to_scalar", op("constant", "degree", field, 0))
    output = op("next_x", "add", "updated", delta)
    body = dict(ops=ops, returns=dict(x=output, s=equivariant))
    return body, paths


def bind(core, spec):
    blocks = core.blocks
    mmax = len(blocks[1].transverse)
    spec.pop("state")
    spec.update(
        sphere=dict(lmax=blocks[0].lmax, mmax=mmax, edge_sign=1),
        sphere_channels=blocks[0].t, sphere_backend="polar", embedding_inputs=dict(electronic_state=4),
    )
    ports, bindings = {}, {}
    for index, block in enumerate(blocks):
        key = f"layer{index}"
        body, paths = _layer(block, len(blocks), mmax)
        spec["blocks"][key] = body
        spec["schedule"].append(key)
        inputs = ["env", "coord", "electronic_state"]
        if not block.first:
            inputs.append("s")
        outputs = ["next_x"]
        if block.grid_out is not None:
            outputs.append("next_s")
        ports[key] = inputs, outputs
        bindings[key] = paths
    seed = {key: key for key in ("rows", "radial", "even", "odd", "weights", "order", "restore")}
    bind_interactions(core, "hyff", spec, ports, bindings, seed=seed)


def _gate(features, weights, index, channels):
    return features * weights.unflatten(-1, (-1, channels)).index_select(1, index)


def _emit(graph, op, inputs, values, native, owner):
    call = graph.call_function
    if op.kind == "lebedev_product":
        return call(grid_product, (*inputs, values["_tables"]))
    if op.kind == "so2_modulate":
        return call(_gate, (*inputs, values["_radial_rows"], op.literal))
    if op.kind == "channel_bias":
        return call(operator.add, (*inputs, native(op.name)))
    return None


def lower_block(program, inputs, paths):
    return lower(program, (*inputs, "_tables", "_radial_rows"), True, bindings=paths, emit_bound_op=_emit,
                 functional_activations=True)


def step(block, state, ctx, env, coord):
    if torch.is_autocast_enabled(state.scalar.device.type) or _instrumented(block.filter):
        return None
    if not block.first and _instrumented(*block.transverse):
        return None
    extra = (env[:, None], coord, ctx.inputs["electronic_state"])
    options = {}
    if not block.first:
        extra += (state.equi,)
        options["wigner"] = state.edge
    values = _fn(block, ctx)(
        block, x=state.scalar, extra=(*extra, state.aux["tables"], state.aux["radial"]),
        rbf=state.aux["rbf"], i=ctx.receiver, j=_sender_indices(ctx), n=ctx.num_nodes,
        inverse=state.edge.transpose(1, 2), **options,
    )
    return state.with_updates(scalar=values[0], equi=values[1] if len(values) == 2 else None)
