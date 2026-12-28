"""Specialize xPaiNN's full-edge program and borrow its message and update weights."""

from copy import deepcopy

import torch
from torch import nn

from .bind import _fn, _instrumented, _radial_cache, _template, bind_interactions
from .lower import lower


_ACTIVATIONS = {
    nn.SiLU: "silu",
    nn.ReLU: "relu",
    nn.LeakyReLU: "leaky_relu",
    nn.Softplus: "softplus",
    nn.Sigmoid: "sigmoid",
    nn.Tanh: "tanh",
}


def _shift(invariant):
    from ..equivariant.e3nn.moments import SmoothLength

    if type(invariant) is SmoothLength:
        return dict(smoothing=invariant.smoothing, offset=invariant.offset)
    return dict(component_shift=invariant.eps**2, offset=-invariant.eps)


def _normalize(ops, paths, layer, name, scalar, moments):
    if isinstance(layer.norm, nn.Identity):
        return scalar, moments
    x, m = f"{name}_scalar", f"{name}_moments"
    paths[x], paths[m] = f"{name}.norm", f"{name}.o3norm"
    if isinstance(layer.norm, nn.LayerNorm):
        ops.append([x, "feature_norm", scalar, "layer"])
        ops.append([m, "irreps_shifted_layer_norm", moments, _shift(layer.o3norm.invariant)])
    elif isinstance(layer.norm, nn.BatchNorm1d):
        ops.append([x, "feature_norm", scalar, "batch"])
        ops.append([m, "irreps_batch_norm", moments])
    else:
        raise ValueError("unsupported xPaiNN normalization")
    return x, m


def _specialize(prototype, block):
    message = block.message
    tower = str(message.edge_irreps)
    count = message.edge_num_irreps
    paths = dict(
        project="message.scalar_mlp.0",
        filters="message.scalar_mlp.2",
        distance="message.rbf_lin",
        u="update.update_U",
        v_map="update.update_V",
        length="update.invariant.invariant",
        update="update.update_mlp.0",
        values="update.update_mlp.2",
        correlation="update.equidot.tp",
        dot_lin="update.dot_lin",
    )
    # A single gate broadcasts directly. Wider layouts scale each copy
    # of an irrep using the corresponding native tensor product.
    if count > 1:
        paths.update(carried="message.rsh_conv", created="message.rsh_conv", delta="update.rsh_conv")

    # Normalize only the inputs to each transformation. The two residual
    # paths still use the unnormalized state.
    ops, aliases = [], {}
    x, m = _normalize(ops, paths, message, "message", "x", "moments")
    body = deepcopy(prototype)
    for op in body["ops"]:
        label, kind = op[:2]
        if label == "project":
            op[2] = x
        elif label == "source":
            op[2] = m
        elif kind == "irreps_linear":
            if label == "u":
                x, m = _normalize(ops, paths, block.update, "update", "atoms", "aggregate")
            op[2], op[-1] = m, dict(out=tower, bias=True)
        elif label == "joint":
            op[2] = x
        elif kind == "split_widths":
            op[-1] = [count, count, "C"] if label[0] == "history" else [count, "C", "C"]
        elif label in ("filters", "distance", "values"):
            op[2] = aliases.get(op[2], op[2])
            op[-1] = dict(op[-1], width=block.get_submodule(paths[label]).out_features)
        elif kind == "irreps_norm":
            op[-1] = _shift(block.update.invariant)
        elif kind == "silu":
            path = "message.scalar_mlp.1" if label == "hidden" else "update.update_mlp.1"
            activation = block.get_submodule(path)
            if isinstance(activation, nn.Identity):
                aliases[label] = op[2]
                continue
            op[1] = _ACTIVATIONS[type(activation)]
            if not isinstance(activation, nn.Tanh):  # tanh is a functional primitive.
                paths[label] = path
        ops.append(op)
    body["ops"] = ops
    return body, paths


def lower_block(program, inputs, paths):
    return lower(program, inputs, True, bindings=paths)


def execute(block, state, ctx):
    rbf, window, harmonics, indices = state.edge
    if torch.is_autocast_enabled(rbf.device.type) or _instrumented(*block.message.modules(), *block.update.modules()):
        return None
    # A hook may replace the block's edges independently of ctx.sender.
    # Reuse the conversion from Python indexing only for the same edge list.
    cached = ctx.cache.get("_xpainn_sender")
    if cached is None or cached[0] is not indices:
        j = indices[1]
        cached = (indices, torch.where(j < 0, j + ctx.num_nodes, j))
        ctx.cache["_xpainn_sender"] = cached
    scalar, equi = _fn(block, ctx)(
        block,
        rbf=rbf,
        window=window,
        x=state.scalar,
        extra=(state.equi, harmonics),
        i=indices[0],
        j=cached[1],
        radial_cache=_radial_cache(ctx) if rbf is ctx.rbf else None,
    )
    return state.with_updates(scalar=scalar, equi=equi)


def bind(core, cutoff, name):
    spec = _template(name)
    embedding = core.embed.embedding
    spec.update(channels=embedding.node_dim, num_rbf=core.num_rbf, cutoff=core.cutoff_sr)
    tower = str(embedding.edge_irreps)
    spec["embedding_inputs"]["edge_harmonics"]["irreps"] = tower
    spec["state"]["moments"]["irreps"] = tower
    prototype = spec["blocks"][spec["schedule"][0]]
    blocks, bindings, ports = {}, {}, {}
    for index, block in enumerate(core.blocks):
        key = f"step{index + 1}"
        blocks[key], bindings[key] = _specialize(prototype, block)
        ports[key] = (["moments", "edge_harmonics"], ["updated", "angular_out"])
    spec.update(blocks=blocks, schedule=list(blocks))
    bind_interactions(core, name, spec, ports, bindings, seed={})
    core._joint_cpu_force_inference = True
    core._joint_cuda_force_inference = True
