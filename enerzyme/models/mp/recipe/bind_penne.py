"""Virtual sites with live nuclear filters, moving-site modes and receiver-routed experts."""

import torch

from ..basis.envelope import windowed_sine
from ..block import BlockState
from .bind import _fn, _instrumented, _template, bind_interactions, bind_training_backends
from .ir import _instructions
from .lower import lower


def _select(layer, features, routes, index):
    return layer(features.index_select(0, routes[index]) if isinstance(routes, tuple) else features)


def _combine(routes, hydrogen, heavy):
    if not isinstance(routes, tuple):
        return torch.where(routes[:, None], hydrogen, heavy)
    result = hydrogen.new_empty((hydrogen.shape[0] + heavy.shape[0], hydrogen.shape[1]))
    result.index_copy_(0, routes[0], hydrogen)
    result.index_copy_(0, routes[1], heavy)
    return result


def _modes(distance, cutoff, modes):
    return windowed_sine(distance, cutoff, modes).flatten(1)


def lower_block(program, inputs, paths):
    # Both exported experts are pointwise, with a private path from context
    # to the species selection. Restrict each to its receiver rows up front.
    def emit(graph, op, nodes, values, native, owner):
        if op.kind == "linear" and op.inputs == ("context",):
            side = int(paths[op.name].split(".")[1])
            return graph.call_function(_select, (native(op.name), *nodes, values["_routes"], side))
        if op.kind == "species_select":
            return graph.call_function(_combine, (values["_routes"], *nodes))
        if op.kind == "windowed_sine":
            return graph.call_function(_modes, (*nodes, op.literal["cutoff"], native(op.name)))
        return None

    return lower(program, (*inputs, "_routes"), True, bindings=paths, emit_bound_op=emit)


def execute(block, state, ctx, graph, q, core, routes):
    if torch.is_autocast_enabled(ctx.rbf.device.type) or _instrumented(block, block.nodes, block.geometry, *block.experts.modules()):
        return None
    if routes is None:
        routes = block.routes(ctx, graph, graph.receiver)
    extra = (q[:, None], core[:, None], graph.vec.unsqueeze(-1), graph.dist[:, None], routes)
    h, v, charge = _fn(block, ctx)(block, x=state.scalar, v=state.equi, extra=extra, rbf=graph.rbf,
                                  i=graph.receiver, j=graph.sender, n=ctx.num_nodes)
    return BlockState(h, v, aux={"charge": charge.squeeze(-1)})


def _experts(block, ops, paths):
    for side, expert in enumerate(block.experts):
        prefix, output = (("h", "hydrogen"), ("z", "heavy"))[side]
        source = "context"
        for index, layer in enumerate(expert):
            label = output if index == len(expert) - 1 else f"{prefix}{1 + index // 2}"
            if isinstance(layer, torch.nn.GELU):
                label += "_gelu"
                ops.append([label, "gelu", source])
            else:
                ops.append([label, "linear", source, dict(width=layer.out_features, init="torch")])
            paths[label] = f"experts.{side}.{index}"
            source = label


def _layer(block, template):
    paths = dict(nodes="nodes", geometry="geometry")
    ops = []
    modes = block.modes.numel()
    count = block.radial_width // modes
    nuclear = "rbf" if count == 1 else "nuclear"
    for _, line in _instructions(template["ops"], 2):
        label, kind, *args = line
        if kind == "split" and args[0] == "rbf":
            if count > 1:
                labels = [f"nuclear{k}" for k in range(count)]
                labels[block.radial_offset // modes] = nuclear
                ops.append([labels, "split", "rbf"])
            continue
        if label == "h1":
            _experts(block, ops, paths)
        if kind in ("linear", "gelu"):
            continue
        if label in ("per_site", "virtual"):
            args[-1] = block.channels
        elif label == "nodes":
            args[-1] = dict(width=block.nodes.out_features, init="torch")
        elif label == "geometry":
            args[-1] = dict(width=block.geometry.out_features, init="torch")
        elif kind == "windowed_sine":
            args[-1] = dict(cutoff=block.cutoff, modes=modes)
            paths[label] = "modes"
        elif kind == "power_window":
            args[-1] = dict(cutoff=block.cutoff, power=2)
        elif kind == "split_widths":
            args[-1] = ["C", 1, block.channels]
        ops.append([label, kind, *(nuclear if a == "nuclear" else a for a in args)])
    body = dict(ops=ops, returns=template["returns"])
    if block.prune:
        body["cutoff"] = block.cutoff
    return body, paths


def bind(core, cutoff, name):
    spec = _template(name)
    spec.update(channels=core.dim_embedding, num_rbf=core.num_rbf, cutoff=core.cutoff_sr,
                vector_channels=core.vector_channels)
    bodies = {"init": spec["blocks"]["init"]}
    paths, ports = {}, {}
    for index, block in enumerate(core.blocks):
        key = f"layer{index}"
        bodies[key], paths[key] = _layer(block, spec["blocks"]["seed" if block.first else "move"])
        ports[key] = (("q", "core", "bond_vector", "bond_length"), ("next_x", "next_v", "next_q"))
    spec.update(blocks=bodies, schedule=list(bodies))
    bind_interactions(core, name, spec, ports, paths, seed={})
    core._joint_cpu_force_inference = True
    core._joint_cuda_force_inference = True
    # Small CUDA FP32 charge differences amplify in the readout's force
    # gradient. Keep AOT differentiation without reordering the reductions.
    bind_training_backends(core, {("cuda", torch.float32): "aot_eager"})
