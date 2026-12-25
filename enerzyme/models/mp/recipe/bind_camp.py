"""Expose ordered CAMP paths and share common partial hyper-moment contractions."""

import torch

from ..block import BlockState
from .bind import _fn, _instrumented, bind_interactions, concat_ports
from .lower import lower
from .optimize import subprogram


def _mix_paths(layer, features):
    paths = features.unflatten(-1, layer.weight.shape).movedim((-2, -1), (0, 1))
    return layer(paths).movedim(0, -1)


def _emit(graph, op, layer, nodes, owner):
    if op.kind == "cartesian_path_mix":
        return graph.call_function(_mix_paths, (layer, *nodes))
    if op.kind == "linear_no_bias":
        # ChannelMix stores [out,in] weights but operates on the leading axis.
        return graph.call_function(torch.nn.functional.linear, (*nodes, graph.call_function(getattr, (layer, "weight"))))
    return None


def lower_block(program, inputs, paths):
    # Leave the dyad producers visible until the planner has proved the
    # factorization. Then substitute the cached powers from CAMPEmbed.
    powers = [key for key in program.ports if key.startswith("d") and key[1:].isdigit()]
    inputs = [*inputs, *powers]
    program = subprogram(program, program.returns, inputs=inputs)
    return lower(program, inputs, True, bindings=paths, emit_bound_module=_emit,
                 mapping_paths={path.rpartition(".")[0] for path in paths.values()})


def execute(block, state, ctx):
    if torch.is_autocast_enabled(ctx.rbf.device.type) or _instrumented(*(m for m in block.modules() if m is not block.fn)):
        return None
    # CAMPEmbed supplies these powers once per graph. Only the layouts differ.
    extra = tuple(state.equi[r].flatten(2).movedim(0, -1) for r in range(1, block.max_in_rank + 1))
    extra += tuple(state.edge[r].flatten(1).unsqueeze(-1) for r in range(1, block.atomic.max_v + 1))
    args = {"extra": extra} if extra else {}
    results = _fn(block, ctx)(block, x=state.scalar, rbf=ctx.rbf, i=ctx.receiver, j=ctx.sender, n=ctx.num_nodes, **args)
    masses = {0: results[0].transpose(0, 1)}
    for rank, value in enumerate(results[1:], 1):
        masses[rank] = value.movedim(-1, 0).unflatten(-1, (3,) * rank)
    return BlockState(scalar=results[0], equi=masses, edge=state.edge)


def _layer(block, num_rbf, state):
    ops, paths = [], {}

    def channel(label, path, rank, source):
        label = f"{label}{rank}"
        ops.append([label, "linear_no_bias", source, dict(width="C", init="torch")])
        paths[label] = f"{path}.{rank}"
        return label

    def mix(label, path, rank, pieces):
        if len(pieces) == 1:
            return pieces[0]
        label = f"{label}{rank}"
        packed = concat_ports(ops, label + "_paths", pieces)
        ops.append([label, "cartesian_path_mix", packed, len(pieces)])
        paths[label] = f"{path}.path_mix.{rank}"
        return label

    atomic = block.atomic
    gates = [f"w{a}{b}" for group in atomic.paths.values() for a, b in group]
    widths = [atomic.n_channels] * len(gates)
    if block.radial_offset:
        gates.insert(0, "earlier")
        widths.insert(0, block.radial_offset)
    tail = num_rbf - block.radial_offset - block.radial_width
    if tail:
        gates.append("later")
        widths.append(tail)
    if len(gates) > 1:
        ops.append([gates, "split_widths", "rbf", widths])
    dyads = [f"d{r}" for r in range(1, atomic.max_v + 1)]
    for rank, label in enumerate(dyads, 1):
        ops.append([label, "cartesian_dyad", "bond_vector", rank])
    inputs = [f"rank{r}" for r in range(1, block.max_in_rank + 1)]
    for rank, source in enumerate(["x", *inputs]):
        pre = channel("pre", "pre_mix", rank, source)
        ops.append([f"s{rank}", "sender", pre])

    for rank, group in atomic.paths.items():
        pieces = []
        for a, b in group:
            suffix = f"{a}{b}"
            term = f"s{a}"
            if b:
                ops.append(["c" + suffix, "cartesian_contract", term, f"d{b}"])
                term = "c" + suffix
            gate = "w" + suffix if len(gates) > 1 else "rbf"
            ops.append(["e" + suffix, "mul", gate, term])
            ops.append(["a" + suffix, "sum_receiver", "e" + suffix])
            pieces.append("a" + suffix)
        value = mix("mix", "atomic", rank, pieces)
        if atomic.norm != 1.0:
            ops.append([f"scaled{rank}", "divide", value, atomic.norm])
            value = f"scaled{rank}"
        channel("m", "atomic.channel_mix", rank, value)

    # Rules are sorted, with the highest rank as sink. Identical contraction
    # prefixes across outputs share both the forward value and its adjoint.
    products = {}
    outputs = []
    for rank, rules in block.hyper.rules.items():
        pieces = []
        for rule in rules:
            term = f"m{rule[-1]}"
            for left in rule[:-1]:
                key = (left, term)
                if key not in products:
                    products[key] = f"q{len(products)}"
                    ops.append([products[key], "cartesian_contract", f"m{left}", term])
                term = products[key]
            pieces.append(term)
        value = mix("hyper", "hyper", rank, pieces)
        out = channel("post", "post_mix", rank, value)
        if block.residual and rank <= block.max_in_rank:
            skip = channel("skip", "residual_mix", rank, f"pre{rank}")
            ops.append([f"out{rank}", "add", out, skip])
            out = f"out{rank}"
        outputs.append(out)
    returns = {key: key for key in state}
    returns.update(zip(["x", *state], outputs))
    return dict(ops=ops, returns=returns), paths, (inputs, outputs)


def bind(core, cutoff, name):
    state = {f"rank{r}": dict(domain="node", irrep="1o" if r == 1 else f"cartesian:{r}", width="C")
             for r in range(1, core.max_v + 1) if len(core.blocks) > 1}
    bodies, bindings, ports = {}, {}, {}
    for index, block in enumerate(core.blocks):
        label = f"layer{index}"
        bodies[label], bindings[label], ports[label] = _layer(block, core.num_rbf, state)
    spec = dict(schema=2, channels=core.dim_embedding, num_rbf=core.num_rbf, cutoff=cutoff,
                edge_convention="receiver_i", vectors=False, output_mode="layers", state=state,
                blocks=bodies, schedule=list(bodies))
    bind_interactions(core, name, spec, ports, bindings, seed={}, boundary=dict(ordered_dyads="bond_vector"))
    core._joint_cpu_force_inference = True
    core._joint_cuda_force_inference = True
