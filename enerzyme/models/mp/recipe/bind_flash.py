"""Compile Cartesian transport, electronic allocation and the scalar outer shell."""

import math

import torch
from torch import nn

from ...hyff.cartesian import geometry
from .bind import _fn, _instrumented, bind_interactions
from .cartesian_layers import electronic_attention


def _transport(block, prefix, update, elements):
    """Reuse the Cartesian shell's transport and invariant updates at their native widths."""
    paths = dict(scalar_norm="scalar_norm", sender2="sender", s_out="s_out", update_norm="update_norm",
                 receiver_gate="receiver", exponent="exponent", expert="expert")
    ops = [["scalar_norm", "layer_norm", "x"]]

    def linear(label, source, path=None):
        path = path or label
        module = block.get_submodule(path)
        if isinstance(module, nn.Identity):
            ops.append([label, "scale", source, 1.0])
        else:
            kind = "linear_no_bias" if module.bias is None else "linear"
            ops.append([label, kind, source, dict(width=module.out_features, init="torch")])
            paths[label] = path

    linear("sender2", "scalar_norm", "sender")
    source = "basis"
    for j, module in enumerate(block.radial):
        label = f"radial{j}"
        if isinstance(module, nn.SiLU):
            ops.append([label, "silu", source])
            paths[label] = f"radial.{j}"
        else:
            linear(label, source, f"radial.{j}")
        source = label
    ops.extend([
        ["neighbor", "sender", "sender2"],
        ["quarter", "scale", "env", 0.25],
        ["filter", "mul", "quarter", source],
        ["weights", "mul", "neighbor", "filter"],
    ])
    begin = next(i for i, op in enumerate(prefix) if op[1:3] == ["split", "weights"])
    for line in prefix[begin:]:
        label, kind = line[:2]
        if label == "s_out":
            break
        if kind == "linear_no_bias":
            linear(label, line[2])
        elif block.scalar_only and kind == "split":
            ops.append([["ss", "wvt", "wtv"], "split", "weights"])
        else:
            ops.append(line)
        if block.scalar_only and label == "ms":
            ops.append(["ds", "sum_receiver", "ms"])
            break
    ops.extend([
        ["degree", "sum_receiver", "env"],
        ["exponent", "coordination_scale", "degree", dict(width=len(block.exponent), reference=20)],
        ["receiver_gate", "linear_no_bias", "scalar_norm", dict(width=len(block.exponent), init="torch")],
        ["unit_gate", "ones_like", "receiver_gate"],
        ["shifted", "add", "unit_gate", "receiver_gate"],
        ["gate", "mul", "shifted", "exponent"],
        ["coord", "coordination", "degree", 20],
    ])
    gate = "gate"
    if not block.scalar_only:
        ops.append([["gs", "gv", "gt"], "split", "gate"])
        gate = "gs"
    ops.append(["scalar_delta", "mul", gate, "ds"])
    linear("s_out", "scalar_delta")
    ops.append(["candidate", "add", "x", "s_out"])
    ops.extend(electronic_attention(block, paths, "candidate", "s"))
    options = dict(**elements, hidden=block.expert.first.shape[1] // 2, width=block.expert.up.shape[1])
    if block.scalar_only:
        ops.extend([
            ["update_norm", "layer_norm", "s"],
            ["environment", "concat", "update_norm", "coord"],
            ["expert", "species_mlp", "environment", "condition", options],
            ["updated", "add", "s", "expert"],
        ])
        return ops, paths, ["updated", "condition"]
    for key, previous in (("v", "vector"), ("t", "tensor")):
        delta, current = key + "_delta", key + "_current"
        ops.append([delta, "mul", "g" + key, "d" + key])
        linear(key + "_out", delta)
        if block.first:
            ops.append([current, "scale", key + "_out", 1.0])
        else:
            ops.append([current, "add", key + "_out", previous])
    start = next(i for i, line in enumerate(prefix) if line[0] == "v_mix")
    for line in prefix[start:]:
        label = line[0]
        if label in ("v_mix", "t_mix"):
            linear(label, line[2])
        elif label == "norms":
            ops.extend([
                ["roots", "sqrt_offset", "squared", 1.0],
                ["ones", "ones_like", "roots"],
                ["denom", "add", "ones", "roots"],
                ["ratio", "normalize_moment", "squared", "denom"],
                ["norms", "asinh", "ratio"],
            ])
        elif label == "environment":
            ops.append(["invariants", *line[1:]])
            ops.append(["environment", "concat", "invariants", "coord"])
        else:
            ops.append(line)
    paths.update(gain_v="cross_gain", gain_t="cross_gain")
    for line in update:
        label, kind = line[:2]
        if label == "expert":
            ops.append(["expert", "species_mlp", "environment", "condition", options])
        elif kind == "split_widths":
            ops.append([*line[:-1], ["C"] + [block.t] * 4])
        elif label == "dots":
            ops.extend([["raw_dots", *line[1:]], ["dots", "asinh", "raw_dots"]])
        elif label == "closure":
            linear(label, line[2])
        elif label in ("cv", "ct"):
            ops.append([label, kind, "vn", line[3]])
        elif label in ("v_step", "t_step"):
            gate = label[0] + "_gate"
            ops.extend([[gate, "tanh", line[2]], [label, kind, gate, line[3]]])
        else:
            ops.append(line)
    return ops, paths, ["updated", "v_next", "t_next"]


def _thin(block):
    paths = {"norm": "norm"}
    ops = [["norm", "layer_norm", "x"]]

    def chain(source, key, sequence):
        for j, layer in enumerate(sequence):
            label = f"{key}{j}"
            paths[label] = f"{key}.{j}"
            if isinstance(layer, nn.SiLU):
                ops.append([label, "silu", source])
            else:
                ops.append([label, "linear", source, dict(width=layer.out_features, init="torch")])
            source = label
        return source

    send = chain("norm", "sender", block.sender)
    radial = chain("basis", "radial", block.radial)
    paths["receiver_gate"] = "receiver"
    ops.extend([
        ["source", "sender", send],
        ["mix", "mul", "source", radial],
        ["quarter", "scale", "env", 0.25],
        ["message", "mul", "mix", "quarter"],
        ["aggregate", "sum_receiver", "message"],
        ["receiver_gate", "linear_no_bias", "norm", dict(width=block.receiver.out_features, init="torch")],
        ["ones", "ones_like", "receiver_gate"],
        ["gate", "add", "ones", "receiver_gate"],
        ["gated", "mul", "aggregate", "gate"],
        ["normalized", "divide", "gated", math.sqrt(21)],
    ])
    delta = chain("normalized", "out", block.out)
    ops.append(["updated", "add", "x", delta])
    return ops, paths, ["updated"]


def bind(core, spec, seed, transport, recurrent, elements):
    chem = core.embed.chem
    spec.update(embedding_inputs=dict(element_embedding=chem.in_features, graph_state=3),
                state=dict(features=dict(domain="node", irrep="0e", width=core.dim_feature_out)),
                output_state="features", schedule=["shells"])
    ops = [
        ["chem", "linear_no_bias", "element_embedding", dict(width=chem.out_features, init="torch")],
        ["chem_src", "sender", "chem"],
        ["chem_dst", "receiver", "chem"],
        ["pair", "add", "chem_src", "chem_dst"],
        ["radial", "concat", "rbf", "pair"],
        ["safe", "clamp", "bond_length", dict(min=1.e-9)],
        ["axis", "normalize_moment", "bond_vector", "safe"],
        ["dyad", "stf_outer", "axis", "axis"],
    ]
    state = ["x"]
    bindings, ports = {}, {}
    for i, block in enumerate(core.blocks):
        thin = i == len(core.blocks) - 1
        key = "outer" if thin else f"layer{i}"
        prefix = key + "_"
        if thin:
            steps, paths, outputs = _thin(block)
        else:
            steps, paths, outputs = _transport(block, seed if block.first else transport, recurrent, elements)
        names = dict(zip(("x", "vector", "tensor"), state))
        names.update(basis="radial", u="axis", q="dyad", env=prefix + "switch",
                     graph_state="graph_state", element_embedding="element_embedding")
        ops.append([names["env"], "switch_window", "bond_length",
                    dict(cutoff=block.cutoff, width=block.width, order=3 if block.c3 else 2)])
        inputs = [state[0]]
        if not thin and not block.first:
            inputs.extend(state[1:])
        aliases = ["basis", "env"] if thin else ["basis", "env", "u", "q"]
        if not thin and block.prune:
            spec.setdefault("edge_views", {})[key] = dict(cutoff=block.cutoff)
            for label in aliases:
                ops.append([prefix + label, "row_gather", names[label], prefix + "rows"])
                names[label] = prefix + label
        inputs.extend(names[k] for k in aliases)
        if not thin:
            inputs.extend(("element_embedding", "graph_state"))
            if block.prune:
                inputs.extend((prefix + "sender", prefix + "receiver"))
        for label, kind, *args in steps:
            args = [names.get(a, a) if isinstance(a, str) else a for a in args]
            if not thin and block.prune:
                if kind == "sender":
                    kind, args = "row_gather", [*args, prefix + "sender"]
                elif kind == "sum_receiver":
                    kind, args = "node_sum", [*args, prefix + "receiver"]
            for target in label if isinstance(label, list) else [label]:
                names[target] = prefix + target
            target = [names[k] for k in label] if isinstance(label, list) else names[label]
            ops.append([target, kind, *args])
        if thin:
            ops.append(["final_features", "concat", names["updated"], state[1]])
        state = [names[k] for k in outputs]
        ports[key] = inputs, state
        bindings[key] = {names[label]: path for label, path in paths.items()}
    spec["blocks"]["shells"] = dict(ops=ops, returns=dict(x=state[0], features="final_features"))
    bind_interactions(core, "hyff", spec, ports, bindings, seed=dict(chem="chem", elements="lookup", stf="stf"),
                      interaction_program="shells")
    core._joint_cuda_force_inference = True


def step(block, state, ctx, graph, env):
    if torch.is_autocast_enabled(state.scalar.device.type) or _instrumented(
        *block.radial.modules(), *block.attention.modules()
    ):
        return None
    if not block.first and _instrumented(block.v_in, block.t_in):
        return None
    if not block.scalar_only and _instrumented(block.v_out, block.t_out):
        return None
    batch = ctx.batch if ctx.batch is not None else ctx.receiver.new_zeros(ctx.num_nodes)
    stats = ctx.inputs["graph_state"]
    u, _, q = graph.cached("hyff_angles", lambda: geometry(graph, state.aux["stf"]))
    previous = () if block.first else state.equi
    extra = (state.scalar, *previous, graph.rbf, env[:, None], u, q, ctx.inputs["element_embedding"],
             stats.index_select(0, batch))
    options = {}
    if block.prune:
        extra += (graph.sender, graph.receiver)
    else:
        options = dict(i=graph.receiver, j=graph.sender)
    values = _fn(block, ctx)(block, extra=(*extra, state.aux["groups"], state.aux["stf"]),
                             n=graph.num_nodes, batch=batch, num_graphs=len(stats), **options)
    if block.scalar_only:
        return state.with_updates(scalar=values[0], equi=None, aux={"condition": values[1]})
    return state.with_updates(scalar=values[0], equi=values[1:])


def thin_step(block, state, ctx, env):
    graph = state.edge
    if torch.is_autocast_enabled(state.scalar.device.type) or _instrumented(block.radial, block.sender, block.out):
        return None
    result, = _fn(block, ctx)(block, extra=(state.scalar, graph.rbf, env[:, None]),
                              i=graph.receiver, j=graph.sender, n=graph.num_nodes)
    return state.with_updates(scalar=result, edge=None)
