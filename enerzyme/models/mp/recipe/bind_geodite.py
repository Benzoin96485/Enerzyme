"""Bind Geodite's polynomial attention, degree-wise edge updates and node coupling."""

import math

import torch
from torch import nn

from .bind import _fn, _instrumented, _sender_indices, _template, bind_interactions
from .lower import lower


def _head_dot(query_key, gate, heads):
    from ..ops.attention import head_dot

    if torch.compiler.is_compiling() and query_key.device.type == "cpu":
        # CPU Inductor can split the broadcast in the coordinate backward
        # into incompatible loop ranges. Keep one row per attention head.
        width = query_key.shape[-1] // heads
        return torch.bmm(query_key.reshape(-1, 1, width), gate.reshape(-1, width, 1)).reshape(-1, heads)
    return head_dot(query_key, gate, heads)


def _emit(graph, op, inputs, values, native, owner):
    if op.kind == "head_dot":
        return graph.call_function(_head_dot, (*inputs, op.literal))
    if op.kind == "head_mul":
        return graph.call_method("apply_attention", (native(op.name), *inputs))
    if op.kind == "dropout":
        return graph.call_method("drop_attention", (native(op.name), *inputs))
    return None


def lower_block(program, inputs, paths):
    return lower(program, inputs, True, bindings=paths, functional_activations=True, emit_bound_op=_emit)


def execute(block, state, ctx):
    msg = block.message
    if (not ctx.num_edges or torch.is_autocast_enabled(ctx.rbf.device.type)
            or _instrumented(*msg.modules(), *block.coupling.modules())
            or msg.tile_size(state.equi, ctx.receiver)):
        return None
    extra = (state.scalar, state.equi, state.edge, ctx.cache["geodite_harmonics"].unsqueeze(-1))
    return _fn(block, ctx)(block, extra=extra, rbf=ctx.rbf, i=ctx.receiver, j=_sender_indices(ctx), n=ctx.num_nodes)


def _edge_ops(msg, ops, paths, edges, axis):
    """Expand only the live degrees and preserve the order of norm, projection and gate."""
    ops.extend([["value_query", "linear_no_bias", "tensor", msg.evec_dim], ["dst", "receiver", "value_query"]])
    paths["value_query"] = "message.value_query.linear"
    degrees = range(1, msg.lmax + 1)
    for prefix, source in (("dst", "dst"), ("part", "tensor"), ("axis", axis)):
        if prefix != "axis" or msg.edge_spec.reject:
            ops.append([[f"{prefix}{k}" for k in degrees], "split_degrees", source])
    score = None
    for k in degrees:
        paths[f"value_key{k}"] = f"message.value_key.{k - 1}.linear"
        ops.extend([
            [f"value_key{k}", "linear_no_bias", f"part{k}", msg.evec_dim],
            [f"src{k}", "sender", f"value_key{k}"],
        ])
        if msg.edge_spec.reject:
            ops.append([f"score{k}", "rejection_inner", f"dst{k}", f"src{k}", f"axis{k}"])
        else:
            ops.append([f"score{k}", "dot", f"dst{k}", f"src{k}"])
        if score is None:
            score = f"score{k}"
        else:
            ops.append([f"combined{k}", "add", score, f"score{k}"])
            score = f"combined{k}"

    def chain(source, name, layers):
        from ...geodite.interaction import Dense

        for index, layer in enumerate(layers):
            path = f"message.{name}.{index}"
            label = f"{name}{index}"
            if isinstance(layer, Dense):
                ops.append([label, "linear_no_bias", source, layer.linear.out_features])
                paths[label] = path + ".linear"
                if layer.norm is not None:
                    ops.append([label + "_norm", "layer_norm", label])
                    label += "_norm"
                    paths[label] = path + ".norm"
                if layer.activation is not None:
                    ops.append([label + "_act", "silu", label])
                    label += "_act"
            elif isinstance(layer, nn.LayerNorm):
                ops.append([label, "layer_norm", source])
                paths[label] = path
            else:
                kind = {nn.SiLU: "silu", nn.Tanh: "tanh", nn.Sigmoid: "sigmoid"}[type(layer)]
                ops.append([label, kind, source])
            source = label
        return source

    value = chain(edges, "edge_mlp", msg.edge_mlp)
    gate = chain(score, "edge_gate", msg.edge_gate.children())
    ops.extend([["delta", "mul", value, gate], ["next_bond", "add", edges, "delta"]])


def bind(core, cutoff, name):
    embed = core.embed
    spec = _template(name)
    spec.update(channels=embed.width, num_rbf=embed.num_rbf, cutoff=cutoff)
    for key in ("axis", "steerable"):
        spec["state"][key]["irrep"] = f"polynomial:{embed.lmax}"
    original = spec["blocks"]["seed"]["ops"]
    init = original[:next(i for i, line in enumerate(original) if isinstance(line, list) and line[0] == ["s", "t"])]
    init[0][-1]["elements"] = embed.node_init.neighbor_embedding.num_embeddings
    init[-1][-1] = embed.lmax
    message, coupling = [line["sequence"] for line in original if isinstance(line, dict)]
    seed = dict(neighbor="node_init.neighbor_embedding", radial="node_init.radial_proj.linear",
                node_density="node_init.density.linear", update="node_init.update.0.linear",
                initial="node_init.update.1.linear", edge_radial="edge_init.radial_proj.linear")
    spec["blocks"] = {}
    ports, bindings = {}, {}
    for index, block in enumerate(core.blocks):
        key = f"layer{index}"
        msg = block.message
        x, edges, axis = ("x", "bond", "axis") if index else ("initial", "edges", "harmonics")
        ops = [] if index else list(init)
        paths = dict(
            s="message.norm", attention="message", query="message.query.linear", key="message.key.linear",
            edge_logits="message.edge_attention.linear", edge_filter="message.edge_filter.linear",
            value_hidden="message.value.0.linear", value="message.value.1.linear",
            filter_hidden="message.scalar_filter.0.linear", filter_out="message.scalar_filter.1.linear",
            density="message.density.linear", mixed="coupling.mix.linear",
            gate_hidden="coupling.gate.0.linear", gate_out="coupling.gate.1.linear",
        )
        ops.extend([
            [["s", "t"], "tensor_rms", x, "steerable", msg.norm.eps],
            ["edge_logits", "linear_no_bias", edges, "C"], ["edge_filter", "linear_no_bias", edges, "3C"],
        ])
        for line in message:
            op = list(line)
            if op[0] == "logits":
                op[-1] = msg.num_heads
            elif op[0] == "weights":
                op[-1] = math.sqrt(embed.width)
                if msg.dropout:
                    op[0] = "undropped"
                    ops.append(op)
                    op = ["weights", "dropout", "undropped", msg.dropout]
                    paths["weights"] = "message"
            elif op[0] == "injection":
                op[-1] = axis
            elif op[0] == "scaled_rbf":
                op[-1] = embed.num_rbf
            ops.append(op)
        if msg.update_edges:
            _edge_ops(msg, ops, paths, edges, axis)
        ops.extend(coupling)
        bond = "next_bond" if msg.update_edges else edges
        returns = dict(x="next_x", bond=bond, axis=axis, steerable="next_t")
        spec["blocks"][key] = dict(ops=ops, returns=returns)
        ports[key] = ((x, "steerable", edges, axis), ("next_x", "next_t", bond))
        bindings[key] = paths
    spec["schedule"] = list(ports)
    bind_interactions(core, name, spec, ports, bindings, seed=seed)
    core._joint_cpu_force_inference = True
    core._joint_cuda_force_inference = True
