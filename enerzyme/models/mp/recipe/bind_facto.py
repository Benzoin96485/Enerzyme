"""FACTO factorized attention, invariant feedback and optional degree-wise transport."""

import math

import torch

from .bind import _fn, _instrumented, _sender_indices, bind_interactions, concat_ports
from .lower import lower


def _residual(stored, update):
    # Keep the same reduction boundary as the native FACTO interaction.
    if torch.compiler.is_compiling() and stored.device.type == "cpu":
        return torch.stack((stored, update)).sum(0)
    return stored + update


def lower_block(program, inputs, paths):
    def emit(graph, op, nodes, values, native, owner):
        if op.kind == "add" and op.inputs[0] in inputs:
            return graph.call_function(_residual, nodes)
        return None

    return lower(program, inputs, True, bindings=paths, functional_activations=True, emit_bound_op=emit)


def execute(block, state, ctx):
    if not ctx.num_edges or torch.is_autocast_enabled(ctx.rbf.device.type) or _instrumented(
        *(m for m in block.modules() if m is not block.fn)
    ):
        return None
    edge = state.edge
    extra = (*state.equi, edge.rho)
    if block.update_tensors:
        extra += (*edge.xi, *(y.unsqueeze(-1) for y in edge.harmonics))
    args = {"window": edge.chi.unsqueeze(-1)} if block.transport is not None else {}
    return _fn(block, ctx)(block, x=state.scalar, extra=extra, i=ctx.receiver,
                           j=_sender_indices(ctx), n=ctx.num_nodes, **args)


def _layer(core, block, state):
    widths = core.tensor_channels
    degrees = range(1, len(widths) + 1)
    xi = [f"xi{k}" for k in degrees]
    tensors = [f"t{k}" for k in degrees]
    wide = dict(width="C", init="torch")
    shared = dict(width=block.attention.group_dim, init="torch")
    ops = [
        [["rho", *xi], "split_widths", "rbf", ["C", *widths]],
        [["s", *tensors], "coupled_rms", "x", *state, core.rms_epsilon],
        ["query", "linear", "s", wide], ["key", "linear", "s", shared], ["value", "linear", "s", shared],
        ["key_gate", "silu", "key"], ["source", "mul", "key_gate", "value"],
        ["groups", "repeat_channels", "source", core.num_groups], ["gathered", "sender", "groups"],
        ["weighted", "mul", "rho", "gathered"], ["pooled", "sum_receiver", "weighted"],
        ["query_gate", "silu", "query"], ["gated", "mul", "query_gate", "pooled"],
        ["mixed", "linear", "gated", wide], ["mid", "silu", "mixed"],
    ]
    paths = dict(s="norm", query="attention.query", key="attention.key", value="attention.value",
                 mixed="attention.mix", feedback="feedback.mix", gate="feedback.to_gate", residual="feedback.to_residual")
    for k, width in enumerate(widths, 1):
        for side in ("left", "right"):
            paths[f"{side}{k}"] = f"feedback.{side}.{k - 1}"
            ops.append([f"{side}{k}", "linear_no_bias", f"t{k}", dict(width=width, init="torch")])
        ops.append([f"dot{k}", "dot", f"left{k}", f"right{k}"])
    dots = concat_ports(ops, "dots", [f"dot{k}" for k in degrees])
    ops.extend([
        ["feedback", "linear", dots, wide], ["gate", "linear", "mid", wide],
        ["residual", "linear", "mid", wide], ["contribution", "mul", "feedback", "gate"],
        ["delta", "add", "contribution", "residual"], ["scaled", "scale", "delta", block.residual_scale],
        ["next_x", "add", "x", "scaled"],
    ])
    inputs = [*state, "rho"]
    returns = dict(x="next_x", **{key: key for key in state})
    if block.update_tensors:
        inputs.extend([*xi, *(f"y{k}" for k in degrees)])
        for k, (key, width) in enumerate(zip(state, widths, strict=True), 1):
            dim = dict(width=width, init="torch")
            paths[f"project{k}"] = f"injection.project.{k - 1}"
            ops.extend([
                [f"raw{k}", "harmonics", k], [f"y{k}", "divide", f"raw{k}", math.sqrt(4 * math.pi)],
                [f"project{k}", "linear", "mid", dim], [f"source{k}", "sender", f"project{k}"],
                [f"amplitude{k}", "mul", f"source{k}", f"xi{k}"],
                [f"message{k}", "mul", f"amplitude{k}", f"y{k}"],
                [f"injection{k}", "sum_receiver", f"message{k}"],
            ])
            update = f"injection{k}"
            if block.transport is not None:
                paths[f"align{k}"] = f"transport.align.{k - 1}"
                paths[f"payload{k}"] = f"transport.message.{k - 1}"
                paths[f"transport_gate{k}"] = f"transport.gate.{k - 1}"
                ops.extend([
                    [f"align{k}", "linear_no_bias", f"t{k}", dim], [f"aligned{k}", "sender", f"align{k}"],
                    [f"score{k}", "dot", f"aligned{k}", f"y{k}"],
                    [f"payload{k}", "linear_no_bias", f"t{k}", dim], [f"carried{k}", "sender", f"payload{k}"],
                    [f"transport_gate{k}", "linear", "mid", dim],
                    [f"edge_gate{k}", "sender", f"transport_gate{k}"],
                    [f"tapered{k}", "mul", "window", f"edge_gate{k}"],
                    [f"weight{k}", "mul", f"tapered{k}", f"score{k}"],
                    [f"transport{k}", "mul", f"weight{k}", f"carried{k}"],
                    [f"received{k}", "sum_receiver", f"transport{k}"],
                    [f"update{k}", "add", update, f"received{k}"],
                ])
                update = f"update{k}"
            ops.extend([[f"inc{k}", "scale", update, block.residual_scale],
                        [f"next{k}", "add", key, f"inc{k}"]])
            returns[key] = f"next{k}"
    return dict(ops=ops, returns=returns), paths, (inputs, list(returns.values()))


def bind(core, cutoff, name):
    state = {f"degree{k}": dict(domain="node", irrep=f"{k}{'o' if k % 2 else 'e'}", width=width)
             for k, width in enumerate(core.tensor_channels, 1)}
    bodies, paths, ports = {}, {}, {}
    for index, block in enumerate(core.blocks):
        key = f"layer{index}"
        bodies[key], paths[key], ports[key] = _layer(core, block, state)
    spec = dict(schema=2, channels=core.scalar_dim, num_rbf=core.num_rbf, cutoff=core.cutoff_sr,
                edge_convention="receiver_i", vectors=False, output_mode="layers", state=state,
                window_input="edge_envelope_weight", isolated_references=True, blocks=bodies, schedule=list(bodies))
    bind_interactions(core, name, spec, ports, paths, seed={"descriptors": "linear"})
    core._joint_cpu_force_inference = True
    core._joint_cuda_force_inference = True
