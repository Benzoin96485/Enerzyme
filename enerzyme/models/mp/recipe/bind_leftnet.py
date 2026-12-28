"""Bind local-frame messages and transitions to LEFTNet and AlphaNet."""

import torch

from ..block import BlockState
from .bind import _fn, _instrumented, _radial_cache, _sender_indices, _template, bind_interactions, bind_training_backends
from .lower import lower


def _phase_op(graph, op, inputs, values, native, owner):
    from ..message.frame.message import apply_rope, contract_quantum

    if op.kind == "rotary":
        return graph.call_function(apply_rope, inputs)
    if op.kind == "mps_phase":
        return graph.call_method("_phase", (native(op.name), *inputs))
    if op.kind == "complex_contract":
        return graph.call_function(contract_quantum, (*inputs, values["_real"], values["_imag"], op.literal))
    return None


def lower_block(program, inputs, paths):
    if "quantum" in inputs:
        inputs = (*inputs, "_real", "_imag")
    return lower(program, inputs, True, bindings=paths, emit_bound_op=_phase_op)


def execute(block, state, ctx, weights, direction, node_frame):
    if torch.is_autocast_enabled(ctx.rbf.device.type) or _instrumented(
        *block.message.modules(), *block.transition.modules()
    ):
        return None
    # FrameEmbed computes the direction with its own epsilon. Reusing ctx.unit()
    # here would change both the vector update and its coordinate derivatives.
    extra = (weights, direction.unsqueeze(-1))
    if block.transition.frame_reduce is not None:
        extra += (node_frame,)
    if block.quantum_layer is not None:
        real, imag = ctx.cache["quantum_kernels"]
        index = block.quantum_layer
        extra += (state.aux["rope"], state.aux["quantum"], real[index], imag[index])
    outputs = _fn(block, ctx)(
        block, x=state.scalar, v=state.equi, rbf=ctx.rbf, extra=extra,
        i=ctx.receiver, j=_sender_indices(ctx), n=ctx.num_nodes, radial_cache=_radial_cache(ctx),
    )
    if block.quantum_layer is not None:
        scalar, vector, angle, quantum = outputs
        rope = torch.complex(torch.cos(angle), torch.sin(angle))
        return BlockState(scalar, vector, state.edge, {"quantum": quantum, "rope": rope})
    return BlockState(outputs[0], outputs[1], state.edge, state.aux)


def _temporal(core, spec, paths, seed, inputs):
    """Expose real/imaginary pairs to YAML and keep the live complex state in the blocks."""
    block = core.blocks[0]
    msg = block.message
    hidden, chi = msg.hidden, core.main_chi1
    seed.update(species="embed_norm", initial="kernel1")
    paths.update(normalized="message.embed.norm", phase="message", next_rope="message.scale2")
    inputs.extend(("rope", "quantum"))
    spec["state"]["rope"]["width"] = hidden // 2
    spec["state"]["quantum"]["width"] = 2 * chi
    initial = spec["blocks"]["environment"]["ops"]
    next(op for op in initial if op[0] == "initial")[-1] = 2 * chi
    finish = spec["blocks"]["finish"]
    for op in finish["ops"]:
        if op[1] == "divide":
            op[-1] = chi
    ops = spec["blocks"]["layer0"]["ops"]
    for op in list(ops):
        if op[0] == "phase":
            op[-1] = dict(heads=msg.head, hidden=msg.hidden_chi, channels=msg.chi1,
                          rank=msg.chi2, dropout=isinstance(msg.dropout, torch.nn.Dropout))
        elif op[0] == "aggregate":
            op[1] = msg.reduce + "_receiver"
        elif op[0] == "norm_before":
            if msg.norm_before is None:
                ops.remove(op)
            else:
                paths["norm_before"] = "message.norm_before"
        elif op[0] == ["angles", "dx"]:
            if msg.norm_before is None:
                op[2] = "aggregate"
            op[3][0] = msg.chi1
        elif op[0] == "next_rope":
            if msg.norm_after is not None:
                ops.insert(ops.index(op), ["norm_after", "layer_norm", "angles"])
                paths["norm_after"] = "message.norm_after"
                op[2] = "norm_after"
            op[-1] = hidden // 2
        elif op[0] == "next_quantum":
            op[-1] = block.eps
        elif op[0] == "length" and core.embed.scalarization == "l1":
            op[-1] = "l1"
    return finish


def bind(core, cutoff, name):
    embed = core.embed
    spec = _template(name)
    spec.update(channels=embed.width, num_rbf=embed.num_rbf, cutoff=embed.cutoff, window_input="cutoff_values_sr")
    spec["local_frame"]["eps"] = embed.eps
    if embed.lse.projection_smoothing:
        pair = next(op for op in spec["blocks"]["environment"]["ops"] if op[1] == "frame_pair")
        pair[-1]["projection_smoothing"] = embed.lse.projection_smoothing
    seed = dict(
        basis="radial.net.0", hidden="radial.net.1", filter="radial.net.2",
        projected="lse.structure.mix.0", activated="lse.structure.mix.1", pair="lse.lin",
    )
    paths = dict(
        node_hidden="message.embed.x_proj.0", node_act="message.embed.x_proj.1",
        node_proj="message.embed.x_proj.2", rbf_proj="message.embed.rbf_proj",
        edge_hidden="message.embed.dir_proj.0", edge_act="message.embed.dir_proj.1",
        edge_proj="message.embed.dir_proj.2", projection="transition.vec_proj",
        mix="transition.mix.0", mix_act="transition.mix.1", mixed="transition.mix.2",
    )
    inputs = ["weights", "frame_direction"]
    body = spec["blocks"]["layer0"]
    if embed.scalarization == "frame":
        length = next(op for op in body["ops"] if op[0] == "length")
        length[1:] = ["frame_reduce", "a", "node_frame"]
        width = core.blocks[0].transition.projection_smoothing
        if any(block.transition.projection_smoothing != width for block in core.blocks):
            raise ValueError("A shared frame recipe needs matching projection_smoothing across blocks.")
        if width:
            length.append({"projection_smoothing": width})
        paths["length"] = "transition.frame_reduce"
        inputs.append("node_frame")

    # The initial neighborhood and frame weights are computed once by FrameEmbed.
    # Include their operations in the exported recipe, outside the bound schedule.
    keys = [f"layer{i}" for i in range(len(core.blocks))]
    outputs = ["s2", "v2"]
    head, tail = None, {}
    if embed.quantum:
        tail["finish"] = _temporal(core, spec, paths, seed, inputs)
        head = {"quantum_mix": "quantum_mix"}
        outputs.extend(("next_rope", "next_quantum"))
    spec["blocks"] = {"environment": spec["blocks"]["environment"], **dict.fromkeys(keys, body), **tail}
    spec["schedule"] = ["environment", *(keys[i] for i in core.schedule), *tail]
    ports = {key: (inputs, outputs) for key in keys}
    bind_interactions(core, name, spec, ports, dict.fromkeys(keys, paths), seed=seed, head=head)
    core._joint_cpu_force_inference = True
    core._joint_cuda_force_inference = True
    if embed.quantum:
        # CUDA Inductor can agree on E and F yet change mixed derivatives
        # through the recurrent complex contractions, even with fixed RNG.
        bind_training_backends(core, {("cuda", torch.float32): "aot_eager"})
