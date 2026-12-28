"""Bind HyFF Cartesian, edge-frame, Flash and spherical transport to native parameter trees."""

from copy import deepcopy
import operator

import torch
from torch import nn

from ...hyff import VARIANTS
from ...hyff.cartesian import geometry
from ...hyff.common import switch
from .cartesian_layers import efm_shell
from .bind import _fn, _instrumented, _sender_indices, _template, bind_interactions
from .ir import _instructions
from .lower import lower


def _parts(body):
    """Separate transport from the local update at the invariant features."""
    ops = [line for _, line in _instructions(body["ops"], 2)]
    index = next(i for i, op in enumerate(ops) if op[0] == "expert")
    return ops[:index], ops[index:]


def _shell(block, prefix, update, elements):
    paths = {
        "scalar_norm": "scalar_norm", "update_norm": "update_norm", "expert": "expert",
        "s_out": "s_out", "v_mix": "v_mix", "t_mix": "t_mix", "closure": "closure",
    }
    for net in ("sender", "radial"):
        paths.update({f"{net}{j}": f"{net}.{j}" for j in range(3)})
    for key in ("v", "t"):
        paths[key + ("_current" if block.first else "_out")] = key + "_out"
        if not block.first:
            paths[key + "_in"] = key + "_in"
    if block.cross:
        paths.update(gain_v="cross_gain", gain_t="cross_gain")

    ops = []
    for line in deepcopy(prefix + update):
        label, kind = line[:2]
        if kind == "split_widths":
            line[-1] = ["C"] + [block.t] * (len(label) - 1)
        elif kind in ("linear", "linear_no_bias"):
            layer = block.get_submodule(paths[label])
            if isinstance(layer, nn.Identity):
                # The native preset can use identical edge and tensor widths.
                del paths[label]
                line[1:] = ["scale", line[2], 1.0]
            else:
                line[-1] = dict(width=layer.out_features, init="torch")
        elif label == "env":
            line[-1] = dict(cutoff=block.cutoff, width=block.width, order=2)
        elif label == "expert":
            line[-1] = dict(**elements, hidden=block.expert.first.shape[1], width=block.expert.second.shape[1])
        elif not block.cross and not block.last:
            if label in ("cv", "ct", "gain_v", "gain_t", "vu_cross", "tu_cross"):
                continue
            if label in ("v_step", "t_step"):
                line[-1] = label[0] + "u"
        ops.append(line)
    body = dict(ops=ops, returns=dict(x="updated", vector="v_current", tensor="t_current"))
    if not block.last:
        body["returns"].update(vector="v_next", tensor="t_next")
    if block.prune:
        body["cutoff"] = block.cutoff
    return body, paths


def bind(core, cutoff, name):
    spec = _template(name)
    seed, recurrent = _parts(spec["blocks"]["seed"])
    transport, terminal = _parts(spec["blocks"]["refine"])
    spec.update(channels=core.dim_embedding, num_rbf=core.num_rbf, cutoff=core.cutoff_sr, blocks={}, schedule=[])
    if VARIANTS[core.preset].family == "pro":
        from . import bind_pro

        return bind_pro.bind(core, spec)
    # Unrestricted CPU fusion changes mixed derivatives in the electronic
    # blocks and can change even the forward energy in the thin Flash shell.
    if core.blocks[0].attention is not None:
        core._cpu_force_training_option = ("cpp.max_horizontal_fusion_size", "max_fusion_size")
        if core.blocks[0].flash:
            core._cpu_force_inference_option = core._cpu_force_training_option
    for state in spec["state"].values():
        state["width"] = core.blocks[0].t

    # The compact bank follows the configured element order, which can
    # differ from the order of the corresponding nuclear charges.
    lookup = core.embed.lookup
    numbers = torch.where(lookup >= 0)[0]
    numbers = numbers[lookup[numbers].argsort()].tolist()
    elements = (dict(max_Za=core.max_Za) if numbers == list(range(1, core.max_Za + 1))
                else dict(atomic_numbers=numbers))
    if VARIANTS[core.preset].family == "flash":
        from . import bind_flash

        return bind_flash.bind(core, spec, seed, transport, recurrent, elements)
    ports, bindings = {}, {}
    for i, block in enumerate(core.blocks):
        key = "seed" if block.first else "refine" if block.last else f"layer{i}"
        body, paths = _shell(block, seed if block.first else transport, terminal if block.last else recurrent, elements)
        spec["blocks"][key] = body
        spec["schedule"].append(key)
        inputs = ["u", "q", "env"]
        if not block.first:
            inputs.extend(("vector", "tensor"))
        if block.mode == "efm":
            efm_shell(block, spec, i, body, paths, inputs)
        ports[key] = inputs, list(body["returns"].values())
        bindings[key] = paths
    bind_interactions(core, name, spec, ports, bindings, seed=dict(elements="lookup", stf="stf"))
    core._joint_cuda_force_inference = True


def _emit(graph, op, layer, nodes, owner):
    if op.kind == "coordination_scale":
        from ..ops.coordination import coordination_scale

        return graph.call_function(coordination_scale, (*nodes, layer, op.literal["reference"]))
    if op.kind == "channel_scale":
        return graph.call_function(operator.mul, (*nodes, layer))
    if op.kind == "tanh_channel_scale":
        value = graph.call_function(operator.getitem, (layer, 0 if op.name.endswith("gain_v") else 1))
        return graph.call_function(operator.mul, (graph.call_method("tanh", (value,)), *nodes))
    return None


def lower_block(program, inputs, paths):
    if program.sphere:
        from . import bind_pro

        return bind_pro.lower_block(program, inputs, paths)
    if any(op.kind == "species_mlp" for op in program.ops):
        inputs = (*inputs, "_element_groups", "_stf")
    return lower(program, inputs, True, bindings=paths, functional_activations=True,
                 emit_bound_module=_emit)


def step(block, state, ctx, graph, env):
    if block.flash:
        from . import bind_flash

        return bind_flash.step(block, state, ctx, graph, env)
    if torch.is_autocast_enabled(state.scalar.device.type) or _instrumented(block.sender, block.radial):
        return None
    if _instrumented(block.v_out, block.t_out) or (not block.first and _instrumented(block.v_in, block.t_in)):
        return None
    if block.efm is not None and _instrumented(*block.efm.modules()):
        return None
    if block.attention is not None and _instrumented(*block.attention.modules()):
        return None
    u, _, q = graph.cached("hyff_angles", lambda: geometry(graph, state.aux["stf"]))
    extra = (u, q, env[:, None])
    if not block.first:
        extra += state.equi
    options = dict(rbf=graph.rbf, i=graph.receiver, j=_sender_indices(graph))
    if block.mode == "efm":
        if block.prune:
            options = {}
            extra += (graph.rbf, graph.sender, graph.receiver)
        if block.efm is not None:
            frame = block.efm
            inner = state.edge.within(frame.radius) if frame.prune else state.edge
            window = inner.cached(("hyff_switch", frame.radius, 1.0, False),
                                  lambda: switch(inner.dist, frame.radius, 1.0, False))
            if frame.prune:
                axis, _, tensor = inner.cached("hyff_angles", lambda: geometry(inner, state.aux["stf"]))
                extra += (axis, tensor, window[:, None], inner.rbf, inner.sender, inner.receiver)
            else:
                extra += (window[:, None],)
        if block.attention is not None:
            batch = ctx.batch if ctx.batch is not None else ctx.receiver.new_zeros(ctx.num_nodes)
            stats = ctx.inputs["graph_state"]
            extra += (stats.index_select(0, batch),)
            options["batch"] = batch
            options["num_graphs"] = len(stats)
    s, v, t = _fn(block, ctx)(
        block, x=state.scalar, extra=(*extra, state.aux["groups"], state.aux["stf"]), n=graph.num_nodes, **options,
    )
    return state.with_updates(scalar=s, equi=(v, t))
