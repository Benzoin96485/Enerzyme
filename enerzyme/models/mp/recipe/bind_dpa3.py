"""RepFlow updates on a shared receiver-triplet graph with live residual weights."""

from functools import partial
import operator

import torch

from ...dpa3.interaction import angle_weight
from ..block import FnBlock
from ..nn.activation import SCALAR_ACTIVATION_REGISTER, silut
from .bind import _fn, _instrumented, _template, bind_interactions
from .lower import lower


def _activation(fn):
    if isinstance(fn, partial) and fn.func is silut:
        return "silut", [fn.keywords["threshold"]]
    key = next(k for k, value in SCALAR_ACTIVATION_REGISTER.items() if value is fn)
    if key == "silut":
        return key, [3.0]
    return ("shifted_softplus" if key == "ssp" else key), []


def _init(spec, embed, act, options):
    """The radial layer owns the switch values, protection and learned edge seed."""
    body = spec["blocks"]["init"]
    seed = {}
    state = spec["state"]
    state["bond"]["width"] = embed.num_rbf - 4
    ops = body["ops"]
    for op in ops:
        if op[1] == "split_widths":
            op[-1][-1] = embed.num_rbf - 4
        elif op[0] == "directional":
            op[-1] = embed.stat_std
        elif op[0] == "angle_embed":
            op[-1]["width"] = embed.a_dim
        elif op[0] == "nodes":
            op[1:] = [act, "x", *options]
    if embed.update_angle:
        spec["triplets"]["cutoff"] = embed.a_rcut
        state["angle"]["width"] = embed.a_dim
        seed["angle_embed"] = "angle_embed"
    else:
        del spec["triplets"]
        start = next(i for i, op in enumerate(ops) if op[0] == "outgoing_vec")
        del ops[start:-1]
        for key in ("angle", "joint_window"):
            del state[key], body["returns"][key]
    return body, seed


def _update(block, cutoff, act, options):
    """Build each message once. Sequential updates consume the new bond and angle."""
    ops, paths = [], {}

    def emit(name, kind, *args):
        ops.append([name, kind, *args])
        return name

    def project(name, source, output=None):
        layer = getattr(block, name)
        paths[name] = "module." + name
        kind = "linear" if layer.bias is not None else "linear_no_bias"
        emit(name, kind, source, dict(width=layer.out_features, init="torch"))
        return emit(output, act, name, *options) if output else name

    def prefix(name, source, width, count):
        if count == width:
            return source
        emit([name, "unused_" + name], "split_widths", source, [count, width - count])
        return name

    def combine(group, source, messages, output):
        scale = block.update_residual
        if block.update_residual_init == "norm" and scale:
            scale = dict(std=scale)
        result = source
        for i, (tag, value, index) in enumerate(messages):
            if block.update_style == "res_residual":
                paths[tag] = f"module.{group}_residual.{index}"
                value = emit(tag, "channel_scale", value, scale)
            elif block.update_style == "res_incr":
                value = emit(tag, "scale", value, len(messages) ** -0.5)
            last = i == len(messages) - 1 and block.update_style != "res_avg"
            dest = output if last else f"{output}_{i}"
            result = emit(dest, "add", result, value)
        if block.update_style == "res_avg":
            result = emit(output, "divide", result, (len(messages) + 1) ** 0.5)
        return result

    def pair(name, edge):
        return emit(name, "concat", "atoms", edge)

    def gram(label, source, width):
        gated = emit("gated_" + label, "mul", source, "gate")
        scaled = emit("scaled_" + label, "scale", gated, block.inv_sqrt_neighbors)
        vector = emit("vectors_" + label, "mul", scaled, "h")
        moment = emit("moment_" + label, "sum_receiver", vector)
        left = prefix("left_" + label, moment, width, block.axis_neuron)
        result = emit("gram_" + label, "cross_gram", left, moment)
        return emit("sym_" + label, "divide", result, 3.0)

    def nodes(edge, packed):
        project("node_self", "x", "self_message")
        sym = emit("sym", "concat", gram("edge", edge, block.e_dim), gram("node", "neighbor", block.n_dim))
        project("node_sym", sym, "sym_message")
        project("node_edge", packed, "edge_message")
        emit("filtered", "mul", "edge_message", "gate")
        emit("gathered", "sum_receiver", "filtered")
        emit("edge_update", "divide", "gathered", block.neighbor_scale)
        count = block.n_multi_edge_message
        heads = ["edge_update"]
        if count > 1:
            heads = [f"head{i}" for i in range(count)]
            emit(heads, "split_widths", "edge_update", [block.n_dim] * count)
        messages = [("r_self", "self_message", 0), ("r_sym", "sym_message", 1)]
        messages.extend((f"r_edge{i}", head, i + 2) for i, head in enumerate(heads))
        return combine("node", "x", messages, "next_x")

    def compress(source, name, width, count):
        if not block.a_compress_rate:
            return source
        if block.a_compress_use_split:
            return prefix(name, source, width, count)
        return project(name, source)

    def angular(prefix, angle):
        temp = emit(prefix + "angular", "concat", angle, "center_triplet")
        temp = emit(prefix + "with_supply", "concat", temp, "supply")
        return emit(prefix + "packed", "concat", temp, "target")

    emit("center", "receiver", "x")
    emit("neighbor", "sender", "x")
    emit("atoms", "concat", "center", "neighbor")
    pair("pair", "bond")
    if not block.sequential_update:
        nodes("bond", "pair")
    project("edge_self", "pair", "direct")
    edge, messages = "bond", [("r_direct", "direct", 0)]
    if block.sequential_update:
        edge = combine("edge", edge, messages, "direct_bond")
        messages = []
    if block.update_angle:
        center = compress("x", "compress_node", block.n_dim, block.n_compress)
        bond = compress(edge, "compress_edge", block.e_dim, block.e_compress)
        source = "center" if center == "x" else emit("compressed_center", "receiver", center)
        emit("center_triplet", "outgoing", source)
        emit("supply", "incoming", bond)
        emit("target", "outgoing", bond)
        packed = angular("", "angle")
        project("angle_self", packed, "angle_update")
        combine("angle", "angle", [("r_angle", "angle_update", 0)], "next_angle")
        if block.sequential_update:
            packed = angular("updated_", "next_angle")
        project("angle_to_edge", packed, "hidden")
        emit("weighted", "mul", "hidden", "joint_window")
        emit("reduced", "sum_triplets", "weighted")
        norm = emit("normalized", "divide", "reduced", block.angular_scale)
        if not block.smooth_edge_update:
            norm = emit("selected", "where_lt", "length", norm, edge, cutoff)
        project("edge_from_angle", norm, "angle_message")
        messages.append(("r_indirect", "angle_message", 1))
    combine("edge", edge, messages, "next_bond")
    if block.sequential_update:
        nodes("next_bond", pair("new_pair", "next_bond"))
    return ops, paths


def bind(core, cutoff, name):
    embed, block = core.embed, core.blocks[0].module
    spec = _template(name)
    spec.update(channels=core.n_dim, num_rbf=core.num_rbf, cutoff=core.e_rcut)
    act, options = _activation(embed.act)
    init, seed = _init(spec, embed, act, options)
    ops, paths = _update(block, embed.a_rcut, act, options)
    if block.update_angle and not block.smooth_edge_update:
        spec["state"]["length"] = dict(domain="edge", irrep="0e", width=1)
        init["returns"]["length"] = "dist"
    returns = {key: key for key in spec["state"]}
    returns.update(x="next_x", bond="next_bond")
    if block.update_angle:
        returns["angle"] = "next_angle"
    keys = [f"layer{i}" for i in range(len(core.blocks))]
    spec["blocks"] = dict(init=init, **dict.fromkeys(keys, dict(ops=ops, returns=returns)))
    spec["schedule"] = ["init", *(keys[i] for i in core.schedule)]
    inputs = ["bond", "gate", "h"]
    outputs = ["next_x", "next_bond"]
    if block.update_angle:
        inputs.extend(("angle", "joint_window"))
        outputs.append("next_angle")
        if not block.smooth_edge_update:
            inputs.append("length")

    def prepare(current, program, local):
        return _RepFlowStep(current.module, current._fn, core.e_rcut)

    bind_interactions(core, name, spec, dict.fromkeys(keys, (inputs, outputs)),
                      dict.fromkeys(keys, paths), seed=seed, prepare=prepare)
    core._joint_cpu_force_inference = True
    core._joint_cuda_force_inference = True


def _emit(graph, op, layer, nodes, owner):
    if op.kind == "channel_scale":
        return graph.call_function(operator.mul, (layer, *nodes))
    return None


def lower_block(program, inputs, paths):
    return lower(program, inputs, True, bindings=paths, functional_activations=True, emit_bound_module=_emit)


class _RepFlowStep(FnBlock):
    def __init__(self, module, fn, cutoff):
        super().__init__(module, fn)
        self.cutoff = cutoff

    def forward(self, state, ctx):
        h, gate, angular_gate, i, j, first, second, _, _ = ctx.cache["repflow"]
        if ((not torch.compiler.is_compiling() and not i.numel())
                or torch.is_autocast_enabled(h.device.type) or _instrumented(*self.module.modules())):
            return super().forward(state, ctx)
        extra = (state.edge, gate[:, None], h.unsqueeze(-1))
        indices = {}
        if self.module.update_angle:
            weight = ctx.cached("repflow_gate", lambda: angle_weight(angular_gate, first, second))
            extra += (state.equi, weight[:, None])
            indices = dict(incoming=second, outgoing=first, ne=state.edge.shape[0])
            if not self.module.smooth_edge_update:
                extra += (ctx.within(self.cutoff).rbf[:, :1],)
        values = _fn(self, ctx)(self, x=state.scalar, extra=extra, i=i, j=j, n=state.scalar.shape[0], **indices)
        return state.with_updates(scalar=values[0], edge=values[1], equi=values[2] if self.module.update_angle else state.equi)
