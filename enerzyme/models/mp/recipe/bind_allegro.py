"""Split the growing Allegro pair program at the native scalar and tensor taps."""

from dataclasses import replace
import math

import torch
from torch import nn

from ..dataflow import Dataflow
from ..nn.mlp import _ShiftedSoftplus
from .bind import _fn, _instrumented, _template, bind_interactions, with_neighbor_scale
from .lower import lower
from .rules import Edit, _concat_columns


_EMBED_INPUTS = ("sh", "scalar")
_EMBED_OUTPUTS = ("initial", "x0", "w0")


_ACTIVATIONS = {
    nn.SiLU: "silu",
    nn.GELU: "gelu",
    nn.Tanh: "tanh",
    nn.Mish: "mish",
    _ShiftedSoftplus: "shifted_softplus",
}


def _mlp(ops, paths, owner, path, source, output):
    """Translate variance-preserving fan-in initialization into Xavier gains."""
    net = owner.get_submodule(path).net
    after_activation = False
    for i, layer in enumerate(net):
        label = output if i == len(net) - 1 else f"{output}_{i}"
        if isinstance(layer, nn.Linear):
            fan, width = layer.in_features, layer.out_features
            gain = math.sqrt((fan + width) / ((1 if after_activation else 2) * fan))
            kind = "linear_no_bias"
            ops.append([label, kind, source, dict(width=width, gain=gain)])
            after_activation = False
        else:
            kind = _ACTIVATIONS[type(layer)]
            ops.append([label, kind, source])
            after_activation = True
        if kind not in ("tanh", "mish"):
            paths[label] = f"{path}.net.{i}"
        source = label


def bind(core, cutoff, name):
    from ...allegro.defaults import DEFAULT_BUILD_PARAMS

    spec = _template(name)
    spec.update(channels=core.dim_edge, num_rbf=DEFAULT_BUILD_PARAMS["num_rbf"],
                cutoff=cutoff if cutoff is not None else DEFAULT_BUILD_PARAMS["cutoff_sr"])
    spec["state"]["pairs"]["width"] = core.dim_feature_out
    ops = []
    spec["blocks"]["local"]["ops"] = ops
    split = [core.num_scalar_features, core.embed.weighter.weight_numel]
    seed = dict(sh="sph", initial="weighter", neighbor_scale="neighbor_scale")
    _mlp(ops, seed, core.embed, "scalar_mlp", "edge_embedding", "scalar")
    ops.append(["sh", "irreps_harmonics", core.l_max] if core.l_max else ["sh", "ones", "edge_embedding"])
    _mlp(ops, seed, core.embed, "tensor_weight", "scalar", "tensor_weight")
    ops.append(["initial", "weighted_channels", "sh", "tensor_weight", core.num_tensor_features])
    _mlp(ops, seed, core.embed, "pair_projection", "scalar", "projected")
    ops.append([["x0", "w0"], "split_widths", "projected", split])

    ports, bindings = {}, {}
    previous, history = "initial", "x0"
    taps = ["x0"]
    for i, block in enumerate(core.blocks, 1):
        key = f"pair{i}"
        env, pooled, scaled, local = (f"{k}{i}" for k in ("env", "sum", "scaled", "local"))
        tensor, updated, scalar = f"tensor{i}", f"updated{i}", f"x{i}"
        paths = bindings[key] = {env: "weighter", tensor: "product"}
        ports[key] = (["sh", previous, f"w{i-1}", *taps], [tensor, updated])
        types = [str(ir) for _, ir in block.product.base_out]
        target = types if block.product.path_channel_coupling else dict(out=types, path_channel_coupling=False)
        ops.extend([
            [env, "weighted_channels", "sh", f"w{i-1}", core.num_tensor_features],
            [pooled, "sum_receiver", env],
            [scaled, "scale", pooled, float(core.embed.neighbor_scale)],
            [local, "receiver", scaled],
            [tensor, "channel_product", previous, local, target],
        ])
        channels = tensor
        if len(types) > 1:
            # Pruning leaves 0e first. Keep the whole product for the next step.
            terms = [f"term{i}_{j}" for j in range(len(types))]
            ops.append([terms, "irreps_unpack", tensor])
            channels = terms[0]
        ops.append([f"input{i}", "concat", history, channels])
        _mlp(ops, paths, block, "latent", f"input{i}", updated)
        if i < len(core.blocks):
            ops.append([[scalar, f"w{i}"], "split_widths", updated, split])
            ops.append([f"history{i}", "concat", history, scalar])
            taps.append(scalar)
            previous, history = tensor, f"history{i}"
        else:
            ops.append(["result", "concat", history, updated])
    bind_interactions(core, name, spec, ports, bindings, seed=seed, interaction_program="local",
                      embedding_program="local", embedding_ports=(_EMBED_INPUTS, _EMBED_OUTPUTS),
                      boundary=dict(neighbor_scale="scale"))


def lower_block(program, inputs, paths):
    if tuple(inputs) == _EMBED_INPUTS:
        # Keep the native geometry and scalar stem. The first lift and both
        # projections are an ordinary subprogram of the same checked graph.
        return lower(program, inputs, True, bindings=paths)
    # PairEmbed owns the scale, including dtype conversions and in-place
    # changes. Feed its live scalar to every reduction in place of the literal.
    program = with_neighbor_scale(program, "scale")
    # The native state exposes the individual taps. Flatten only a private
    # history feeding the latent map, preserving column order in one cat.
    flow = Dataflow(program.ops, program.returns)
    for op in program.ops:
        if op.kind == "linear_no_bias" and (cat := flow.private(op.inputs[0], "concat")):
            columns = tuple(_concat_columns(cat.name, flow))
            program = Edit(replace(cat, kind="concat_many", inputs=columns)).apply(program)
    # Only the 0e slice of an unpacked product is used by the latent map.
    return lower(program, (*inputs, "_neighbor_scale"), True, bindings=paths, prune_views=True)


def embed_channels(embed, ctx, basis, scalar):
    if torch.is_autocast_enabled(scalar.device.type) or _instrumented(
        embed.weighter, *embed.tensor_weight.modules(), *embed.pair_projection.modules()
    ):
        return None
    return _fn(embed, ctx)(embed, extra=(basis, scalar))


def execute(block, state, ctx):
    """Share the basis and keep the native boundaries for hooks and autocast."""
    if torch.is_autocast_enabled(state.equi.device.type) or _instrumented(block.weighter, *block.latent.modules()):
        return None
    extra = (ctx.cache["pair_basis"], state.equi, state.aux["env_weight"], *state.edge, ctx.cache["neighbor_scale"])
    return _fn(block, ctx)(block, extra=extra, i=ctx.receiver, n=ctx.cache["pair_centers"])
