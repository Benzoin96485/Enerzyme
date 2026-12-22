"""Bind EquFlashV2 channelwise products and node updates to native weights."""

from dataclasses import replace

import torch
from torch import nn

from ...equflash.interaction_v2 import BiLinearGate, NequIPInteractionBlock, ScalarGate, SymmetricContraction
from ..equivariant.e3nn.channelwise import IrrepsEmbed
from .bind import _fn, _instrumented, _radial_cache, bind_interactions
from .irreps_templates import harmonics, lower_products, make_spec, radial
from .optimize import subprogram


def _map(ops, paths, name, source, layer, path):
    if isinstance(layer, nn.Identity):
        return source
    if isinstance(layer, IrrepsEmbed):
        if layer.irreps_in != layer.irreps_out:
            paths[name] = path
        ops.append([name, "irreps_embed", source, str(layer.irreps_out)])
    else:
        paths[name] = path
        ops.append([name, "irreps_linear", source, dict(out=str(layer.irreps_out), allow_missing=True)])
    return name


def _activation(ops, paths, layer, source, path, prefix=""):
    if isinstance(layer, ScalarGate):
        paths[prefix + "joint"] = path
        ops.append([prefix + "joint", "irreps_gate", source, dict(out=str(layer.irreps_out))])
        return prefix + "joint"
    if isinstance(layer, SymmetricContraction):
        result = _map(ops, paths, prefix + "order1", source, layer.lin, path + ".lin")
        running = source
        if layer.products:
            ops.append([prefix + "unit", "ones", source])
        for i, product in enumerate(layer.products):
            # Internal uuu weights are one learned vector shared by all nodes.
            p = f"{prefix}order{i+2}"
            paths[p] = f"{path}.products.{i}"
            ops.extend(
                [
                    [p + "_ones", "repeat_channels", prefix + "unit", product.weight_numel],
                    [p + "_coeff", "channel_scale", p + "_ones", dict(std=1.0)],
                    [
                        p,
                        "irreps_channelwise",
                        running,
                        source,
                        p + "_coeff",
                        dict(out=str(product.irreps_out), mode="uuu"),
                    ],
                    [p + "_sum", "add", result, p],
                ]
            )
            result, running = p + "_sum", p
        return result
    if not isinstance(layer, BiLinearGate):
        raise ValueError("unknown EquFlashV2 activation")
    raw, gates, left, right, act, coeff, higher, joint = (
        prefix + key for key in ("raw", "gates", "left", "right", "act", "coeff", "higher", "joint")
    )
    if layer.tp is None:
        ops.extend(
            [[raw, "irreps_unpack", source], [act, "silu", raw], [joint, "irreps_embed", act, str(layer.irreps_out)]]
        )
    else:
        paths[higher] = path + ".tp"
        ops.extend(
            [
                [
                    [raw, gates, left, right],
                    "irreps_bilinear_split",
                    source,
                    dict(out=str(layer.scalar + layer.higher), copy_major=layer.copy_major),
                ],
                [act, "silu", raw],
                [coeff, "silu", gates],
                [
                    higher,
                    "irreps_channelwise",
                    left,
                    right,
                    coeff,
                    dict(out=str(layer.scalar + layer.higher if layer.separate else layer.produced),
                         mode="uuu", min_dim=True, merge=not layer.separate),
                ],
                [joint, "irreps_pack", act, higher],
            ]
        )
    return joint


def _interaction(block, source):
    layer, ff = block.interaction, block.feedforward
    conv = layer.conv
    ops, paths = [harmonics(conv.tp.irreps_in2)], {}
    nequip = isinstance(layer, NequIPInteractionBlock)
    skip = _map(ops, paths, "skip", source, layer.skip, "interaction.skip")
    if not nequip:
        paths["norm"] = "interaction.norm"
        ops.append(["norm", "irreps_rms_norm", source])
    _map(ops, paths, "mix", source if nequip else "norm", layer.linear_in, "interaction.linear_in")
    ops.append(["src", "sender", "mix"])
    if conv.legacy:
        radial(ops, paths, conv.radial, "interaction.conv.radial")
    else:
        paths["weights"] = "interaction.conv.radial"
        ops.append(["weights", "radial_mlp", "rbf", dict(widths=conv.radial.net.hs[1:], style="e3nn")])
    paths.update(message="interaction.conv.tp", conv="interaction.conv.denominator")
    divisor = dict(value=conv.denominator.item(), trainable=conv.denominator.requires_grad, skip_empty=True)
    ops.extend(
        [
            ["message", "irreps_channelwise", "src", "sh", "weights", dict(out=str(conv.target), mode="uvu", merge=conv.legacy)],
            ["pooled", "sum_receiver", "message"],
            ["conv", "divide", "pooled", divisor],
        ]
    )
    mid = _map(ops, paths, "mid", "conv", layer.linear_mid, "interaction.linear_mid")
    if nequip:
        ops.append(["before", "add", mid, skip])
        mid = "before"
    value = _activation(ops, paths, layer.nonlinear, mid, "interaction.nonlinear")
    attr = "project" if nequip else "linear_out"
    result = _map(ops, paths, "project", value, getattr(layer, attr), "interaction." + attr)
    if not nequip:
        ops.append(["res", "add", result, skip])
        result = "res"
    if not isinstance(ff, nn.Identity):
        skip = _map(ops, paths, "ff_skip", result, ff.skip, "feedforward.skip")
        paths["ff_norm"] = "feedforward.norm"
        ops.append(["ff_norm", "irreps_rms_norm", result])
        mid = _map(ops, paths, "ff_mid", "ff_norm", ff.linear_1, "feedforward.linear_1")
        value = _activation(ops, paths, ff.nonlinear, mid, "feedforward.nonlinear", "ff_")
        _map(ops, paths, "ff_project", value, ff.linear_2, "feedforward.linear_2")
        ops.append(["result", "add", skip, "ff_project"])
        result = "result"
    return ops, paths, result


def bind(core, cutoff, name):
    blocks, slots, state, bindings, ports = {}, {}, {}, {}, {}
    source = "x"
    for i, block in enumerate(core.blocks):
        key = f"layer{i}"
        block.recipe_angular = core.irreps_filter.lmax > 0
        ops, bindings[key], result = _interaction(block, source)
        ports[key] = ((source,), (result,))
        layout = str(core.irreps_schedule[i + 1])
        source = slots.setdefault(layout, f"features{i}")
        state[source] = dict(domain="node", irreps=layout)
        blocks[key] = dict(ops=ops, returns={source: result})
    for body in blocks.values():
        for field in ("x", *state):
            body["returns"].setdefault(field, field)
    spec = make_spec(
        core,
        cutoff,
        blocks,
        channels=core.dim_embedding,
        normalize_harmonics=core.embed.sph.normalize,
        state=state,
        output_state=source,
    )
    bind_interactions(core, name, spec, ports, bindings, seed={})


def lower_block(program, inputs, paths):
    # The preset stores the per-order vector in each tensor product. Remove
    # the standalone broadcast rather than materializing an N x weights array.
    shared = {k for k, path in paths.items() if ".products." in path}
    if shared:
        ops = [replace(op, inputs=op.inputs[:2]) if op.name in shared else op for op in program.ops]
        program = subprogram(replace(program, ops=ops), program.returns, inputs=inputs)
    return lower_products(program, inputs, paths)


def step(block, state, ctx):
    if (
        not ctx.num_edges
        or torch.is_autocast_enabled(ctx.rbf.device.type)
        or _instrumented(*block.interaction.modules(), *block.feedforward.modules())
    ):
        return None
    options = {"sh": state.edge} if block.recipe_angular else {}
    if block.interaction.conv.legacy:
        options["radial_cache"] = _radial_cache(ctx)
    (value,) = _fn(block, ctx)(
        block,
        extra=(state.equi,),
        rbf=ctx.rbf,
        i=ctx.receiver,
        j=ctx.sender,
        n=ctx.num_nodes,
        **options,
    )
    return state._replace(equi=value)
