"""Expand Equiformer degree embedding, tensor products, attention and FFN."""

import operator

import torch

from ..equivariant.e3nn import sort_irreps_even_first
from ..ops import batch_size_from_counts
from .bind import _fn, _instrumented, _radial_cache, bind_interactions, drop_path
from .irreps_templates import harmonics, make_spec, radial
from .lower import lower


# The radial offset belongs to the depthwise product even in a split program.
IMPLICIT_BINDINGS = {"irreps_depthwise": ("offset",)}


def _types(tp):
    return list(dict.fromkeys(str(ir) for _, ir in tp.irreps_out))


def _scalar(layout):
    return len(layout) == 1 and str(layout[0].ir) == "0e"


def _gate(name, source, layout):
    return [name, "normalized_silu", source] if _scalar(layout) else [name, "irreps_sigmoid_gate", source, str(layout)]


def _dropout(ops, paths, source, layer, path):
    """Sample one mask value per irrep copy, shared by its magnetic components."""
    if layer is None:
        return source
    unit, copies, mask, dropped = (source + s for s in ("_unit", "_copies", "_mask", "_dropped"))
    paths[mask] = path + ".drop"
    ops.extend(
        [
            [unit, "ones", source],
            [copies, "repeat_channels", unit, layer.num_irreps],
            [mask, "dropout", copies, layer.drop_prob],
        ]
    )
    if _scalar(layer.irreps):
        ops.append([dropped, "mul", mask, source])
    else:
        if layer.num_irreps > 1:
            paths[dropped] = path + ".mul"
        ops.append([dropped, "irreps_scale", source, mask])
    return dropped


def _degree(core):
    degree = core.embed.degree
    node = str(core.irreps_node_embedding)
    paths = dict(exp="degree.exp", dw="degree.dw", proj="degree.proj")
    ops = [
        ["attr", "ones", "x"],
        harmonics(core.irreps_edge_attr),
        ["exp", "irreps_linear_rs", "attr", node],
        ["source", "sender", "exp"],
    ]
    radial(ops, paths, degree.rad, "degree.rad")
    ops.extend(
        [
            ["dw", "irreps_depthwise", "source", "sh", "weights", _types(degree.dw)],
            ["proj", "irreps_linear_rs", "dw", node],
            ["degree", "sum_receiver", "proj"],
            ["normalized", "divide", "degree", degree.scale_scatter.avg_aggregate_num**0.5],
            ["initial", "add", "x", "normalized"],
        ]
    )
    return dict(ops=ops, returns=dict(x="initial", out="out")), paths


def _messages(ops, paths, ga):
    nonlinear = ga.nonlinear_message
    sep = ga.sep_act if nonlinear else ga.sep
    path = "module.ga.sep_act" if nonlinear else "module.ga.sep"
    radial(ops, paths, sep.dtp_rad, path + ".dtp_rad")
    paths["dw"] = path + ".dtp"
    ops.append(["dw", "irreps_depthwise", "source", "sh", "weights", _types(sep.dtp)])
    if nonlinear:
        paths.update(
            sep_alpha="module.ga.sep_alpha",
            value_in=path + ".lin",
            gated=path + ".gate",
            value_dw="module.ga.sep_value.dtp",
            value="module.ga.sep_value.lin",
        )
        ops.extend(
            [
                ["sep_alpha", "irreps_linear_rs", "dw", dict(out=str(ga.sep_alpha.irreps_out), merge=False)],
                ["value_in", "irreps_linear_rs", "dw", str(sep.lin.irreps_out)],
                _gate("gated", "value_in", ga.irreps_pre_attn),
                ["value_dw", "irreps_depthwise_shared", "gated", "sh", _types(ga.sep_value.dtp)],
                ["value", "irreps_linear_rs", "value_dw", str(ga.sep_value.lin.irreps_out)],
            ]
        )
        return "value"

    # Joint projections interleave the two scalar groups within each
    # attention head. All higher-degree terms belong to the value.
    paths["combined"] = path + ".lin"
    layout = sep.lin.irreps_out
    ops.append(["combined", "irreps_linear_rs", "dw", str(layout)])
    higher = [f"higher{i}" for i in range(1, len(layout))]
    if higher:
        ops.append([["scalars", *higher], "irreps_unpack", "combined"])
    ops.append([["sep_alpha", "scalar_value"], "head_split", "scalars" if higher else "combined", ga.num_heads])
    value = "scalar_value"
    for i, part in enumerate(higher):
        key = f"value{i}"
        ops.append([key, "irreps_pack", value, part])
        value = key
    return value


def _interaction(layer):
    ga, ffn = layer.ga, layer.ffn
    if str(layer.irreps_node_attr) != "1x0e":
        raise ValueError("Equiformer degree embedding supplies one invariant node attribute")
    if ga.irreps_head != sort_irreps_even_first(ga.irreps_head).irreps.simplify() or not ga.mul_alpha_head:
        raise ValueError("Equiformer recipe requires ordered head irreps with even scalars")
    pre = str(ga.irreps_pre_attn)
    paths = dict(
        norm_1="module.norm_1",
        merge_src="module.ga.merge_src",
        merge_dst="module.ga.merge_dst",
        score="module.ga.alpha_dot",
        activated="module.ga.alpha_act",
        proj="module.ga.proj",
        norm_2="module.norm_2",
        fctp_1="module.ffn.fctp_1",
        ff_gate="module.ffn.fctp_1.gate",
        fctp_2="module.ffn.fctp_2",
    )
    ops = [
        ["attr", "ones", "x"],
        harmonics(layer.irreps_edge_attr),
        ["norm_1", "irreps_layer_norm", "x"],
        ["merge_src", "irreps_linear_rs", "norm_1", pre],
        ["merge_dst", "irreps_linear_rs", "norm_1", dict(out=pre, bias=False)],
        ["src", "sender", "merge_src"],
        ["dst", "receiver", "merge_dst"],
        ["source", "add", "src", "dst"],
    ]
    value = _messages(ops, paths, ga)
    ops.extend(
        [
            ["activated", "normalized_smooth_leaky_relu", "sep_alpha"],
            ["score", "head_score", "activated", dict(heads=ga.num_heads, init="glorot")],
            ["prob", "softmax_receiver", "score", dict(eps=1e-16, detach_max=True)],
        ]
    )
    alpha = "prob"
    if ga.alpha_dropout is not None:
        alpha = "masked"
        paths[alpha] = "module.ga.alpha_dropout"
        ops.append([alpha, "dropout", "prob", ga.alpha_dropout.p])
    product = "head_mul" if _scalar(ga.irreps_head) else "irreps_head_mul"
    ops.extend([["weighted", product, alpha, value], ["pooled", "sum_receiver", "weighted"]])
    pooled = "pooled"
    if ga.rescale_degree:
        pooled = "scaled"
        ops.extend(
            [
                ["edge_unit", "ones", "rbf"],
                ["degree", "sum_receiver", "edge_unit"],
                (
                    ["scaled", "mul", "degree", "pooled"]
                    if _scalar(ga.irreps_head)
                    else ["scaled", "irreps_scale", "pooled", "degree"]
                ),
            ]
        )
    out = str(layer.irreps_node_output)
    ops.append(["proj", "irreps_linear_rs", pooled, str(ga.proj.irreps_out)])
    projected = _dropout(ops, paths, "proj", ga.proj_drop, "module.ga.proj_drop")
    projected = drop_path(ops, paths, projected, layer.drop_path, "module.drop_path")
    ops.extend(
        [
            ["residual", "add", "x", projected],
            ["norm_2", "irreps_layer_norm", "residual"],
            ["fctp_1", "irreps_fc_rs", "norm_2", "attr", str(ffn.fctp_1.irreps_out)],
            _gate("ff_gate", "fctp_1", ffn.irreps_mlp_mid),
            ["fctp_2", "irreps_fc_rs", "ff_gate", "attr", out],
        ]
    )
    branch = _dropout(ops, paths, "fctp_2", ffn.proj_drop, "module.ffn.proj_drop")
    branch = drop_path(ops, paths, branch, layer.drop_path, "module.drop_path")
    skip = "residual"
    if layer.ffn_shortcut is not None:
        paths["shortcut"] = "module.ffn_shortcut"
        skip = "shortcut"
        ops.append(["shortcut", "irreps_fc_rs", "residual", "attr", out])
    ops.append(["features", "add", skip, branch])
    return ops, paths


def bind(core, cutoff, name):
    # Standalone programs end at the same feature boundary as
    # AttentionHead.features. Optional direct readouts stay with the preset.
    degree, seed = _degree(core)
    head = dict(output="norm")
    blocks, ports, bindings = {"degree": degree}, {}, {}
    angular = core.irreps_edge_attr.lmax > 0
    core.embed.recipe_angular = angular
    for i, block in enumerate(core.blocks):
        key = f"layer{i}"
        block.recipe_angular = angular
        ops, bindings[key] = _interaction(block.module)
        ports[key] = (("x", "attr"), ("features",))
        if i + 1 == len(core.blocks):
            ops.append(["output", "irreps_layer_norm", "features"])
            returns = dict(x="x", out=_dropout(ops, head, "output", core.head.dropout, "dropout"))
        else:
            returns = dict(x="features", out="out")
        blocks[key] = dict(ops=ops, returns=returns)
    node, feature = core.irreps_node_embedding, core.irreps_feature
    output = dict(irrep="0e", width=feature.dim) if _scalar(feature) else dict(irreps=str(feature))
    spec = make_spec(
        core,
        cutoff,
        blocks,
        channels=node.dim if _scalar(node) else core.dim_feature_out,
        embedding_inputs={} if _scalar(node) else dict(atom_embedding=dict(irreps=str(node))),
        state=dict(out=dict(domain="node", **output)),
        output_state="out",
    )
    bind_interactions(
        core,
        name,
        spec,
        ports,
        bindings,
        seed=seed,
        head=head,
        embedding_program="degree",
        embedding_ports=(("x",), ("initial",)),
    )
    core._match_training_dropout = any(
        op[1] in ("dropout", "graph_drop_path") for body in blocks.values() for op in body["ops"]
    )


def _score(flat, weight):
    return torch.einsum("bik,aik->bi", flat.unflatten(-1, weight.shape[1:]), weight)


def _emit(graph, op, inputs, values, native, owner):
    projected = op.kind in ("project_uvu", "factor_uvu")
    if op.kind == "irreps_depthwise" or (projected and op.literal["source"] == "irreps_depthwise"):
        # This binding stores the last radial bias separately. Preserve it
        # at the same site for both the original and grouped projections.
        weight = graph.call_function(operator.add, (inputs[2], native("offset")))
        if projected:
            from ..equivariant.weighted_product import weighted_product

            return graph.call_function(weighted_product, (native(op.name), *inputs[:2], weight, op.literal))
        return graph.call_method("__call__", (native(op.name), *inputs[:2], weight))
    if op.kind == "head_score":
        return graph.call_function(_score, (*inputs, native(op.name)))
    if op.name == "fctp_1" and op.kind == "irreps_fc_rs":
        # The preset nests a separate gate in this tensor product.
        return graph.call_method("forward_tp_rescale_bias", (native(op.name), *inputs))


def lower_block(program, inputs, paths):
    return lower(program, inputs, True, bindings=paths, emit_bound_op=_emit)


def step(stage, layer, ctx, edge, *inputs, batch=None):
    if torch.is_autocast_enabled(ctx.rbf.device.type) or _instrumented(*layer.modules()):
        return None
    options = {"sh": edge} if stage.recipe_angular else {}
    if getattr(layer, "drop_path", None) is not None:
        options["batch"] = batch
        options["num_graphs"] = batch_size_from_counts(ctx.inputs.get("N"))
    (value,) = _fn(stage, ctx)(
        stage,
        extra=inputs,
        rbf=ctx.rbf,
        i=ctx.receiver,
        j=ctx.sender,
        n=ctx.num_nodes,
        radial_cache=_radial_cache(ctx),
        **options,
    )
    return value
