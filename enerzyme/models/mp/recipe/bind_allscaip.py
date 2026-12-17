"""Bind the BiKNN embedding and the two local orderings to the native slot schedule."""

import operator

import torch
from torch import nn

from ...allscaip.node_attention import RadialAttention
from .biknn import options_from_geometry
from .bind import _fn, _instrumented, _template, bind_interactions
from .lower import lower


_ACTIVATIONS = {nn.SiLU: "silu", nn.GELU: "gelu", nn.ReLU: "relu", nn.Tanh: "tanh"}
_SEED_INPUTS = ["slot_graph", "slot_rbf", "slot_harmonics", "slot_valid", "node_direction"]


def _embedding(seed, source):
    paths = dict(directional="node_direction_embedding", normal="node_norm", hidden="node_linear.0",
                 projection="edge_attr_linear.0", mix="edge_feature_linear.0", nodes="node_linear.1",
                 edge="edge_attr_linear.1", activated="edge_feature_linear.1")
    ops = seed["ops"]
    if hasattr(source, "tp"):
        # Only the invariant contraction sees the directional harmonics.
        paths.update(compressed="node_to_tp", angular="tp", directional="node_inv_linear",
                     projection="edge_scalar_mlp.0", edge="edge_scalar_mlp.1")
        ops[0:1] = [
            ["compressed", "linear", "x", dict(width=source.node_to_tp.out_features, init="torch", bias=0)],
            ["sources", "slot_gather", "compressed", "slot_graph"],
            ["angular", "slot_invariants", "sources", "slot_graph", source.scalar_blocks[0][0]],
            ["mean", "slot_mean", "angular", "slot_valid"],
            ["directional", "linear", "mean", dict(width="C", init="torch", bias=0)],
        ]
        next(op for op in ops if op[0] == "basis")[3] = "angular"
    for op in ops:
        if op[1] == "silu":
            op[1] = _ACTIVATIONS[type(source.get_submodule(paths[op[0]]))]
    return {key: "input_block." + path for key, path in paths.items()}


def _ffn(ops, paths, prefix, module):
    """Expand the native pointwise stack, including optional dropout after each affine."""
    path = prefix + "_ffn.ffn"
    source = "edge_norm" if prefix == "edge" else "node_ffn_norm"
    start = next(i for i, op in enumerate(ops) if op[0] == prefix + "_up")
    layers = module.ffn
    count = 0
    body = []
    children = list(layers.named_children()) if isinstance(layers, nn.Sequential) else [("", layers)]
    last = next(i for i, layer in reversed(children) if isinstance(layer, nn.Linear))
    for index, layer in children:
        if isinstance(layer, nn.Linear):
            count += 1
            tag = "down" if index == last else "up"
            line = ["linear", source, dict(width=layer.out_features, init="torch")]
        elif isinstance(layer, nn.Dropout):
            tag, line = f"dropout{count}", ["dropout", source, layer.p]
        else:
            tag, line = "activation", [_ACTIVATIONS[type(layer)], source]
        source = f"{prefix}_{tag}"
        if line[0] != "tanh":
            paths[source] = path + ("." + index if index else "")
        body.append([source, *line])
    ops[start:start + 3] = body
    ops[start + len(body)][2] = source


def _interactions(body, block, depth):
    ops = body["ops"]
    paths = dict(edge_norm="edge_ffn.ffn_norm", edge_scaled="edge_ffn.ffn_res_scale")
    for side in ("src", "dst"):
        path = "neighborhood_attention." + side + "_attn"
        paths.update({side + "_norm": path + "_norm", side + "_attention": path, side + "_scaled": path + "_res_scale"})
    _ffn(ops, paths, "edge", block.edge_ffn)
    if block.use_node_path:
        paths.update(node_norm="node_attention.node_norm", global_attention="node_attention",
                     global_scaled="node_attention.node_attn_res_scale",
                     node_ffn_norm="node_ffn.ffn_norm", node_scaled="node_ffn.ffn_res_scale")
        _ffn(ops, paths, "node", block.node_ffn)
    else:
        start = next(i for i, op in enumerate(ops) if op[0] == "node_norm")
        del ops[start:-2]
        ops[-2][2] = "node"
    for op in ops:
        if op[1] == "learned_scale":
            if block.get_parameter(paths[op[0]]).requires_grad:
                op[3] = 1.0 / depth
            else:
                op[1], op[3] = "scale", 1.0
    return paths


def bind(core, cutoff, name):
    params = core.embed.graph_params
    spec = _template(name)
    spec.update(channels=core.dim_embedding, num_rbf=core.num_rbf, cutoff=core.cutoff_sr)
    spec["biknn"] = options_from_geometry(params)
    # The optional outer Bessel basis and the internal slot smearing
    # consume different edge lists and can have different channel counts.
    if params.edge_distance_expansion_size != core.num_rbf:
        spec["biknn"]["radial_width"] = params.edge_distance_expansion_size
    seed = spec["blocks"]["seed"]
    seed_paths = _embedding(seed, core.embed.input_block)
    body = spec["blocks"]["first"]
    paths = {}
    if core.blocks:
        block = core.blocks[0]
        paths = _interactions(body, block, len(core.blocks))
        dropout = block.neighborhood_attention.src_attn.attn_dropout
        if dropout:
            spec["biknn"]["attention_dropout"] = dropout
        core._match_training_dropout = bool(dropout) or any(op[1] == "dropout" for op in body["ops"])
    else:
        seed["ops"].append([["node", "tail"], "slot_split", "masked"])
        seed["returns"]["x"] = "node"
    keys = [f"layer{i}" for i in range(len(core.blocks))]
    spec["blocks"] = {"seed": seed, **dict.fromkeys(keys, body)}
    spec["schedule"] = ["seed", *(keys[i] for i in core.schedule)]
    ports = {key: (["slots", "slot_graph"], ["joined"]) for key in keys}
    bind_interactions(core, name, spec, ports, dict.fromkeys(keys, paths), seed=seed_paths,
                      embedding_program="seed", embedding_ports=(_SEED_INPUTS, ["masked"]))
    core._joint_cuda_force_inference = True


def _attend(layer, features, graph):
    # The child adds a pre-norm and a scaled skip on top of RadialAttention.
    # Both operations are explicit in the program.
    return RadialAttention.forward(layer, features, graph)


def _emit(graph, op, layer, nodes, owner):
    if op.kind == "learned_scale":
        return graph.call_function(operator.mul, (layer, *nodes))
    if op.kind == "sinc_attention":
        return graph.call_function(_attend, (layer, *nodes))
    return None


def lower_block(program, inputs, paths):
    return lower(program, inputs, True, bindings=paths, emit_bound_module=_emit)


def embed_slots(embed, ctx, graph, node):
    if torch.is_autocast_enabled(node.device.type) or _instrumented(*embed.input_block.modules()):
        return embed.input_block(graph, node)
    values = (graph, graph.edge_distance_expansion, graph.edge_direction_expansion,
              (graph.neighbor_index[0] >= 0).unsqueeze(-1), graph.node_direction_expansion)
    result, = _fn(embed, ctx)(embed, x=node, extra=values)
    return result


def step(block, state, ctx):
    if torch.is_autocast_enabled(state.edge.device.type) or _instrumented(
        block.neighborhood_attention, block.edge_ffn, *block.edge_ffn.ffn.modules()
    ):
        return None
    if block.use_node_path and _instrumented(block.node_attention, block.node_ffn, *block.node_ffn.ffn.modules()):
        return None
    edge, = _fn(block, ctx)(block, extra=(state.edge, state.aux["graph"]))
    return edge
