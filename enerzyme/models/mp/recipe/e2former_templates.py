"""Build bounded atom and fragment attention from live E2Former layer dimensions."""

import math

from ...e2former.stages import FragmentGraph
from .so2_templates import _linear, _widths, s2_feed_forward


def query_key(ops, paths, name, source, projection, path):
    """Expose the invariant contraction separately from its scalar MLP."""
    p = name[0]
    layers = projection.final_linear
    ops.extend(
        [
            [p + "0", "degree_bilinear", source, projection.weight.shape[1]],
            [p + "1", "linear", p + "0", _linear(layers[0].out_features)],
            [p + "n", "layer_norm", p + "1"],
            [p + "a", "silu", p + "n"],
            [name, "linear", p + "a", _linear(layers[3].out_features)],
        ]
    )
    paths[p + "0"] = path
    for i, label in enumerate((p + "1", p + "n", p + "a", name)):
        paths[label] = f"{path}.final_linear.{i}"


def _pair(ops, paths, layer, prefix, fragment=False):
    domain = "fragment_neighbor" if fragment else "neighbor"
    index = domain + "_source"
    for label in ("target",) if fragment else ("target", "source"):
        table = getattr(layer, label + "_embedding")
        paths[label] = prefix + label + "_embedding"
        ops.append([label, "species", dict(endpoint="node", elements=table.num_embeddings, width=table.embedding_dim)])
    ops.extend(
        [
            ["dst", "neighbor_receiver", "target", index],
            ["src", "neighbor_sender", "fragment_scalar" if fragment else "source", index],
            ["pair", "concat", "links" if fragment else "neighbor_rbf", "dst"],
            ["encoded", "concat", "pair", "src"],
        ]
    )


def _seed(embed, ops, paths):
    degree = embed.degree
    paths["projection"] = "projection"
    ops.extend([["projection", "linear", "x", _linear(degree.scalar_dim)], ["stem", "sphere_seed", "projection"]])
    if degree.use_atom_edge:
        _pair(ops, paths, degree, "degree.")
    profiles = "p0"
    for i, layer in enumerate(degree.gbf_projs):
        paths[f"p{i}"] = f"degree.gbf_projs.{i}"
        ops.append([f"p{i}", "radial_mlp", "encoded" if degree.use_atom_edge else "neighbor_rbf", _widths(layer)])
        if i:
            ops.append([f"profiles{i}", "concat", profiles, f"p{i}"])
            profiles = f"profiles{i}"
    ops.extend(
        [
            ["harmonics", "neighbor_harmonics", "neighbor_vector"],
            ["weighted", "degree_gate", "harmonics", profiles],
            ["degree_sum", "sum_neighbors", "weighted", "neighbor_mask"],
            ["mean", "divide", "degree_sum", degree.avg_aggregate_num],
            ["initial", "add", "stem", "mean"],
        ]
    )


def _values(ops, paths, ga, source, domain, alpha):
    order = ga.attention_order_module
    prefix = "ga.attention_order_module."
    index, distance = domain + "_source", domain + "_distance"
    paths["profile"] = prefix + "rad_func_intputhead"
    ops.append(["profile", "radial_mlp", "encoded", _widths(order.rad_func_intputhead)])
    axial = ga.attn_type == "so2-first-order"
    ops.append(["modulated", "mul" if axial else "head_mul", alpha, "profile"])
    if ga.attn_type == "zero-order":
        paths["projected"] = prefix + "proj_zero"
        ops.append(["moment", "neighbor_value_sum", source, "modulated", index])
        return
    second = ga.attn_type == "second-order"
    paths["projected"] = prefix + ("proj_sec" if second else "proj_first")
    if second or axial:
        paths["value"] = prefix + "proj_value"
        ops.append(["value", "so3_linear", source, order.proj_value.out_features])
        source = "value"
    if second:
        ops.append(["squared", "mul", distance, distance])
        distance = "squared"
    ops.append(["coefficients", "distance_divide", "modulated", distance, 1e-8])
    if axial:
        if domain != "neighbor":
            raise ValueError("E2Former axial_product requires atom sources")
        paths["moment"] = prefix + "first_order_tp.so2_tp"
        ops.extend(
            [
                ["expanded", "axial_product", "node_position", source],
                ["source_sum", "neighbor_value_sum", "expanded", "coefficients", index],
                ["value_sum", "neighbor_value_sum", source, "coefficients", index],
                ["target_paths", "axial_product", "node_position", "value_sum"],
                ["difference", "sub", "target_paths", "source_sum"],
                ["moment", "path_mix", "difference", order.proj_first.in_features],
            ]
        )
    else:
        paths["moment"] = prefix + ("second_order_tp" if second else "first_order_tp")
        position = "node_position" if domain == "neighbor" else "fragment_position"
        width = (order.proj_sec if second else order.proj_first).in_features
        ops.append(
            [
                "moment",
                "wigner_sum",
                "node_position",
                position,
                source,
                "coefficients",
                index,
                dict(order=2 if second else 1, width=width),
            ]
        )


def _directional_score(ops, paths, ga, domain, source):
    alpha = ga.alpha_module
    index = domain + "_source"
    prefix = "ga.alpha_module."
    paths.update(
        qmap=prefix + "dot_linear",
        edge_gate=prefix + "rad_func_m0",
        m0=prefix + "fc_m0",
        head_normalized=prefix + "alpha_norm",
        response=prefix + "alpha_act",
        logits=prefix + "alpha_dot",
    )
    if source == "pooled":
        ops.append([["qmap", "kmap"], "so3_linear", "normalized", source, alpha.attn_dim])
        key = "kmap"
    else:
        ops.append(["qmap", "so3_linear", "normalized", alpha.attn_dim])
        key = "qmap"
    ops.extend(
        [
            ["dest_map", "neighbor_receiver", "qmap", index],
            ["src_map", "neighbor_sender", key, index],
            ["endpoints", "concat", "dest_map", "src_map"],
            ["sh", "neighbor_harmonics", domain + "_vector", "integral"],
            ["directional", "degree_dot", "endpoints", "sh"],
            ["edge_gate", "radial_mlp", "encoded", _widths(alpha.rad_func_m0)],
            ["weighted", "mul", "directional", "edge_gate"],
            ["m0", "linear", "weighted", _linear(alpha.fc_m0.out_features)],
            ["head_normalized", "head_norm", "m0", ga.num_attn_heads],
            ["response", "smooth_leaky_relu", "head_normalized"],
            ["logits", "head_score", "response", ga.num_attn_heads],
        ]
    )


def _qk_score(ops, paths, ga, domain, source):
    alpha = ga.alpha_module
    index = domain + "_source"
    paths.update(edge_gate="ga.alpha_module.fc_easy", logits="ga.alpha_module.alpha_act")
    query_key(ops, paths, "query", "normalized", alpha.query_linear, "ga.alpha_module.query_linear")
    query_key(ops, paths, "key", source, alpha.key_linear, "ga.alpha_module.key_linear")
    ops.extend(
        [
            ["q", "neighbor_receiver", "query", index],
            ["k", "neighbor_sender", "key", index],
            ["dot", "head_dot", "q", "k", ga.num_attn_heads],
            ["edge_gate", "radial_mlp", "encoded", _widths(alpha.fc_easy)],
            ["raw", "mul", "edge_gate", "dot"],
            ["scaled", "divide", "raw", math.sqrt(ga.attn_scalar_head)],
            ["logits", "smooth_leaky_relu", "scaled"],
        ]
    )


def _attention(layer, norm_type, fragment):
    ga = layer.ga
    if layer.proj_drop is not None:
        raise ValueError("E2Former recipe requires proj_drop=0")
    domain = "fragment_neighbor" if fragment else "neighbor"
    source = "pooled" if fragment else "normalized"
    paths = dict(normalized="norm_1", norm_2="norm_s2")
    ops = [["normalized", "sphere_norm", "s", norm_type]]
    if fragment:
        ops.extend([["pooled", "fragment_mean", "s"], ["fragment_scalar", "degree", "pooled", 0]])
    _pair(ops, paths, ga, "ga.", fragment)
    score = _qk_score if ga.tp_type == "QK_alpha" else _directional_score
    score(ops, paths, ga, domain, source)
    ops.append(["alpha", "neighbor_softmax", "logits", domain + "_mask"])
    if ga.alpha_dropout is not None:
        paths["dropped"] = "ga.alpha_dropout"
        ops.append(["dropped", "dropout", "alpha", ga.alpha_dropout.p])
    _values(ops, paths, ga, source, domain, ops[-1][0])
    ops.extend([["projected", "so3_linear", "moment", layer.scalar_dim], ["residual", "add", "s", "projected"]])
    ffn = {}
    s2_feed_forward(ops, ffn, norm_type, layer.ffn_s2.ffn)
    paths.update({k: "ffn_s2." + v for k, v in ffn.items()})
    return ops, {k: "module." + v for k, v in paths.items()}


def make_template(core, cutoff, name):
    from ...presets import default_params

    if cutoff is None:
        cutoff = default_params(name)[0]["cutoff_sr"]
    embed, width = core.embed, core.scalar_dim
    if embed.degree.degrees != tuple(range(core.lmax + 1)) or not embed.max_neighbors:
        raise ValueError("E2Former recipe requires consecutive degrees and bounded neighborhoods")
    spec = dict(
        schema=2,
        channels=core.dim_embedding,
        num_rbf=core.num_rbf,
        cutoff=cutoff,
        vectors=False,
        sphere=dict(lmax=core.lmax, mmax=core.lmax, edge_sign=1),
        neighbors=dict(max_neighbors=embed.max_neighbors),
        edge_convention=core.requires.edge_convention,
        blocks={},
        state={},
    )
    if width != core.dim_embedding:
        spec["sphere_channels"] = width
        spec["state"]["scalar_out"] = dict(domain="node", irrep="0e", width=width)
        spec["output_state"] = "scalar_out"
    graph_index = getattr(core, "_force_topology_block", None)
    if graph_index is not None:
        graph = core.blocks[graph_index]
        spec["fragments"] = dict(
            mode=graph.mode,
            center="geometric",
            min_nodes=graph.min_nodes,
            seed=graph.random_state,
            max_neighbors=graph.max_neighbors,
            exclude_self=True,
            cutoff=graph.cutoff,
        )
        spec["state"].update(
            short_saved=dict(domain="node", irrep="sphere", width=width),
            links=dict(domain="fragment_neighbor", irrep="0e", width=core.num_rbf),
        )
    seed, bindings, ports, head = {}, {}, {}, {}
    unchanged = {key: key for key in ("x", *spec["state"])}
    body = []
    _seed(embed, body, seed)
    blocks = spec["blocks"]
    blocks["seed"] = dict(ops=body, returns=dict(unchanged, s="initial"))
    for i, block in enumerate(core.blocks):
        result = unchanged.copy()
        if isinstance(block, FragmentGraph):
            key = "fragments"
            body = [
                [
                    "long_rbf",
                    "gaussian_grid",
                    "fragment_neighbor_distance",
                    dict(width=core.num_rbf, cutoff=block.cutoff),
                ],
                ["masked", "mask_neighbors", "long_rbf", "fragment_neighbor_mask"],
            ]
            bindings[key] = {"long_rbf": "radial"}
            ports[key] = (["fragment_neighbor_distance", "fragment_neighbor_mask"], ["masked"])
            result.update(s="s", short_saved="s", links="masked")
        else:
            fragment = graph_index is not None and i > graph_index
            key = f"long{i-graph_index}" if fragment else f"short{i+1}"
            body, bindings[key] = _attention(block.module, core.norm_type, fragment)
            ports[key] = (["s", "links"] if fragment else ["s"], ["updated"])
            result["s"] = "updated"
        if i == len(core.blocks) - 1:
            if graph_index is not None and core.long_layers:
                head.update(norm_short="norm_short", norm_long="norm_long", fused="fuse")
                body.extend(
                    [
                        ["norm_short", "sphere_norm", "short_saved", core.norm_type],
                        ["norm_long", "sphere_norm", result["s"], core.norm_type],
                        ["joined", "concat", "norm_short", "norm_long"],
                        ["fused", "so3_linear", "joined", width],
                    ]
                )
                result["s"] = "fused"
            else:
                head["norm"] = "norm"
                body.append(["norm", "sphere_norm", result["s"], core.norm_type])
                result["s"] = "norm"
            body.append(["out", "degree", result["s"], 0])
            result[spec.get("output_state", "x")] = "out"
        blocks[key] = dict(ops=body, returns=result)
    spec["schedule"] = list(blocks)
    return spec, seed, bindings, head, ports
