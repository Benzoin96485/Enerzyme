"""Export scalar, Cartesian vector and polynomial attention with native parameter paths."""

from copy import deepcopy

from .bind import _template


def _norm(norm):
    return dict(mode=norm.norm_type, trainable=norm.trainable)


def _embedding(embed, angular):
    ops, paths, state = [], {}, {}
    x = "x"
    neighbor = embed.neighborhood
    if neighbor is not None:
        paths.update(
            species_j="neighborhood.species.embedding",
            distance_proj="neighborhood.distance_proj",
            combine="neighborhood.combine",
        )
        table = neighbor.species.embedding
        ops.extend(
            [
                [
                    "species_j",
                    "species",
                    dict(endpoint="sender", elements=table.num_embeddings, width="C", init="normal"),
                ],
                ["distance_proj", "linear", "rbf", "C"],
                ["filter", "mul", "distance_proj", "window"],
                ["message", "mul", "filter", "species_j"],
                ["neighbors", "sum_other_receiver", "message"],
                ["mixed", "concat", "x", "neighbors"],
                ["combine", "linear", "mixed", "C"],
            ]
        )
        x = "combine"
    returns = {"x": x, angular: "atom_vector_embedding"}
    if embed.edge_embedding is not None:
        paths["edge_proj"] = "edge_embedding.edge_proj"
        ops.extend(
            [
                ["left", "receiver", x],
                ["right", "sender", x],
                ["pair", "add", "left", "right"],
                ["edge_proj", "linear", "rbf", "C"],
                ["initial", "mul", "pair", "edge_proj"],
            ]
        )
        state["edge"] = dict(domain="edge", irrep="0e", width="C")
        returns["edge"] = "initial"
    if angular == "angular":
        state["angular"] = dict(domain="node", irrep="polynomial:2", width="C")
        state["axis"] = dict(domain="edge", irrep="polynomial:2", width=1)
        ops.append(["harmonics", "polynomial_harmonics", "direction", 2])
        returns["axis"] = "harmonics"
    return dict(ops=ops, returns=returns), state, paths


def _messages(ops, layer, vector, axis, *, radial):
    """Generate optional distance filters and share the two attention reductions."""
    heads = layer.num_heads
    basis = "rbf" if radial else "edge"
    value_width = "3C" if radial else "C"
    ops.extend(
        [
            ["q_proj", "linear", "layernorm", "C"],
            ["k_proj", "linear", "layernorm", "C"],
            ["v_proj", "linear", "layernorm", value_width],
            ["query", "receiver", "q_proj"],
            ["key", "sender", "k_proj"],
            ["value", "sender", "v_proj"],
        ]
    )
    if layer.dk_proj is not None:
        ops.extend(
            [
                ["dk_proj", "linear", basis, "C"],
                ["key_filter", "silu", "dk_proj"],
                ["pair", "mul", "query", "key"],
                ["logits", "head_dot", "pair", "key_filter", heads],
            ]
        )
    else:
        ops.append(["logits", "head_dot", "query", "key", heads])
    score = "logits"
    enhancer = getattr(layer, "attention_enhancer", "none")
    if enhancer != "none":
        ops.extend([["attention_source", "sender", vector], ["alignment", "dot", "attention_source", axis]])
        if enhancer == "max":
            ops.extend(
                [
                    ["maximum", "channel_max", "alignment"],
                    ["ones", "ones_like", score],
                    ["bias", "mul", "maximum", "ones"],
                ]
            )
            extra = "bias"
        else:
            ops.append(["vec_edge_proj", "linear", "alignment", heads])
            extra = "vec_edge_proj"
        ops.append(["enhanced", "add", score, extra])
        score = "enhanced"
    ops.append(["weight", "silu", score])
    value, alpha = "value", "weight"
    if radial and layer.vector_cutoff:
        ops.append(["windowed", "mul", value, "window"])
        value = "windowed"
    else:
        ops.append(["alpha", "mul", alpha, "window"])
        alpha = "alpha"
    if layer.dv_proj is not None:
        ops.extend(
            [
                ["dv_proj", "linear", basis, value_width],
                ["value_filter", "silu", "dv_proj"],
                ["filtered", "mul", value, "value_filter"],
            ]
        )
        value = "filtered"
    if radial:
        ops.append([["content", "gate", "coeff"], "head_split", value, heads])
        value = "content"
    ops.extend([["message", "head_mul", alpha, value], ["aggregated", "sum_receiver", "message"]])
    if not radial:
        ops.extend(
            [["s_proj", "linear", "message", "2C"], ["gates", "silu", "s_proj"], [["gate", "coeff"], "split", "gates"]]
        )
    ops.extend(
        [
            ["source", "sender", vector],
            ["carried", "mul", "gate", "source"],
            ["injected", "mul", "coeff", axis],
            ["vector_msg", "add", "injected", "carried"],
            ["transported", "sum_receiver", "vector_msg"],
        ]
    )


def _vertex(ops, vector, axis):
    # Both angle projections sample the receiver. A dihedral samples both endpoints.
    ops.extend(
        [
            ["t_src_proj", "linear_no_bias", vector, "C"],
            ["t_trg_proj", "linear_no_bias", vector, "C"],
            ["angle_src", "receiver", "t_src_proj"],
            ["angle_dst", "receiver", "t_trg_proj"],
            ["angle", "rejection_inner", "angle_dst", "angle_src", axis],
        ]
    )


def _edge_update(ops, vector, axis, vertex):
    ops.extend(
        [
            ["w_src_proj", "linear_no_bias", vector, "C"],
            ["w_trg_proj", "linear_no_bias", vector, "C"],
            ["src", "sender", "w_src_proj"],
            ["dst", "receiver", "w_trg_proj"],
            ["dihedral", "rejection_inner", "dst", "src", axis],
            ["f_proj", "linear", "edge", "2C" if vertex else "C"],
            ["filter", "silu", "f_proj"],
        ]
    )
    if vertex:
        _vertex(ops, vector, axis)
        ops.extend(
            [
                [["first", "second"], "split", "filter"],
                ["dihedral_term", "mul", "first", "dihedral"],
                ["angle_term", "mul", "second", "angle"],
                ["de", "add", "dihedral_term", "angle_term"],
            ]
        )
    else:
        ops.append(["de", "mul", "filter", "dihedral"])
    ops.append(["edge_out", "add", "edge", "de"])


def _interaction(layer, angular, radial, body):
    ops = [["layernorm", "layer_norm", "x"]]
    vector, axis = angular, "direction" if angular == "v" else "axis"
    if hasattr(layer, "vec_layernorm"):
        ops.append(["vec_layernorm", "vector_norm", angular, _norm(layer.vec_layernorm)])
        vector = "vec_layernorm"
    _messages(ops, layer, vector, axis, radial=radial)
    vertex = getattr(layer, "vertex_type", "none")
    parts = ["scale", "factor", "angle_scale", "shift"] if vertex == "node" else ["scale", "factor", "shift"]
    ops.extend(
        [
            ["vec_proj", "linear_no_bias", vector, "3C"],
            [["vec1", "vec2", "vec3"], "split", "vec_proj"],
            ["inner", "dot", "vec1", "vec2"],
            ["o_proj", "linear", "aggregated", f"{len(parts)}C"],
            [parts, "split", "o_proj"],
            ["scaled", "mul", "scale", "vec3"],
        ]
    )
    if hasattr(layer, "group_cg"):
        ops.extend(
            [
                ["group_cg", "group_sparse_cg", "transported", "scaled", layer.num_groups],
                ["shuffled", "roll_channels", "group_cg", layer.group_cg.offset],
                ["dv", "add", "shuffled", "transported"],
            ]
        )
    else:
        ops.append(["dv", "add", "scaled", "transported"])
    out = angular + "_out"
    ops.append([out, "add", angular, "dv"])
    if body is not None:
        # The ordered QuinNet body terms are independent of widths and depth.
        ops.extend(deepcopy(body))
    else:
        ops.append(["dot_term", "mul", "inner", "factor"])
        term = "dot_term"
        if vertex == "node":
            _vertex(ops, vector, axis)
            ops.extend(
                [
                    ["angles", "sum_receiver", "angle"],
                    ["angle_term", "mul", "angles", "angle_scale"],
                    ["combined", "add", term, "angle_term"],
                ]
            )
            term = "combined"
        ops.extend([["dx", "add", term, "shift"], ["x_out", "add", "x", "dx"]])
    returns = {"x": "x_out", angular: out}
    if not radial:
        returns["edge"] = "edge"
        if not layer.last_layer:
            if body is None:
                _edge_update(ops, vector, axis, vertex == "edge")
            else:
                ops.extend(
                    [
                        ["torsion_and_cross", "add", "torsion_edge", "five_iii_edge"],
                        ["de", "add", "torsion_and_cross", "five_ii_edge"],
                        ["edge_out", "add", "edge", "de"],
                    ]
                )
            returns["edge"] = "edge_out"
    if axis == "axis":
        returns["axis"] = "axis"
    paths = {name: f"module.{name}" for name, _ in layer.named_children()}
    if body is not None:
        paths["ratio"] = "module.ratio"
    ports = [key for key in returns if key not in ("x", "v")]
    outputs = ["x_out", out] + (["edge_out"] if returns.get("edge") == "edge_out" else [])
    return dict(ops=ops, returns=returns), paths, (ports, outputs)


def make_template(core, name):
    embed = core.embed
    angular = "v" if embed.lmax == 1 else "angular"
    seed, state, embedding = _embedding(embed, angular)
    packed = angular == "angular"
    layout = dict(irrep="polynomial:2", width="C") if packed else "C"
    blocks = {"embed": seed}
    spec = dict(
        schema=2,
        channels=embed.dim_embedding,
        num_rbf=embed.num_rbf,
        cutoff=embed.cutoff_sr,
        edge_convention="receiver_i",
        vectors=not packed,
        window_input="cutoff_values_sr",
        embedding_inputs=dict(atom_vector_embedding=layout),
        state=state,
        blocks=blocks,
    )
    if packed:
        spec["output_features"] = dict(atom_vector_feature=angular)
    body = None
    if name == "quinnet":
        body = _template(name)["blocks"]["layer1"]["ops"][1]["sequence"]
    bindings, ports, head = {}, {}, {}
    for i, block in enumerate(core.blocks[: core.num_layers]):
        key = f"layer{i}"
        blocks[key], bindings[key], ports[key] = _interaction(block.module, angular, name == "et", body)
    spec["schedule"] = list(blocks)
    if name in ("visnet_pima", "visnet_lsrm"):
        from .vector_long import extend

        extend(core, name, spec, ports, bindings, head)
    else:
        last = blocks[spec["schedule"][-1]]
        returns = last["returns"]
        head["out_norm"] = "out_norm"
        last["ops"].append(["out_norm", "layer_norm", returns["x"]])
        returns["x"] = "out_norm"
        norm = core.head.vec_out_norm
        if norm is not None:
            head["vec_out_norm"] = "vec_out_norm"
            last["ops"].append(["vec_out_norm", "vector_norm", returns[angular], _norm(norm)])
            returns[angular] = "vec_out_norm"
    return spec, embedding, bindings, head, ports
