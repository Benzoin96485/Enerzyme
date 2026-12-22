"""Bind M3GNet and MatterSim to their native embedding and interaction modules."""

from copy import deepcopy

from ..block import BlockState
from .bind import _check_paths, _fn, _instrumented, _radial_cache, _sender_indices, _template, register_stage
from .ir import check_recipe
from .lower import lower
from .optimize import plan, subprogram


def _attention(core, body):
    ops = body["ops"]
    by_name = {line[0]: line for line in ops if isinstance(line[0], str)}
    by_name["score"][-1] = by_name["distance_bias"][-1] = core.num_heads
    by_name["scaled"][-1] = (core.dim_embedding // core.num_heads) ** -0.5
    if core.ffn_dim != core.dim_embedding:
        by_name["hidden"][-1] = core.ffn_dim
    if core.dropout:
        for value, residual in (("out", "updated"), ("ffn", "residual")):
            key = f"drop_{value}"
            ops.insert(ops.index(by_name[residual]), [key, "dropout", value, core.dropout])
            by_name[residual][-1] = key
    return body


def _specialize(core):
    spec = _template("mattersim" if core.uses_graphormer_basis else "m3gnet")
    spec.update(channels=core.dim_embedding, num_rbf=core.num_rbf, cutoff=core.cutoff_sr)
    spec["triplets"].update(cutoff=core.threebody_cutoff, window_exponent=core.envelope_exponent)
    spec["triplets"]["basis"]["degrees"] = core.max_l
    edge = "C" if core.dim_edge == core.dim_embedding else core.dim_edge
    hidden = "C" if core.units == core.dim_embedding else core.units
    spec["state"]["bond"]["width"] = edge
    init, body = (spec["blocks"][key] for key in ("init", "material1"))
    if core.uses_graphormer_basis and not core.use_centrality:
        init = _template("m3gnet")["blocks"]["init"]
    for line in init["ops"] + body["ops"]:
        key, kind = line[:2]
        if kind == "gated_mlp":
            widths = [] if key == "bond_update" else [hidden] * core.n_conv_hidden
            line[-1]["widths"] = widths + (["C"] if key == "node_mlp" else [edge])
        elif key == "coeff":
            line[-1] = core.degree
        elif key in ("edge_embed", "edge_weight"):
            line[-1] = edge
    if core.dropout:
        # The bond draw precedes the node draw, after both updates.
        for name, source in (("drop_bond", "new_bond"), ("drop_node", "new_x")):
            body["ops"].append([name, "dropout", source, {"p": core.dropout, "skip_empty": True}])
        body["returns"].update(x="drop_node", bond="drop_bond")
    # Blocks are registered by family, but executed in interleaved order.
    blocks = {f"material{i+1}": body for i in range(core.num_blocks)}
    if core.uses_graphormer_basis:
        spec["radial_inputs"][0]["width"] = core.graphormer_num_basis
        if core.attention_cutoff != core.cutoff_sr:
            spec["window_cutoff"] = core.attention_cutoff
        if core.num_attn_layers:
            attention = _attention(core, spec["blocks"]["attention1"])
            blocks.update({f"attention{i+1}": attention for i in range(core.num_attn_layers)})
    names = list(blocks)
    # The bond expansion can differ from the per-degree radial channels
    # consumed by the angle basis. Both providers remain before the Core.
    if core.embed.smooth_pair:
        spec["triplets"]["basis"]["radial"] = "zonal_rbf"
        spec.setdefault("radial_inputs", []).insert(0, dict(name="zonal_rbf", width=core.degree))
        init["ops"][0][1] = "linear_no_bias"
    ops = body["ops"]
    for index, line in enumerate(ops):
        if line[0] == "neighbors":
            line[1] = core.blocks[0].triplet_atom
        if line[0] == "node_weight" and core.blocks[0].node_activation is not None:
            line[0] = "node_projection"
            ops.insert(index + 1, ["node_weight", "silu", "node_projection"])
            break
    spec["blocks"] = {"init": init, **blocks}
    spec["schedule"] = ["init", *(names[i] for i in core.schedule)]
    return spec


def bind_material(core):
    spec = _specialize(core)
    _, programs = check_recipe(spec)
    if spec["edge_convention"] != core.requires.edge_convention:
        raise ValueError("recipe and preset disagree on the edge convention")

    init_paths = {"edge_embed": "edge_embed.0", "bonds": "edge_embed.1"}
    if core.embed.centrality is not None:
        init_paths["centrality"] = "centrality.linear"
    init = programs["init"]
    _check_paths(core.embed, init_paths, f"{core.architecture} embedding")
    core.embed.fn = lower(init, init.fixed_inputs, True, bindings=init_paths)
    paths = dict(coeff="atom_to_basis", gates="atom_act", bond_update="bond_update",
                 edge_weight="edge_weight", node_weight="node_weight", edge_mlp="edge_mlp", node_mlp="node_mlp")
    if core.blocks[0].node_activation is not None:
        paths["node_projection"] = paths.pop("node_weight")
        paths["node_weight"] = "node_activation"
    if core.dropout:
        paths.update(drop_bond="dropout", drop_node="dropout")
    program, edits = plan(programs["material1"], True)
    if program.fixed_inputs != ("triplet_window", "angular"):
        raise ValueError("unexpected M3GNet triplet inputs")
    extra = ("bond", *program.fixed_inputs)
    fn = lower(program, extra, True, bindings=paths)

    # An empty triplet set still runs the bond MLP on a zero aggregate.
    # Skipping just its upstream path keeps atom_to_basis.grad absent.
    pair_extra = ("bond", "three_body")
    boundary = ("three_body",)
    pair = subprogram(program, program.returns, inputs=boundary)
    pair_paths = {op.name: paths[op.name] for op in pair.ops if op.name in paths}
    pair_fn = lower(pair, pair_extra, True, bindings=pair_paths)
    core.block_recipe = dict(preset=core.architecture, template=spec, schedule=core.schedule.copy(),
                             bound_blocks=list(range(len(core.blocks))), embedding_bindings=init_paths,
                             bindings=paths, rewrites=edits, dropout=core.dropout)
    register_stage(core, "init", "embed", "init", init.fixed_inputs, init_paths)
    for i in range(core.num_blocks):
        block = core.blocks[i]
        _check_paths(block, paths, f"{core.architecture} block {i}")
        block.fn = deepcopy(fn) if i else fn
        block.pair_fn = deepcopy(pair_fn) if i else pair_fn
        key = f"material{i + 1}"
        register_stage(core, key, f"blocks.{i}", key, extra, paths, layout="receiver")
    if "attention1" in programs:
        _bind_attention(core, programs["attention1"])
    for i in range(core.num_blocks):
        register_stage(core, f"pair{i + 1}", f"blocks.{i}", f"material{i + 1}", pair_extra, pair_paths,
                       outputs=program.returns, inputs=boundary, attr="pair_fn")


def _bind_attention(core, program):
    paths = dict(qkv="qkv", distance_bias="distance_bias", out="out", norm_attn="norm_attn",
                 hidden="ffn.0", activated="ffn.1", ffn="ffn.2", norm_ffn="norm_ffn")
    if core.dropout:
        paths.update(drop_out="dropout", drop_ffn="dropout")
    # The attention step leaves the bond state untouched.
    outputs = ("norm_ffn",)
    attention = subprogram(program, outputs)
    attention, edits = plan(attention, True)
    sources = {"recipe_gaussian": "graphormer_rbf"}
    fn = lower(attention, attention.fixed_inputs, True, bindings=paths, radial_sources=sources)
    indices = list(range(core.num_blocks, len(core.blocks)))
    for i in indices:
        block = core.blocks[i]
        _check_paths(block, paths, f"MatterSim block {i}")
        block.fn = fn if i == core.num_blocks else deepcopy(fn)
        key = f"attention{i - core.num_blocks + 1}"
        register_stage(core, key, f"blocks.{i}", key, attention.fixed_inputs, paths,
                       outputs=outputs, radial_sources=sources)
    core.block_recipe.update(attention_blocks=indices, attention_bindings=paths, radial_sources=sources)
    core.block_recipe["rewrites"].extend(edits)


def initial_features(embed, node, ctx, radial, aux):
    if _instrumented(embed.edge_embed):
        return embed.initial_features(node, ctx, radial)
    if embed.centrality is None:
        return _fn(embed, ctx)(embed, x=node, rbf=ctx.rbf)
    # The native initializer calls centrality before edge_embed. Preserve
    # that order for callbacks on the inner affine maps as well.
    if not ctx.num_edges or _instrumented(embed.centrality, embed.centrality.linear, *embed.edge_embed):
        return embed.initial_features(node, ctx, radial)
    return _fn(embed, ctx)(embed, x=node, rbf=ctx.rbf, extra=(radial,), window=aux["attention_mask"][:, None],
                           i=ctx.receiver, n=ctx.num_nodes)


def attention_step(block, state, ctx):
    # Attention skips the projections on an edgeless graph but still draws
    # dropout masks and applies both normalizations and the feed-forward net.
    if (not ctx.num_edges or "attend" in block.__dict__ or _instrumented(block.aggregate, block.ffn)):
        return block.native_step(state, ctx)
    node, = _fn(block, ctx)(block, x=state.scalar, extra=(ctx.inputs["graphormer_rbf"],),
                            window=state.aux["attention_mask"][:, None], i=ctx.receiver, j=_sender_indices(ctx),
                            n=ctx.num_nodes, radial_cache=_radial_cache(ctx))
    return state._replace(scalar=node)


def material_step(block, state, ctx):
    if not ctx.num_edges:
        return state
    outgoing, incoming, angular, envelope = state.aux["threebody"]
    common = dict(x=state.scalar, rbf=ctx.rbf, i=ctx.receiver, j=_sender_indices(ctx),
                  n=ctx.num_nodes, radial_cache=_radial_cache(ctx))
    if outgoing.numel():
        window = ctx.cached("_material_triplet_window",
                            lambda: (envelope[outgoing] * envelope[incoming]).unsqueeze(-1))
        node, edge = _fn(block, ctx)(block, extra=(state.edge, window, angular), incoming=incoming,
                                     outgoing=outgoing, ne=ctx.num_edges, **common)
    else:
        zeros = state.edge.new_zeros(ctx.num_edges, block.degree)
        node, edge = _fn(block, ctx, attr="pair_fn")(block, extra=(state.edge, zeros), **common)
    return BlockState(scalar=node, edge=edge, aux=state.aux)
