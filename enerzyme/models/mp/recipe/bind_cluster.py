"""Bind spherical and Cartesian cluster programs to the live preset weights."""

import operator

import torch

from ..message.receiver_tiles import use_receiver_tiles
from ..nn.norm import density_denominator
from .bind import _fn, _instrumented, _radial_cache, bind_interactions
from .cartesian_moments import pack_rank, project_rank, unpack_rank
from .cluster_templates import make_template
from .lower import lower


def _modulate(features, weights, index):
    return weights.unflatten(-1, (-1, features.shape[-1])).index_select(1, index) * features


def _temperature(score, logit, lower, upper):
    return score * (lower + (upper - lower) * logit.sigmoid())


def _emit(graph, op, layer, nodes, owner):
    if op.kind in ("cartesian_linear", "cartesian_conditioned"):
        rank_map = graph.call_function(operator.getitem, (layer, str(op.literal["rank"])))
        return graph.call_method("__call__", (rank_map, *nodes))
    if op.kind == "cartesian_project":
        return graph.call_function(project_rank, (nodes[0], layer))
    if op.kind == "density_normalize":
        if op.name == "inverse_density":
            alpha, beta = layer, graph.call_function(getattr, (owner, "density_beta"))
        else:
            alpha, beta = (graph.call_function(getattr, (layer, key)) for key in ("alpha", "beta"))
        divisor = graph.call_function(density_denominator, (nodes[1], alpha, beta))
        return graph.call_function(operator.truediv, (nodes[0], divisor))
    # TECE owns a single transform with both directions and exposes its
    # temperature logit and signed-order index directly.
    if op.kind == "sphere_to_irreps":
        return graph.call_method("inverse", (layer, *nodes))
    if op.kind == "so2_modulate":
        return graph.call_function(_modulate, (*nodes, layer))
    if op.kind == "bounded_scale":
        return graph.call_function(_temperature, (*nodes, layer, op.literal["lower"], op.literal["upper"]))
    return None


def lower_block(program, inputs, paths):
    # Rank maps live in a ModuleDict whose keys are strings, unlike numeric
    # indices into the native layer and correlation ModuleLists.
    by_rank = {op.name for op in program.ops if op.kind in ("cartesian_linear", "cartesian_conditioned")}
    if by_rank:
        paths = {k: v.rpartition(".")[0] if k in by_rank else v for k, v in paths.items()}
    if any(op.kind == "scalar_tp_sum" for op in program.ops):
        # The specialized scalar product has no learned weights of its own.
        paths = {k: v for k, v in paths.items() if k != "messages"}
    return lower(program, inputs, True, bindings=paths, functional_activations=True, emit_bound_module=_emit)


def bind(core, cutoff, name):
    spec, seed, ports, paths = make_template(core, cutoff, name)

    def prepare(block, program, local):
        # A strict rank filter can leave only the skip and zero-padded terms
        # in the scalar readout layer. Such a graph has no edge placeholders.
        block._uses_edges = any(op.kind == "sum_receiver" for op in program.ops)
        return block

    cartesian = getattr(core, "tensor_basis", None) == "cartesian"
    bind_interactions(core, name, spec, ports, paths, seed=seed, prepare=prepare if cartesian else None)
    # Both native and bound interactions use a unit factor without an
    # upstream cutoff. The standalone recipe builds its own polynomial.
    core.block_recipe["missing_window"] = "ones"


def cartesian_step(block, state, ctx):
    """Share the precomputed harmonic tower across all interaction layers."""
    if torch.is_autocast_enabled(ctx.rbf.device.type):
        return None
    if any(_instrumented(*child.modules()) for child in block.children() if child is not block.fn):
        return None
    aux = state.aux
    features = tuple(pack_rank(state.equi[rank]) for rank in block.linear_up.ls)
    attrs = aux["edge_attrs"]
    axes = tuple(pack_rank(attrs[rank].unsqueeze(1)) for rank in range(len(attrs)))
    options = {}
    if block._uses_edges:
        edges = aux["edge_index"]
        window = aux["cutoff"]
        if window is None:
            window = ctx.rbf.new_ones((ctx.num_edges, 1))
        options = dict(j=edges[0], i=edges[1], n=ctx.num_nodes, window=window)
    values = _fn(block, ctx)(block, extra=(*features, aux["node_attrs"], state.edge, *axes), **options)
    return state.with_equi({r: unpack_rank(x, r) for r, x in zip(block.product.ls_out, values)})


def cluster_step(block, state, ctx, *, local):
    """Keep native control flow for empty edges, user hooks and streamed MD."""
    if not ctx.num_edges or torch.is_autocast_enabled(ctx.rbf.device.type):
        return None
    if any(_instrumented(*module.modules()) for module in (block.interaction, block.product, block.edge_update)):
        return None
    aux = state.aux
    options = {}
    if local:
        layer = block.interaction.rejector
        if not torch.compiler.is_compiling() and use_receiver_tiles(layer, ctx.rbf):
            return None
        attrs, edges = state.scalar, aux["edge"]
        options = dict(wigner=aux["rotation"], inverse=aux["inverse"])
        if layer.use_graph_softmax:
            options["rbf"] = ctx.rbf
            options["radial_cache"] = _radial_cache(ctx)
    else:
        if not torch.compiler.is_compiling() and block.interaction._edge_tile_size(state.equi, ctx.num_edges):
            return None
        attrs, edges = aux["node_attrs"], aux["edge_index"]
        options["sh"] = aux["edge_attrs"]
    window = aux["cutoff"]
    if window is None:
        window = ctx.rbf.new_ones((ctx.num_edges, 1))
    (features,) = _fn(block, ctx)(
        block, extra=(state.equi, attrs, state.edge), j=edges[0], i=edges[1], n=ctx.num_nodes, window=window, **options
    )
    return state.with_equi(features)
