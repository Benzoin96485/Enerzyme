"""Presets that exchange messages between adjacent directed edges."""

from __future__ import annotations

from typing import Literal, Optional

import torch
from torch import nn

from ..dimenet.basis import SphericalFourierBesselBasis
from ..dimenet.defaults import _SWISH
from ..dimenet.grouped import grouped_geometry, grouped_md_enabled, plain_module
from ..dimenet.interaction import (
    DimeNetAtomReadout, DimeNetEmbeddingBlock, DimeNetInteractionBlock,
    DimeNetPPAtomReadout, DimeNetPPInteractionBlock,
)
from ..dimenet.triplets import triplet_angles
from ..mp.nn.guards import can_inline, has_hooks
from ..mp.nn.mlp import DenseLayer
from ..mp.block import Block, BlockState
from ..mp.core import ComposableCore, Embed
from ..mp.graph import GraphRequires, TripletRequest
from ..mp.head import FeatureHead, Head
from ..mp.radial_stack import build_radial_stack, path_force_options, register_path_radial
from ..m3gnet.message import MaterialBlock, MaterialEmbed, build_material_stack
from ..mattersim.attention import CentralityEncoding, GraphormerMessage
from ..mp.nn.activation import ACTIVATION_KEY_TYPE, ACTIVATION_PARAM_TYPE


def _use_program(module):
    return not has_hooks(module) if torch.compiler.is_compiling() else can_inline(module)


def _explicit_triplets(ctx, basis):
    incoming, outgoing = ctx.triplets("path", exclude_backtracking=True)
    angles = triplet_angles(ctx.vec, incoming, outgoing)
    return basis(ctx.dist, angles, incoming, radial=ctx.inputs["triplet_rbf"]), incoming, outgoing


def _radial_layer(owner, module):
    """The first bias-free, unactivated map on ctx.rbf, before any triplet gather."""
    if type(owner) not in (TripletMessage, DimeNetHead) or not can_inline(owner):
        return None
    if type(module) is DimeNetPPInteractionBlock:
        layer = module.dense_rbf1
    elif type(module) in (DimeNetInteractionBlock, DimeNetAtomReadout, DimeNetPPAtomReadout):
        layer = module.dense_rbf
    else:
        return None
    if (type(layer) is DenseLayer and layer.bias is None and layer.activation_fn is None
            and layer.shallow_ensemble_size == 1 and can_inline(module) and can_inline(layer)):
        return layer
    return None


def _projection_args(ctx, owner, module):
    # Keep the original signatures for hooks and user-supplied modules.
    if not torch.compiler.is_compiling() and "_projection_group" in ctx.cache:
        layer = _radial_layer(owner, module)
        if layer is not None:
            projected = ctx.cache.get(("radial_projection", layer))
            if projected is not None:
                return {"projected_rbf": projected}
    return {}


class DimeNetEmbed(Embed):
    input_fields = ("atom_embedding",)

    def __init__(self, basis, embedding):
        super().__init__()
        # The pre-Core radial provider owns the tables and their checkpoint keys.
        object.__setattr__(self, "basis", basis)
        self.embedding = embedding

    def forward(self, inputs, ctx):
        if (not self.training and grouped_md_enabled(ctx) and plain_module(self)
                and type(self.basis) is SphericalFourierBesselBasis and plain_module(self.basis)):
            aux = {"grouped": grouped_geometry(ctx, self.basis), "basis": self.basis}
        else:
            aux = {"triplets": _explicit_triplets(ctx, self.basis)}
        if hasattr(self, "fn") and _use_program(self.embedding):
            from ..mp.recipe.bind import _fn

            edge, = _fn(self, ctx)(self, x=inputs["atom_embedding"], rbf=ctx.rbf, i=ctx.receiver, j=ctx.sender)
        else:
            edge = self.embedding(inputs["atom_embedding"], ctx.rbf, ctx.receiver, ctx.sender)
        return BlockState(edge=edge, aux=aux)


class TripletMessage(Block):
    """Update each directed edge from its incoming triplet messages."""

    def __init__(self, interaction):
        super().__init__()
        self.interaction = interaction

    def radial_projection(self):
        return _radial_layer(self, self.interaction)

    def forward(self, state, ctx):
        if hasattr(self, "fn") and "triplets" in state.aux:
            from ..mp.recipe.bind_path import path_update

            edge = path_update(self, state, ctx)
            if edge is not None:
                return BlockState(edge=edge, aux=state.aux)
        extra = _projection_args(ctx, self, self.interaction)
        if "grouped" in state.aux and self._plain_projections():
            edge = self.interaction(state.edge, ctx.rbf, grouped=state.aux["grouped"], **extra)
        else:
            triplets = state.aux.get("triplets")
            if triplets is None:
                triplets = ctx.cached("dimenet_explicit_triplets", lambda: _explicit_triplets(ctx, state.aux["basis"]))
            edge = self.interaction(state.edge, ctx.rbf, *triplets, **extra)
        return BlockState(edge=edge, aux=state.aux)

    def _plain_projections(self):
        interaction = self.interaction
        if type(interaction) is DimeNetInteractionBlock:
            layers = (interaction.dense_sbf,)
        elif type(interaction) is DimeNetPPInteractionBlock:
            layers = (interaction.dense_sbf1, interaction.dense_sbf2)
        else:
            return False
        return plain_module(interaction) and all(
            type(layer) is DenseLayer and layer.bias is None and layer.activation_fn is None
            and layer.shallow_ensemble_size == 1 and plain_module(layer) for layer in layers
        )


class DimeNetHead(Head):
    def __init__(self, readouts, output_mode):
        super().__init__()
        self.readouts = nn.ModuleList(readouts)
        self.needs_taps = output_mode != "last"

    def radial_projections(self):
        active = self.readouts if self.needs_taps else (self.readouts[-1],)
        for readout in active:
            layer = _radial_layer(self, readout)
            if layer is not None:
                yield layer

    def _read(self, readout, state, ctx):
        if hasattr(readout, "fn") and _use_program(readout) and ctx.num_edges:
            from ..mp.recipe.bind import _fn, _radial_cache

            atom, = _fn(readout, ctx)(
                readout, rbf=ctx.rbf, extra=(state.edge,), i=ctx.receiver, n=ctx.num_nodes, radial_cache=_radial_cache(ctx)
            )
            return atom
        return readout(state.edge, ctx.rbf, ctx.receiver, ctx.num_nodes, **_projection_args(ctx, self, readout))

    def project_tap(self, state, ctx, index):
        # Keep one node feature per layer. Interleaving the RBF gates with
        # interactions also matches the gradient accumulation order in YAML.
        return BlockState(scalar=self._read(self.readouts[index], state, ctx))

    def forward(self, state, ctx, taps, inputs):
        if self.needs_taps:
            features = [tap.scalar if tap.edge is None else self._read(readout, tap, ctx)
                        for readout, tap in zip(self.readouts, taps)]
            return {"atom_feature": torch.stack(features, dim=-1)}
        return {"atom_feature": self._read(self.readouts[-1], state, ctx)}


def _dimenet(dim_embedding, num_rbf, cutoff_sr, num_blocks, num_spherical, num_before_skip,
             num_after_skip, envelope_exponent, activation_fn, activation_params, output_mode,
             interaction, readout, width, interaction_params, architecture):
    if num_spherical < 1 or num_blocks < 1:
        raise ValueError("num_spherical and num_blocks must be >= 1")
    activation_params = dict(activation_params or _SWISH)
    if activation_fn == "silu" and activation_params == _SWISH:
        activation_params = {"inplace": False}
    for key in ("initial_alpha", "initial_beta"):
        if key in activation_params:
            activation_params[key] = float(activation_params[key])
    basis = SphericalFourierBesselBasis(num_spherical, num_rbf, cutoff_sr, envelope_exponent)
    embed = DimeNetEmbed(basis, DimeNetEmbeddingBlock(dim_embedding, num_rbf, activation_fn, activation_params))
    blocks = [TripletMessage(interaction(
        dim_embedding=dim_embedding, num_rbf=num_rbf, num_sbf=basis.out_dim,
        num_before_skip=num_before_skip, num_after_skip=num_after_skip,
        activation_fn=activation_fn, activation_params=activation_params, **interaction_params,
    )) for _ in range(num_blocks)]
    head = DimeNetHead([readout() for _ in range(num_blocks + 1)], output_mode)
    core = ComposableCore(
        embed, blocks, head, GraphRequires(
            optional_cutoff_values=False, fields=("triplet_rbf",),
            topology=(TripletRequest("path", exclude_backtracking=True, defer=True),),
        ),
        builder=build_radial_stack,
        positional_fields=("atom_embedding", "rbf", "Dij_sr", "vij_sr", "idx_i_sr", "idx_j_sr"),
        architecture=architecture, output_mode=output_mode, num_output_blocks=num_blocks + 1,
        dim_feature_out=width, feature_irreps=f"{width}x0e", dim_embedding=dim_embedding,
        num_rbf=num_rbf, cutoff_sr=cutoff_sr, num_blocks=num_blocks, num_spherical=num_spherical,
        _path_activation=(activation_fn, activation_params),
        **path_force_options(bilinear=interaction is DimeNetInteractionBlock),
        **interaction_params,
    )
    return register_path_radial(core, basis, "embed.basis")


def dimenet(dim_embedding: int, num_rbf: int, cutoff_sr: float, num_blocks: int = 6,
            num_bilinear: int = 8, num_spherical: int = 7, num_before_skip: int = 1,
            num_after_skip: int = 2, envelope_exponent: int = 5,
            activation_fn: ACTIVATION_KEY_TYPE = "swish",
            activation_params: Optional[ACTIVATION_PARAM_TYPE] = None,
            output_mode: Literal["feature", "last"] = "feature") -> ComposableCore:
    return _dimenet(
        dim_embedding, num_rbf, cutoff_sr, num_blocks, num_spherical, num_before_skip,
        num_after_skip, envelope_exponent, activation_fn, activation_params, output_mode,
        DimeNetInteractionBlock, lambda: DimeNetAtomReadout(num_rbf, dim_embedding),
        dim_embedding, {"num_bilinear": num_bilinear}, "dimenet",
    )


def dimenetpp(dim_embedding: int, num_rbf: int, cutoff_sr: float, num_blocks: int = 4,
              out_emb_size: int = 256, int_emb_size: int = 64, basis_emb_size: int = 8,
              num_spherical: int = 7, num_before_skip: int = 1, num_after_skip: int = 2,
              envelope_exponent: int = 5, activation_fn: ACTIVATION_KEY_TYPE = "swish",
              activation_params: Optional[ACTIVATION_PARAM_TYPE] = None,
              output_mode: Literal["feature", "last"] = "feature") -> ComposableCore:
    if min(out_emb_size, int_emb_size, basis_emb_size) < 1:
        raise ValueError("embedding sizes must be >= 1")
    core = _dimenet(
        dim_embedding, num_rbf, cutoff_sr, num_blocks, num_spherical, num_before_skip,
        num_after_skip, envelope_exponent, activation_fn, activation_params, output_mode,
        DimeNetPPInteractionBlock, lambda: DimeNetPPAtomReadout(num_rbf, dim_embedding, out_emb_size),
        out_emb_size, {"int_emb_size": int_emb_size, "basis_emb_size": basis_emb_size}, "dimenet++",
    )
    core.out_emb_size = out_emb_size
    return core


def m3gnet(
    dim_embedding: int,
    num_rbf: int,
    cutoff_sr: float,
    max_l: int = 3,
    num_blocks: int = 3,
    threebody_cutoff: float = 4.0,
    units: Optional[int] = None,
    n_conv_hidden: int = 2,
    dim_edge_embedding: Optional[int] = None,
    dropout: float = 0.0,
    envelope_exponent: int = 3,
    smooth_pair: bool = False,
    triplet_atom: str = "sender",
) -> ComposableCore:
    if int(dim_embedding) < 1:
        raise ValueError(f"dim_embedding must be >= 1, got {dim_embedding}")
    if int(num_rbf) < 1 or int(num_rbf) > 64:
        raise ValueError(f"num_rbf must lie in 1..64, got {num_rbf}")
    if int(max_l) < 1:
        raise ValueError(f"max_l must be >= 1, got {max_l}")
    if int(num_blocks) < 1:
        raise ValueError(f"num_blocks must be >= 1, got {num_blocks}")
    if float(cutoff_sr) <= 0:
        raise ValueError(f"cutoff_sr must be positive, got {cutoff_sr}")
    if float(threebody_cutoff) <= 0:
        raise ValueError(
            f"threebody_cutoff must be positive, got {threebody_cutoff}"
        )
    if float(threebody_cutoff) > float(cutoff_sr) + 1e-6:
        raise ValueError(
            "threebody_cutoff "
            f"({threebody_cutoff}) cannot exceed cutoff_sr ({cutoff_sr}): "
            "edges outside the neighbor list are not available"
        )
    if int(n_conv_hidden) < 0:
        raise ValueError(f"n_conv_hidden must be >= 0, got {n_conv_hidden}")
    if float(dropout) < 0 or float(dropout) >= 1:
        raise ValueError(f"dropout must lie in [0, 1), got {dropout}")
    if int(envelope_exponent) < 1:
        raise ValueError(
            f"envelope_exponent must be >= 1, got {envelope_exponent}"
        )
    dim_edge = int(dim_embedding if dim_edge_embedding is None else dim_edge_embedding)
    units = int(dim_embedding if units is None else units)
    if dim_edge < 1 or units < 1:
        raise ValueError("units and dim_edge_embedding must be >= 1")
    degree = max_l * num_rbf
    embed = MaterialEmbed(max_l, num_rbf, dim_edge, threebody_cutoff, envelope_exponent, smooth_pair=smooth_pair)
    blocks = [MaterialBlock(degree, dim_embedding, dim_edge, units, n_conv_hidden, dropout,
                            pair_width=embed.degree, triplet_atom=triplet_atom, activate_node_weight=smooth_pair)
              for _ in range(num_blocks)]
    return ComposableCore(
        embed, blocks, FeatureHead(), GraphRequires(optional_cutoff_values=False,
            topology=(TripletRequest("receiver", cutoff=threebody_cutoff),)),
        builder=build_material_stack, architecture="m3gnet",
        _joint_cpu_force_inference=True, _joint_cuda_force_inference=True,
        _match_training_dropout=bool(dropout),
        positional_fields=("atom_embedding", "rbf", "Dij_sr", "vij_sr", "idx_i_sr", "idx_j_sr")
                          + (("recipe_zonal_rbf",) if smooth_pair else ()),
        dim_embedding=dim_embedding, dim_feature_out=dim_embedding, feature_irreps=f"{dim_embedding}x0e",
        units=units, readout_hidden_width=units, num_blocks=num_blocks, num_rbf=num_rbf, max_l=max_l,
        degree=degree, cutoff_sr=cutoff_sr, threebody_cutoff=threebody_cutoff, dim_edge=dim_edge,
        dropout=dropout, n_conv_hidden=n_conv_hidden, envelope_exponent=envelope_exponent,
        uses_graphormer_basis=False,
    )


def mattersim(
    dim_embedding: int,
    num_rbf: int,
    cutoff_sr: float,
    max_l: int = 3,
    num_blocks: int = 3,
    threebody_cutoff: float = 4.0,
    units: Optional[int] = None,
    n_conv_hidden: int = 2,
    dim_edge_embedding: Optional[int] = None,
    dropout: float = 0.0,
    envelope_exponent: int = 3,
    num_attn_layers: Optional[int] = None,
    num_heads: int = 4,
    graphormer_num_basis: int = 16,
    attention_cutoff: Optional[float] = None,
    ffn_dim: Optional[int] = None,
    use_centrality: bool = True,
    smooth_pair: bool = False,
    triplet_atom: str = "sender",
) -> ComposableCore:
    if num_attn_layers is None:
        num_attn_layers = num_blocks
    if int(num_attn_layers) < 0:
        raise ValueError(
            f"num_attn_layers must be >= 0, got {num_attn_layers}"
        )
    if int(num_heads) < 1:
        raise ValueError(f"num_heads must be >= 1, got {num_heads}")
    if dim_embedding % int(num_heads) != 0:
        raise ValueError(
            f"dim_embedding ({dim_embedding}) must be divisible by "
            f"num_heads ({num_heads})"
        )
    if int(graphormer_num_basis) < 2:
        raise ValueError(
            "graphormer_num_basis must be >= 2, "
            f"got {graphormer_num_basis}"
        )
    resolved_cutoff = (
        cutoff_sr if attention_cutoff is None else float(attention_cutoff)
    )
    if resolved_cutoff <= 0:
        raise ValueError(
            f"attention_cutoff must be positive, got {resolved_cutoff}"
        )
    if resolved_cutoff > cutoff_sr + 1e-6:
        raise ValueError(
            "attention_cutoff "
            f"({resolved_cutoff}) cannot exceed cutoff_sr ({cutoff_sr}): "
            "edges outside the neighbor list are not available"
        )
    resolved_ffn = dim_embedding if ffn_dim is None else int(ffn_dim)
    if resolved_ffn < 1:
        raise ValueError(f"ffn_dim must be >= 1, got {ffn_dim}")
    core = m3gnet(dim_embedding, num_rbf, cutoff_sr, max_l, num_blocks, threebody_cutoff,
                  units, n_conv_hidden, dim_edge_embedding, dropout, envelope_exponent,
                  smooth_pair=smooth_pair, triplet_atom=triplet_atom)
    core.architecture = "mattersim"
    core.num_attn_layers = int(num_attn_layers)
    core.num_heads = int(num_heads)
    core.graphormer_num_basis = int(graphormer_num_basis)
    core.attention_cutoff = resolved_cutoff
    core.ffn_dim = resolved_ffn
    core.use_centrality = bool(use_centrality)
    core.uses_graphormer_basis = core.use_centrality or num_attn_layers > 0
    core.positional_fields += ("graphormer_rbf",)
    if core.uses_graphormer_basis:
        core._input_fields.add("graphormer_rbf")
        core._relevant_fields.add("graphormer_rbf")
        core._name_mapping["graphormer_rbf"] = "graphormer_rbf"
        core.embed.attention_width = graphormer_num_basis
        core.embed.attention_cutoff = resolved_cutoff
        if use_centrality:
            core.embed.centrality = CentralityEncoding(graphormer_num_basis, dim_embedding)
            core._affine_sum_paths = ("embed.centrality.linear",)
    for _ in range(num_attn_layers):
        core.blocks.append(GraphormerMessage(dim_embedding, num_heads, graphormer_num_basis, resolved_ffn, dropout))
    core.schedule = []
    for step in range(max(num_blocks, num_attn_layers)):
        if step < num_blocks:
            core.schedule.append(step)
        if step < num_attn_layers:
            core.schedule.append(num_blocks + step)
    return core
