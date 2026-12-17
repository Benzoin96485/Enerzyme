"""Equiformer degree embedding and equivariant attention readout."""

import torch
from e3nn import o3

from ..mp.block import Block, BlockState
from ..mp.core import Embed
from ..mp.head import Head
from ..mp.nn.guards import can_inline
from ..mp.ops import batch_size_from_counts
from ..mp.nn.radial_mlp import RadialProfile
from ..mp.nn.radial_projection import cached_projection, linear_prefix, projected_tail
from .embedding import EdgeDegreeEmbeddingNetwork
from .interaction import GraphAttention, SeparableFCTP, TransBlock


def _attention_profile(layer):
    if type(layer) is not GraphAttention or not can_inline(layer):
        return None
    sep = layer.sep_act if layer.nonlinear_message else layer.sep
    if type(sep) is SeparableFCTP and can_inline(sep):
        return sep.dtp_rad
    return None


def _attend(layer, nodes, state, ctx, radial_args):
    return layer(
        node_input=nodes,
        node_attr=state.scalar,
        edge_src=ctx.sender,
        edge_dst=ctx.receiver,
        edge_attr=state.edge,
        edge_scalars=ctx.rbf,
        batch=state.aux["batch"],
        num_graphs=batch_size_from_counts(ctx.inputs.get("N")),
        **radial_args,
    )


class _RadialStage:
    """Group only the first affine map. Each tensor product keeps its own scaled offset."""

    def radial_projection(self):
        if can_inline(self):
            radial = self._profile()
            if type(radial) is RadialProfile and can_inline(radial):
                return linear_prefix(radial.net)
        return None

    def _radial_args(self, ctx):
        projected = cached_projection(self, ctx)
        if projected is None:
            return {}
        radial = self._profile()
        weight = projected_tail(radial.net, projected)
        if radial.offset is not None:
            weight = weight + radial.offset.reshape(1, -1)
        return {"radial_weight": weight}


class DegreeEmbed(_RadialStage, Embed):
    def __init__(self, degree, irreps_sh):
        super().__init__()
        self.degree = degree
        self.sph = o3.SphericalHarmonics(irreps_sh, normalize=True, normalization="component")

    def _profile(self):
        if (
            type(self) is DegreeEmbed
            and type(self.degree) is EdgeDegreeEmbeddingNetwork
            and can_inline(self.degree)
        ):
            return self.degree.rad
        return None

    def forward(self, inputs, ctx):
        x = inputs["atom_embedding"]
        batch = ctx.batch
        if batch is None:
            batch = x.new_zeros(ctx.num_nodes, dtype=torch.long)
        sh = self.sph(ctx.vec)
        initial = None
        if hasattr(self, "fn"):
            from ..mp.recipe.bind_equiformer import step

            initial = step(self, self.degree, ctx, sh, x)
        if initial is None:
            initial = x + self.degree(x, sh, ctx.rbf, ctx.sender, ctx.receiver, batch, **self._radial_args(ctx))
        x = initial
        node_attr = torch.ones_like(x.narrow(1, 0, 1))
        return BlockState(scalar=node_attr, equi=x, edge=sh, aux={"batch": batch})


class AttentionBlock(_RadialStage, Block):
    def __init__(self, module):
        super().__init__()
        self.module = module

    def _profile(self):
        if type(self) is AttentionBlock and type(self.module) is TransBlock and can_inline(self.module):
            return _attention_profile(self.module.ga)
        return None

    def forward(self, state, ctx):
        x = None
        if hasattr(self, "fn"):
            from ..mp.recipe.bind_equiformer import step

            x = step(self, self.module, ctx, state.edge, state.equi, state.scalar, batch=state.aux["batch"])
        if x is None:
            x = _attend(self.module, state.equi, state, ctx, self._radial_args(ctx))
        return BlockState(state.scalar, x, state.edge, state.aux)


class AttentionHead(_RadialStage, Head):
    def __init__(self, norm, dropout, readout, attention):
        super().__init__()
        self.norm = norm
        self.dropout = dropout
        self.readout = readout
        self.attention = attention
        self.output_fields = ("atom_feature",) if readout is None else ("Ea",)

    def _profile(self):
        if type(self) is AttentionHead and self.attention:
            return _attention_profile(self.readout)
        return None

    def features(self, state):
        x = self.norm(state.equi, batch=state.aux["batch"])
        return self.dropout(x) if self.dropout is not None else x

    def forward(self, state, ctx, taps, inputs):
        x = self.features(state)
        if self.readout is None:
            return {"atom_feature": x}
        if self.attention:
            x = _attend(self.readout, x, state, ctx, self._radial_args(ctx))
        else:
            x = self.readout(x)
        return {"Ea": x.view(-1)}
