"""Edge harmonics and tensor-product convolutions for flat irreps."""

from torch import nn
from torch.nn import functional as F

from ..basis.envelope import polynomial_envelope
from ..block import Block, BlockState
from ..core import Embed
from ..nn.guards import can_inline
from ..nn.radial_mlp import RadialMLP
from ..nn.radial_projection import cached_projection, linear_prefix, projected_tail
from ..ops import scatter_sum


def weighted_messages(tp, features, sender, edge_sh, weights):
    """Apply an externally weighted tensor product to each sender and edge."""
    return tp(features[sender], edge_sh, weights)


def irreps_convolution(tp, radial, features, sender, receiver, edge_sh, rbf, *, denominator=None, weights=None):
    """Sum radial-weighted messages onto receivers and normalize a nonempty edge set."""
    if sender.numel() == 0:
        return features.new_zeros(features.shape[0], tp.output_mask.numel())
    if weights is None:
        weights = radial(rbf)
    messages = weighted_messages(tp, features, sender, edge_sh, weights)
    aggregated = scatter_sum(messages, receiver, features.shape[0])
    return aggregated if denominator is None else aggregated / denominator


class IrrepsEmbed(Embed):
    """Prepare node features and evaluate the edge harmonics once per stack."""

    def __init__(self, width, num_rbf, sph, projection=None, envelope=None):
        super().__init__()
        self.width = width
        self.num_rbf = num_rbf
        self.sph = sph
        self.projection = projection
        self.envelope = envelope

    def forward(self, inputs, ctx):
        x = inputs["atom_embedding"]
        if x.ndim != 2 or x.shape[-1] != self.width:
            raise ValueError(f"atom_embedding width must be {self.width}, got {tuple(x.shape)}")
        if ctx.rbf.ndim != 2 or ctx.rbf.shape[-1] != self.num_rbf:
            raise ValueError(f"rbf must be [n_edges, {self.num_rbf}], got {tuple(ctx.rbf.shape)}")
        if ctx.sender.shape != ctx.receiver.shape or ctx.vec.shape != (ctx.num_edges, 3):
            raise ValueError("idx_i_sr, idx_j_sr, and vij_sr must share the edge axis")
        if ctx.rbf.shape[0] != ctx.num_edges:
            raise ValueError("rbf and vij_sr must describe the same edges")
        sh = self.sph(ctx.vec)
        if self.projection is None:
            return BlockState(equi=x, edge=sh)
        if hasattr(self, "fn"):
            (x,) = self.fn(self, x=x)
        else:
            x = self.projection(x)
        window = None
        if self.envelope is not None:
            window = polynomial_envelope(ctx.edge_length(), *self.envelope)
        return BlockState(scalar=x, equi=x, edge=sh, aux={"envelope": window})


def equflash_update(layer, state, ctx):
    x = layer(state.equi, state.edge, ctx.rbf, ctx.sender, ctx.receiver)
    return BlockState(equi=x, edge=state.edge)


def nequip_update(layer, state, ctx):
    x = layer(state.equi, ctx.inputs["atom_embedding"], ctx.sender, ctx.receiver, state.edge, ctx.rbf)
    return BlockState(equi=x, edge=state.edge)


def separable_update(layer, state, ctx):
    x = layer(state.equi, ctx.receiver, ctx.sender, ctx.rbf, state.edge)
    return BlockState(equi=x, edge=state.edge)


def dual_branch_update(layer, state, ctx):
    x, delta = layer(state.equi, ctx.receiver, ctx.sender, ctx.rbf, state.edge, state.aux["envelope"])
    return BlockState(state.scalar + F.silu(delta), x, state.edge, state.aux)


class ChannelwiseBlock(Block):
    """Apply a channelwise convolution followed by the node feed-forward network."""

    def __init__(self, interaction: nn.Module, feedforward: nn.Module):
        super().__init__()
        self.interaction = interaction
        self.feedforward = feedforward

    def radial_projection(self):
        from ...equflash.interaction_v2 import ChannelwiseConv, InteractionBlock, NequIPInteractionBlock

        interaction = self.interaction
        if type(self) is not ChannelwiseBlock or type(interaction) not in (InteractionBlock, NequIPInteractionBlock):
            return None
        conv = interaction.conv
        if type(conv) is not ChannelwiseConv or type(conv.radial) is not RadialMLP:
            return None
        if conv.radial.offset is not None or not all(can_inline(m) for m in (self, interaction, conv, conv.radial)):
            return None
        return linear_prefix(conv.radial.net)

    def forward(self, state, ctx):
        if hasattr(self, "fn"):
            from ..recipe.bind_equflashv2 import step

            update = step(self, state, ctx)
            if update is not None:
                return update
        args = state.equi, ctx.receiver, ctx.sender, ctx.rbf, state.edge
        projected = cached_projection(self, ctx)
        if projected is None:
            x = self.interaction(*args)
        else:
            weights = projected_tail(self.interaction.conv.radial.net, projected)
            x = self.interaction(*args, weights)
        return BlockState(equi=self.feedforward(x), edge=state.edge)
