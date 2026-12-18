"""FACTO chemical embedding, paired interacting/isolated states and tap head."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ..mp.block import BlockState
from ..mp.core import Embed
from ..mp.head import Head
from .descriptors import DescriptorProjection
from .geometry import FACTOEdgeGeometry, edge_harmonics
from .interaction import FACTOInteraction


class FACTOEmbed(DescriptorProjection, Embed):
    input_fields = ("Za",)

    def __init__(self, max_Za, scalar_dim, tensor_channels):
        super().__init__(max_Za, scalar_dim)
        self.tensor_channels = tensor_channels
        self.widths = (scalar_dim, *tensor_channels)
        self.degrees = tuple(range(1, len(self.widths)))

    def _zero_moments(self, scalars):
        return [scalars.new_zeros(scalars.shape[0], 2 * ell + 1, width)
                for ell, width in enumerate(self.tensor_channels, start=1)]

    def forward(self, inputs, ctx):
        isolated = self.embedding_table()
        scalars = isolated[inputs["Za"]]
        rho, *xi = ctx.rbf.split(self.widths, dim=-1)
        chi = inputs["edge_envelope_weight"].reshape(-1).to(ctx.rbf)
        if chi.shape[0] != ctx.num_edges or rho.shape[0] != ctx.num_edges:
            raise ValueError("FACTO needs one radial projection and window per edge")
        edge = FACTOEdgeGeometry(chi, rho, tuple(xi), edge_harmonics(ctx.vec, self.degrees))
        return BlockState(
            scalar=scalars, equi=self._zero_moments(scalars), edge=edge,
            aux={"isolated": isolated},
        )


class FACTOBlock(FACTOInteraction):
    def forward(self, state, ctx):
        result = None
        if hasattr(self, "fn"):
            from ..mp.recipe.bind_facto import execute

            result = execute(self, state, ctx)
        if result is None:
            scalars, tensors = super().forward(state.scalar, state.equi, state.edge, ctx.receiver, ctx.sender)
        else:
            scalars, *tensors = result
        # Without neighbors every tensor rank and the aggregated scalar message
        # stay zero. The remaining affine bias terms give the same increment to
        # every isolated species. Keep Linear calls for the parameter and AMP dtypes.
        isolated = state.aux["isolated"]
        empty_message = isolated.new_zeros(1, self.attention.mix.in_features)
        intermediate = F.silu(self.attention.mix(empty_message))
        empty_dots = isolated.new_zeros(1, self.feedback.mix.in_features)
        delta = self.feedback.mix(empty_dots) * self.feedback.to_gate(intermediate)
        delta = delta + self.feedback.to_residual(intermediate)
        if torch.is_grad_enabled():
            # A zero neighbor sum and zero tensor channels still connect these
            # weights in the full empty-graph calculation. Preserve their zero
            # gradients (and optimizer weight decay) without evaluating the maps.
            zero_gradient_weights = (
                self.norm.scalar_gain, *self.norm.tensor_gain,
                self.attention.query.weight, self.attention.query.bias,
                *(layer.weight for layer in self.feedback.left),
                *(layer.weight for layer in self.feedback.right),
            )
            empty = torch.cat([weight.flatten()[:0] for weight in zero_gradient_weights])
            delta = delta + empty.sum().to(delta.dtype)
        isolated = isolated + self.residual_scale * delta
        return BlockState(scalar=scalars, equi=tensors, edge=state.edge, aux={"isolated": isolated})


class FACTOHead(Head):
    needs_taps = True
    output_fields = ("atom_feature", "isolated_atom_feature")

    def forward(self, state, ctx, taps, inputs):
        layers = taps[1:]
        return {
            "atom_feature": torch.stack([tap.scalar for tap in layers], dim=-1),
            "isolated_atom_feature": torch.stack([tap.aux["isolated"] for tap in layers], dim=-1)[inputs["Za"]],
        }
