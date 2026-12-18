"""Single-hop DPA4C moments, invariant readout and output calibration."""

from __future__ import annotations

import torch
from torch import Tensor
from torch.fx.experimental.symbolic_shapes import statically_known_true

from ..layers import BaseAtomEmbedding, RangeSeparationLayer
from ..mp.block import Block, BlockState
from ..mp.core import DelegatingCore
from ..mp.head import Head
from ..mp.nn.descriptor import DescriptorCalibration
from ..mp.ops import scatter_sum
from ..mp.ops.geometry import smooth_norm
from ..mp.radial_stack import build_radial_stack
from .defaults import DISTANCE_EPS, NORM_FLOOR
from .geometry import cartesian_harmonics, derive_degree_channels, invariant_width, require_profile
from .radial import OrderedPairFiLM
from .readout import InvariantReadout


class DescriptorCore(DelegatingCore):
    """Keep the historical calibration and radial accessors on the assembled Core."""

    @property
    def radial(self):
        return self.pre_sequence[self._direct_rbf_index].radial

    def raw_descriptor(self, atom_embedding, idx_i_sr, idx_j_sr, vij_sr):
        layer = self.pre_sequence[self._direct_rbf_index]
        radial = layer({"vij_sr": vij_sr, "atom_embedding": atom_embedding})
        return self.blocks[0].raw_descriptor(
            atom_embedding, idx_i_sr, idx_j_sr, radial["smooth_edge_direction"],
            radial["rbf"], radial["edge_envelope_weight"]
        )


class DPA4CBlock(Block):
    """Aggregate pair-conditioned Cartesian moments and form polynomial invariants."""

    def __init__(self, dim_embedding, channels, lmax, radial_modes):
        super().__init__()
        if channels is None:
            channels = int(dim_embedding)
        channels, lmax = require_profile(int(channels), int(lmax))
        if int(dim_embedding) != channels:
            raise ValueError(
                f"dim_embedding ({dim_embedding}) must equal channels ({channels}); "
                "the atom embedding is the initial scalar feature"
            )
        width = invariant_width(channels, lmax)
        self.dim_embedding = channels
        self.channels = channels
        self.lmax = lmax
        self.radial_modes = radial_modes
        self.degree_channels = derive_degree_channels(channels, lmax)
        self.dim_feature_out = width
        self.feature_irreps = f"{width}x0e"
        self.pair_film = OrderedPairFiLM(channels, radial_modes)
        self.readout = InvariantReadout(channels, lmax)
        if self.readout.dim_out + 2 + channels != width:
            raise RuntimeError(
                f"descriptor width {width} does not match readout {self.readout.dim_out}"
            )

    def forward(self, state, ctx):
        direction = ctx.inputs.get("smooth_edge_direction")
        if direction is None:
            # Direct callers may supply both radial tensors without the optional geometry cache.
            direction = ctx.vec / smooth_norm(ctx.vec, DISTANCE_EPS)
        raw = self.raw_descriptor(
            state.scalar, ctx.receiver, ctx.sender, direction, ctx.rbf, ctx.inputs["edge_envelope_weight"],
            context=ctx,
        )
        return BlockState(scalar=raw)

    def raw_descriptor(
        self,
        atom_embedding: Tensor,
        idx_i_sr: Tensor,
        idx_j_sr: Tensor,
        direction: Tensor,
        rbf: Tensor,
        edge_envelope_weight: Tensor,
        *,
        context=None,
    ) -> Tensor:
        if atom_embedding.ndim != 2 or atom_embedding.shape[-1] != self.channels:
            raise ValueError(
                f"atom_embedding must have shape (N, {self.channels}), "
                f"got {tuple(atom_embedding.shape)}"
            )
        if idx_i_sr.shape != idx_j_sr.shape or idx_i_sr.ndim != 1:
            raise ValueError("idx_i_sr and idx_j_sr must be 1D and the same length")
        if direction.shape != (idx_i_sr.shape[0], 3):
            raise ValueError(
                "vij_sr and its smoothed direction must have shape (E, 3) for the same edges as the indices, "
                f"got {tuple(direction.shape)} and {tuple(idx_i_sr.shape)}"
            )
        edges = idx_i_sr.shape[0]
        if rbf.shape != (edges, self.channels + self.radial_modes):
            raise ValueError("rbf must contain one row of shared amplitudes and mode profiles per edge")
        if edge_envelope_weight.shape not in ((edges,), (edges, 1)):
            raise ValueError("edge_envelope_weight must contain one window value per edge")
        nodes = atom_embedding.shape[0]
        center = idx_i_sr.long()
        neighbor = idx_j_sr.long()
        if torch.compiler.is_compiling():
            torch._assert_async(((center >= 0) & (neighbor >= 0)).all(), "edge indices must be non-negative")
            torch._assert_async(((center < nodes) & (neighbor < nodes)).all(),
                                "edge indices must address rows of atom_embedding")
            torch._assert_async((center != neighbor).all(), "DPA4C edges must not contain self-loops")
        elif center.numel():
            # Transfer the validation results together, so valid GPU graphs
            # incur a single synchronization regardless of their edge count.
            i_min, i_max = torch.aminmax(center)
            j_min, j_max = torch.aminmax(neighbor)
            bounds = torch.stack((i_min, j_min, i_max, j_max, (center == neighbor).any()))
            low_i, low_j, high_i, high_j, has_loop = bounds.tolist()
            if min(low_i, low_j) < 0:
                raise ValueError("edge indices must be non-negative")
            if max(high_i, high_j) >= nodes:
                raise ValueError("edge indices must address rows of atom_embedding")
            if has_loop:
                raise ValueError(
                    "DPA4C edges must not contain self-loops; a zero displacement "
                    "has no direction for the Cartesian harmonics"
                )

        if hasattr(self, "fn") and not statically_known_true(center.numel() == 0):
            from ..mp.recipe.bind_focus import descriptor_step

            raw = descriptor_step(self, context, atom_embedding, center, neighbor, direction, rbf, edge_envelope_weight)
            if raw is not None:
                return raw

        moments, masses = self._moments(
            atom_embedding, center, neighbor, direction.to(atom_embedding), rbf,
            edge_envelope_weight.reshape(-1).to(atom_embedding),
        )
        invariants = self.readout(moments)
        return torch.cat((invariants, masses, atom_embedding), dim=-1)

    def _moments(
        self,
        embedding: Tensor,
        center: Tensor,
        neighbor: Tensor,
        direction: Tensor,
        rbf: Tensor,
        envelope: Tensor,
    ) -> tuple[Tensor, Tensor]:
        nodes = embedding.shape[0]
        if statically_known_true(center.numel() == 0):
            moments = embedding.new_zeros(nodes, self.readout.offsets[-1])
            masses = embedding.new_full((nodes, 2), 0.5)
            return moments, masses

        shared = rbf[:, :self.channels]
        scale, shift, mixing = self.pair_film(embedding[center], embedding[neighbor])
        amplitude = scale * shared + shift
        if mixing is not None:
            modes = rbf[:, self.channels:]
            amplitude = amplitude + torch.sum(mixing * modes.unsqueeze(-2), dim=-1)
        enveloped = amplitude * envelope.unsqueeze(-1)

        chi2 = envelope * envelope
        powers = torch.stack((chi2, chi2 * chi2), dim=-1)
        masses = torch.sqrt(scatter_sum(powers, center, nodes) + NORM_FLOOR)
        scalar = scatter_sum(enveloped, center, nodes) / masses[:, :1]
        angular_amplitude = enveloped[:, :self.degree_channels[1]] * envelope.unsqueeze(-1)
        harmonics = cartesian_harmonics(direction, self.lmax)
        angular_parts = []
        for degree, width in enumerate(self.degree_channels):
            if degree == 0:
                continue
            block = harmonics[:, degree * degree : (degree + 1) * (degree + 1)]
            message = block.unsqueeze(-1) * angular_amplitude[:, None, :width]
            angular_parts.append(message.flatten(1))
        angular = torch.cat(angular_parts, dim=-1)
        directional = scatter_sum(angular, center, nodes)
        directional = directional / masses[:, 1:]
        moments = torch.cat((scalar, directional), dim=-1)
        return moments, masses


class DPA4CHead(DescriptorCalibration, Head):
    def forward(self, state, ctx, taps, inputs):
        return {"atom_feature": super().forward(state.scalar)}


def build_descriptor_stack(core, built_layers) -> None:
    for layer in built_layers:
        if isinstance(layer, BaseAtomEmbedding) and int(layer.dim_embedding) != core.channels:
            raise ValueError(
                f"atom embedding width {layer.dim_embedding} must equal "
                f"DPA4C channels {core.channels}"
            )
        if isinstance(layer, RangeSeparationLayer):
            if layer.cutoff_fn is not None:
                raise ValueError(
                    "DPA4C requires RangeSeparation without cutoff_fn. "
                    "The neighbor list is a hard ball and the C³ envelope "
                    "is the only smooth cutoff."
                )
    build_radial_stack(core, built_layers, allow_larger_cutoff=True)
