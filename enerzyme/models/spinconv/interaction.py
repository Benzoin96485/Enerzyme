"""SpinConv blocks: species mixture, distance map, and the spin convolution.

The mixture is the released embedding block with one shared species vector.
Each block learns its own source and target maps of that vector. The
convolution is the grid ``fullconv`` path: a circular kernel as wide as the
longitude axis, SiLU, then average pooling over longitude.
"""

from __future__ import annotations

import torch
from torch.utils.checkpoint import checkpoint
from torch import Tensor
from torch.nn import AvgPool1d, Conv1d, GroupNorm, Linear, Module

from ..mp.backend_precision import full_precision_matmul
from ..mp.nn.activation import Swish, get_activation_fn
from ..mp.nn.pair import PairDistanceScale as PairDistanceScale
from ..mp.nn.pair import SpeciesMixture, expert_sum
from .md import full_longitude_kernel, longitude_pool, plain_md_tree, tiled_spin, use_spin_tiles
from .geometry import sphere_projection, splat_sphere


def _swish() -> Module:
    """Paper Swish: ``x * sigmoid(x)``, with fixed scale and temperature 1."""
    return get_activation_fn(
        "swish",
        {"dim_feature": 1, "initial_alpha": 1.0, "initial_beta": 1.0, "learnable": False},
    )


class EmbeddingBlock(Module):
    """Mixture-of-experts map used after the spin convolution and the distance block.

    ``fc1`` and ``fc2`` expand the input to ``num_basis`` vectors of width
    ``mid_channels``. The species weights reduce that stack, and ``fc3``
    maps the result to ``out_channels``. ``project=False`` returns the mixed
    vector and is the cut where :class:`SimpleReadout` replaces the energy
    block's last linear.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        mid_channels: int,
        dim_embedding: int,
        embedding_size: int,
        num_basis: int,
        project: bool = True,
    ) -> None:
        super().__init__()
        self.mid_channels = int(mid_channels)
        self.num_basis = int(num_basis)
        self.project = bool(project)
        self.act = _swish()
        self.fc1 = Linear(int(in_channels), self.mid_channels)
        self.fc2 = Linear(self.mid_channels, self.num_basis * self.mid_channels)
        self.fc3 = Linear(self.mid_channels, int(out_channels)) if self.project else None
        self.mixture = SpeciesMixture(dim_embedding, embedding_size, num_basis)

    def forward(
        self,
        features: Tensor,
        atom_embedding: Tensor,
        idx_source: Tensor,
        idx_target: Tensor,
    ) -> Tensor:
        # The expert expansion has shape (E, num_basis, mid_channels).
        # For very large MD graphs keep its activations only during a tile's VJP.
        step = max(1, (64 << 20) // (self.num_basis * self.mid_channels * features.element_size()))
        if (not torch.compiler.is_compiling() and features.shape[0] > 2 * step
                and type(self) is EmbeddingBlock
                and plain_md_tree(self, features, (EmbeddingBlock, SpeciesMixture, Linear, Swish))):
            parts = []
            for start in range(0, features.shape[0], step):
                batch = slice(start, start + step)
                parts.append(checkpoint(self._mix, features[batch], atom_embedding, idx_source[batch],
                                        idx_target[batch], use_reentrant=False, preserve_rng_state=False))
            return torch.cat(parts)
        return self._mix(features, atom_embedding, idx_source, idx_target)

    def _mix(self, features, atom_embedding, idx_source, idx_target):
        weights = self.mixture(atom_embedding, idx_source, idx_target)
        hidden = self.act(self.fc2(self.act(self.fc1(features))))
        mixed = expert_sum(hidden, weights)
        if self.fc3 is None:
            return mixed
        return self.fc3(mixed)


class ProjectedSpinConvolution(Module):
    """Project incoming source messages, convolve around the bond, and pool.

    The kernel width equals the longitude count, with circular padding of
    half that width. SiLU is applied before the pool, so the kernel shape
    is used: a longitude roll leaves the pool unchanged, and a reflection
    does not. GroupNorm uses ``hidden_channels / group_channels`` groups,
    which is 4 for the published width 32 and ``group_channels`` 8.
    """

    def __init__(
        self,
        hidden_channels: int,
        mid_channels: int,
        n_lat: int,
        n_long: int,
        group_channels: int,
    ) -> None:
        super().__init__()
        self.hidden_channels = int(hidden_channels)
        self.mid_channels = int(mid_channels)
        self.n_lat = int(n_lat)
        self.n_long = int(n_long)
        groups = self.hidden_channels // int(group_channels)
        self.groups = groups
        self.act = _swish()
        self.conv = Conv1d(
            self.hidden_channels * self.n_lat,
            self.mid_channels,
            kernel_size=self.n_long,
            groups=groups,
            padding=self.n_long // 2,
            padding_mode="circular",
        )
        self.pool = AvgPool1d(self.n_long)
        self.norm = GroupNorm(groups, self.mid_channels)

    def pool_grid(self, grid: Tensor) -> Tensor:
        """Circular convolution, SiLU, longitude pool, and GroupNorm.

        ``grid`` has shape ``(E, hidden, lat, long)``. An empty edge list
        skips GroupNorm and returns ``(0, mid)``.
        """
        if grid.shape[0] == 0:
            return grid.new_zeros((0, self.mid_channels))
        hidden = grid.reshape(grid.shape[0], self.hidden_channels * self.n_lat, self.n_long)
        hidden = self.act(self.conv(hidden))[:, :, : self.n_long]
        if torch.compiler.is_compiling() and grid.device.type == "cpu":
            # Inductor miscompiles AvgPool1d derivatives on the cropped CPU
            # convolution. Each window spans the complete longitude.
            return self.norm(hidden.mean(dim=-1))
        return self.norm(self.pool(hidden).reshape(grid.shape[0], self.mid_channels))

    def forward(self, messages: Tensor, projection) -> Tensor:
        if messages.shape[0] == 0:
            return messages.new_zeros((0, self.mid_channels))
        if type(self) in (SpinConvolution, ProjectedSpinConvolution) and use_spin_tiles(self, messages):
            return tiled_spin(self, messages, projection)
        grid = splat_sphere(messages, messages.shape[0], self.n_lat, self.n_long, *projection)
        return self.pool_grid(grid)


def spin_fft(spin, messages, projection):
    """Search-only full-grid counterpart of the tiled MD convolution."""
    from ..mp.nn.guards import can_inline

    def direct():
        if type(spin) is SpinConvolution:
            return spin(messages, projection=projection)
        return spin(messages, projection)

    # An even native kernel produces an extra sample before the pointwise
    # activation. An FFT yields just the samples retained by the pool.
    if (type(spin) not in (ProjectedSpinConvolution, SpinConvolution) or not full_longitude_kernel(spin)
            or type(spin.act) is not Swish or not all(map(can_inline, (spin, spin.conv, spin.act)))
            or messages.dtype not in (torch.float32, torch.float64)
            or (messages.dtype == torch.float32 and not full_precision_matmul())):
        from ..mp.fusion_cost import declined

        declined("recipe_contractions")
        return direct()
    if not messages.shape[0]:
        return direct()
    grid = splat_sphere(messages, messages.shape[0], spin.n_lat, spin.n_long, *projection)
    return spin.norm(longitude_pool(spin, grid))


class SpinConvolution(ProjectedSpinConvolution):
    """Also accept the raw bond graph when no interpolation table is supplied."""

    def __init__(self, hidden_channels: int, mid_channels: int, n_lat: int,
                 n_long: int, group_channels: int, cutoff: float):
        super().__init__(hidden_channels, mid_channels, n_lat, n_long, group_channels)
        self.cutoff = float(cutoff)

    def forward(self, messages, idx_i=None, idx_j=None, vij=None, distance=None, num_nodes=None, projection=None):
        if projection is None and messages.shape[0]:
            if any(value is None for value in (idx_i, idx_j, vij, distance, num_nodes)):
                raise ValueError("SpinConvolution requires a projection or the complete bond graph")
            projection = sphere_projection(vij, idx_i, idx_j, distance, self.cutoff, num_nodes, self.n_lat, self.n_long)
        return super().forward(messages, projection)


class MessageBlock(Module):
    """One spin update of the edge state.

    The convolution is mixed with the endpoint species, added to a two-layer
    map of the distance embedding, and mixed again down to ``hidden_channels``.
    """

    def __init__(
        self,
        hidden_channels: int,
        mid_channels: int,
        dim_embedding: int,
        embedding_size: int,
        num_basis: int,
        n_lat: int,
        n_long: int,
        group_channels: int,
        cutoff: float,
    ) -> None:
        super().__init__()
        self.act = _swish()
        self.spin = SpinConvolution(
            hidden_channels, mid_channels, n_lat, n_long, group_channels, cutoff
        )
        self.mix_spin = EmbeddingBlock(
            mid_channels,
            mid_channels,
            mid_channels,
            dim_embedding,
            embedding_size,
            num_basis,
        )
        self.dist1 = Linear(mid_channels, mid_channels)
        self.dist2 = Linear(mid_channels, mid_channels)
        self.mix_out = EmbeddingBlock(
            mid_channels,
            hidden_channels,
            mid_channels,
            dim_embedding,
            embedding_size,
            num_basis,
        )

    def forward(
        self,
        messages: Tensor,
        distance_embed: Tensor,
        atom_embedding: Tensor,
        idx_i: Tensor,
        idx_j: Tensor,
        vij: Tensor,
        distance: Tensor,
        num_nodes: int,
        projection=None,
    ) -> Tensor:
        hidden = self.spin(messages, idx_i, idx_j, vij, distance, num_nodes, projection)
        hidden = self.mix_spin(hidden, atom_embedding, idx_j, idx_i)
        radial = self.dist2(self.act(self.dist1(distance_embed)))
        hidden = self.act(hidden + radial)
        return self.mix_out(hidden, atom_embedding, idx_j, idx_i)
