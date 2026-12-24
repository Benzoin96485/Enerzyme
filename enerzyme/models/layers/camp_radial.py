"""Independent species-pair projections of one windowed Chebyshev expansion."""

from __future__ import annotations

import math
from typing import Optional, Sequence

import torch
from torch import Tensor, nn

from ..camp.radial import HiddenSpec, resolve_hidden_layers, silu_mlp, species_lookup
from ..mp.basis.envelope import smoothstep_window, validate_switch_width
from ..mp.basis.radial import SpeciesPairChebyshev, validate_species
from ._base_layer import BaseFFLayer
from .rbf import BaseRBF


class _PairProjection(nn.Module):
    """One pair table shared by the paths of a single message-passing step."""

    def __init__(self, channels, species, degree, cutoff, envelope_p, hidden, path_count):
        super().__init__()
        self.radial = SpeciesPairChebyshev(channels, species, degree, cutoff, envelope_p)
        self.paths = nn.ModuleList(silu_mlp(channels, hidden, channels) for _ in range(path_count))

    def forward(self, basis, zi, zj):
        pair = self.radial.project(basis, zi, zj)
        return [project(pair) for project in self.paths]


class CAMPRadialLayer(BaseRBF):
    """Emit one gate per path and channel, grouped by step.

    Recipes supply the number of paths for each independent pair table.
    Native stacks can leave this unset for the Core to infer from its ranks.
    Positive switch_width tapers the final gates after the biased projections.
    """

    def _init_radial_module(self, apply_cutoff_fn: bool) -> None:
        BaseFFLayer.__init__(
            self, input_fields={"Za", "Dij_sr", "idx_i_sr", "idx_j_sr"}, output_fields={"rbf"}
        )

    def __init__(
        self,
        dim_embedding: int,
        max_Za: int,
        cutoff_sr: float,
        path_counts: Optional[Sequence[int]] = None,
        max_chebyshev_degree: Optional[int] = None,
        envelope_p: Optional[int] = None,
        radial_mlp_hidden_layers: HiddenSpec = None,
        atomic_numbers: Optional[Sequence[int]] = None,
        num_rbf: Optional[int] = None,
        switch_width: float = 0.0,
    ) -> None:
        super().__init__(num_rbf, float(cutoff_sr), apply_cutoff_fn=False)
        if int(dim_embedding) < 1 or int(max_Za) < 1 or not 0 < float(cutoff_sr) < math.inf:
            raise ValueError("CAMPRadial needs positive dim_embedding, max_Za and cutoff_sr")
        self.dim_embedding = int(dim_embedding)
        self.switch_width = validate_switch_width(switch_width, self.cutoff_sr)
        self.max_Za = int(max_Za)
        self.max_chebyshev_degree = max_chebyshev_degree
        self.envelope_p = envelope_p
        self.radial_mlp_hidden_layers = radial_mlp_hidden_layers
        self.atomic_numbers = atomic_numbers
        self.banks = nn.ModuleList()
        if path_counts is not None:
            self.bind_paths(path_counts)
            for index in range(len(path_counts)):
                self.add_projection(index)

    def bind_paths(self, path_counts, *, degree=8, envelope_p=6, hidden=2, atomic_numbers=None):
        if (
            not isinstance(path_counts, Sequence)
            or not path_counts
            or any(type(p) is not int or p < 1 for p in path_counts)
        ):
            raise ValueError("CAMPRadial needs positive integer path counts")
        self.path_counts = tuple(path_counts)
        width = self.dim_embedding * sum(self.path_counts)
        if self.num_rbf is not None and width != self.num_rbf:
            raise ValueError(f"CAMPRadial needs num_rbf={width} for these path counts")
        self.num_rbf = width
        if self.max_chebyshev_degree is None:
            self.max_chebyshev_degree = degree
        if self.envelope_p is None:
            self.envelope_p = envelope_p
        if self.atomic_numbers is None:
            self.atomic_numbers = atomic_numbers
        if self.radial_mlp_hidden_layers is None:
            self.radial_mlp_hidden_layers = hidden
        self.hidden = resolve_hidden_layers(self.radial_mlp_hidden_layers, self.dim_embedding)
        lookup, self.n_species = species_lookup(self.max_Za, self.atomic_numbers)
        self.register_buffer("index_of_z", lookup)

    def add_projection(self, index: int) -> None:
        # Native initialization is interleaved with the block channel mixes.
        if index == len(self.banks):
            self.banks.append(
                _PairProjection(
                    self.dim_embedding,
                    self.n_species,
                    self.max_chebyshev_degree,
                    self.cutoff_sr,
                    self.envelope_p,
                    self.hidden,
                    self.path_counts[index],
                )
            )

    def _species(self, Za: Tensor) -> Tensor:
        z = Za.reshape(-1).long()
        validate_species(z, self.max_Za, "atomic numbers")
        index = self.index_of_z.index_select(0, z)
        if torch.compiler.is_compiling() or z.is_cuda:
            torch._assert_async((index >= 0).all(), "atomic numbers are outside the CAMP species table")
        elif torch.any(index < 0):
            missing = z[index < 0].unique().tolist()
            raise ValueError(f"atomic numbers {missing} are outside the CAMP species table")
        return index

    def get_rbf(self, Za: Tensor, Dij_sr: Tensor, idx_i_sr: Tensor, idx_j_sr: Tensor) -> Tensor:
        if not self.banks:
            raise ValueError("CAMPRadial requires path_counts or a CAMP preset")
        species = self._species(Za)
        first = self.banks[0].radial
        distance = Dij_sr.reshape(-1).to(dtype=first.coeff.dtype)
        if distance.shape != idx_i_sr.shape or distance.shape != idx_j_sr.shape:
            raise ValueError("CAMPRadial needs a distance, receiver and sender for each edge")
        if not distance.numel():
            return distance.new_zeros((0, self.num_rbf))
        zi = species.index_select(0, idx_i_sr.long())
        zj = species.index_select(0, idx_j_sr.long())
        # The envelope belongs before the biased MLPs.
        basis = first.expand_distances(distance)
        gates = [gate for bank in self.banks for gate in bank(basis, zi, zj)]
        result = torch.cat(gates, dim=-1)
        if self.switch_width:
            # A bias can restore a nonzero feature after the original envelope.
            window = smoothstep_window(distance, self.cutoff_sr, self.switch_width, c3=False)
            result = result * window.unsqueeze(-1)
        return result
