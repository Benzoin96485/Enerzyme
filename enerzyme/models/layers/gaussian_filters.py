"""Shared-distance Gaussian embeddings for Cartesian and spherical models."""

from __future__ import annotations

import torch

from ._base_layer import BaseFFLayer
from .rbf import BaseRBF


class FACTORadialLayer(BaseFFLayer):
    """Publish the scalar and degree-specific filters plus their pair window."""

    def __init__(self, cutoff_sr, scalar_dim=None, tensor_channels=None, num_radial=None, r_short=None):
        super().__init__(input_fields={"Dij_sr"}, output_fields={"rbf", "edge_envelope_weight"})
        self.cutoff_sr = float(cutoff_sr)
        self.filters = None
        self._options = (scalar_dim, tensor_channels, num_radial, r_short)
        if all(v is not None for v in self._options):
            self.bind(*self._options)

    def bind(self, scalar_dim, tensor_channels, num_radial, r_short):
        from ..facto.geometry import FACTOFilters

        sizes = (scalar_dim, tuple(tensor_channels), num_radial, r_short)
        for i, (value, required) in enumerate(zip(self._options, sizes)):
            if value is not None and (tuple(value) if i == 1 else value) != required:
                raise ValueError("FACTORadial settings must agree with the Core")
        if self.filters is None:
            self.filters = FACTOFilters(scalar_dim, num_radial, tensor_channels, self.cutoff_sr, r_short)
            self.num_rbf = scalar_dim + sum(tensor_channels)
            self._options = sizes

    def get_output(self, Dij_sr):
        if self.filters is None:
            raise ValueError("FACTORadial needs scalar_dim, tensor_channels, num_radial and r_short")
        distance = Dij_sr.to(dtype=self.filters.scalar_filter.weight.dtype)
        chi, rho, xi = self.filters(distance)
        return {"rbf": torch.cat((rho, *xi), dim=-1), "edge_envelope_weight": chi}


class HyFFRadialLayer(BaseRBF):
    """Use the widest *layer* radius for the Gaussian grid, even with a larger neighbor list."""

    def __init__(self, cutoff_sr, num_rbf=None, family=None, basis_cutoff=None):
        super().__init__(num_rbf, float(cutoff_sr), apply_cutoff_fn=False)
        self.family = family
        self.basis_cutoff = basis_cutoff
        self.basis = None
        if family is not None and num_rbf is not None:
            self.bind(num_rbf, family, self.cutoff_sr if basis_cutoff is None else basis_cutoff)

    def bind(self, count, family, cutoff):
        from ..hyff.common import RadialBasis

        if (self.num_rbf not in (None, count) or self.family not in (None, family)
                or self.basis_cutoff not in (None, cutoff)):
            raise ValueError("HyFFRadial settings must agree with the Core")
        if family not in ("cartesian", "efm", "flash", "pro") or count < 2 or not 0 < cutoff <= self.cutoff_sr:
            raise ValueError("HyFFRadial needs a valid family, width >= 2 and a radius within cutoff_sr")
        if self.basis is None:
            self.basis = RadialBasis(count, cutoff, family)
            self.num_rbf, self.family, self.basis_cutoff = count, family, cutoff

    def _get_rbf(self, Dij):
        if self.basis is None:
            raise ValueError("HyFFRadial needs num_rbf and family")
        return self.basis(Dij.to(dtype=self.basis.offset.dtype))
