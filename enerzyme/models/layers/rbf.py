"""YAML layer adapters for the tensor-valued radial expansions."""

import math
from typing import Optional

import torch
from torch import nn

from ._base_layer import BaseFFLayer
from ..mp.basis import radial

# Keep the public tensor helpers available to existing layer configurations.
from ..mp.basis.radial import (
    alignn_gaussian_terms as alignn_gaussian_terms,
    gaussian_expansion as gaussian_expansion,
    gemnet_oc_gaussian as gemnet_oc_gaussian,
    gemnet_oc_gaussian_terms as gemnet_oc_gaussian_terms,
    spinconv_gaussian_terms as spinconv_gaussian_terms,
)


class _RadialLayer(radial.DistanceBasis, BaseFFLayer):
    """Keep the pipeline field contract and the historical checkpoint keys."""

    def _init_radial_module(self, apply_cutoff_fn: bool) -> None:
        fields = {"Dij_sr"}
        if apply_cutoff_fn:
            fields.add("cutoff_values_sr")
        BaseFFLayer.__init__(self, input_fields=fields, output_fields={"rbf"})

    forward = BaseFFLayer.forward


class BaseRBF(_RadialLayer):
    """Base type used by pipeline builders to identify a short-range basis."""


class GaussianRBFLayer(radial.GaussianBasis, BaseRBF):
    pass


class HybridExpSincRBFLayer(BaseRBF):
    """Learned exponential and sinc channels with their own smooth C3 window."""

    def __init__(self, num_rbf: int, cutoff_sr: float, r0: float = 0.06):
        from ..mp.basis.hybrid import HybridExpSincRBF

        super().__init__(num_rbf, cutoff_sr, apply_cutoff_fn=False)
        self.basis = HybridExpSincRBF(num_rbf, cutoff_sr, r0)

    def _get_rbf(self, Dij: torch.Tensor) -> torch.Tensor:
        return self.basis(Dij.reshape(-1).square())[0]


class PairGaussianRBFLayer(BaseFFLayer):
    """Gaussian expansion of distances transformed by ordered species pairs."""

    def __init__(self, max_Za: int, num_rbf: int, cutoff_sr: float,
                 distance_scale_max: float = 2.0, basis_width_scalar: float = 3.0):
        from ..mp.nn.pair import PairDistanceScale

        super().__init__(input_fields={"Dij_sr", "idx_i_sr", "idx_j_sr", "Za"}, output_fields={"rbf"})
        self.num_rbf = num_rbf
        self.cutoff_sr = cutoff_sr
        self.pair_scale = PairDistanceScale(max_Za, distance_scale_max)
        center, coeff = spinconv_gaussian_terms(cutoff_sr, num_rbf, basis_width_scalar)
        self.register_buffer("center", center)
        self.register_buffer("coeff", coeff)

    def get_output(self, Dij_sr, idx_i_sr, idx_j_sr, Za):
        if Dij_sr.ndim != 1 or idx_i_sr.shape != Dij_sr.shape or idx_j_sr.shape != Dij_sr.shape:
            raise ValueError("PairGaussianRBF needs aligned indices and distances")
        distance = self.pair_scale(Dij_sr, Za[idx_j_sr], Za[idx_i_sr])
        return {"rbf": gaussian_expansion(distance, self.center, self.coeff)}


class SpeciesGaussianRBFLayer(BaseRBF):
    """Learn separate Gaussian centers and exponents for each neighbor species."""

    def _init_radial_module(self, apply_cutoff_fn: bool) -> None:
        BaseFFLayer.__init__(self, input_fields={"Za", "idx_j_sr", "Dij_sr"}, output_fields={"rbf"})

    def __init__(self, max_Za: int, cutoff_sr: float, num_rbf: Optional[int] = None):
        if int(max_Za) < 1 or not 0 < float(cutoff_sr) < math.inf:
            raise ValueError("SpeciesGaussianRBF needs positive max_Za and cutoff_sr")
        super().__init__(num_rbf, float(cutoff_sr), apply_cutoff_fn=False)
        self.max_Za = int(max_Za)
        if num_rbf is not None:
            self.bind_width(num_rbf)

    def bind_width(self, width: int) -> None:
        """Older orbital presets specify the basis width only at the Core."""
        if type(width) is not int or width < 1:
            raise ValueError("SpeciesGaussianRBF needs a positive num_rbf")
        if hasattr(self, "rs"):
            raise ValueError("SpeciesGaussianRBF width was already set")
        self.num_rbf = width
        self.rs = nn.Parameter(torch.rand(self.max_Za + 1, self.num_rbf) * self.cutoff_sr)
        self.inta = nn.Parameter(-(torch.rand(self.max_Za + 1, self.num_rbf) + 0.2))

    def get_rbf(self, Za, idx_j_sr, Dij_sr):
        if self.num_rbf is None:
            raise ValueError("SpeciesGaussianRBF requires num_rbf or an orbital preset")
        species = Za.reshape(-1).long()
        radial.validate_species(species, self.max_Za, "Za")
        distance = Dij_sr.reshape(-1).to(dtype=self.rs.dtype)
        if idx_j_sr.shape != distance.shape:
            raise ValueError("SpeciesGaussianRBF needs a distance and a sender for each edge")
        neighbor = species.index_select(0, idx_j_sr.long())
        return radial.species_gaussian_expansion(distance, neighbor, self.rs, self.inta)


class BernsteinRBFLayer(radial.BernsteinBasis, BaseRBF):
    pass


class SincRBFLayer(radial.SincBasis, BaseRBF):
    pass


class ExponentialRBF(radial.ExponentialBasis, BaseRBF):
    pass


class ExponentialGaussianRBFLayer(radial.ExponentialGaussianBasis, ExponentialRBF):
    pass


class ExponentialBernsteinRBFLayer(radial.ExponentialBernsteinBasis, ExponentialRBF):
    pass


class BesselRBFLayer(radial.BesselBasis, BaseRBF):
    pass


class ExpNormalSmearing(radial.ExpNormalBasis, _RadialLayer):
    pass


class SmoothBesselRBFLayer(radial.SmoothBesselBasis, BaseRBF):
    """Smooth radial features for pair messages."""


class SphericalBesselRBFLayer(radial.SphericalBesselBasis, BaseRBF):
    pass


class SphericalBesselRadialLayer(BaseRBF):
    """Flatten the enveloped Fourier–Bessel factors for each directed edge."""

    def __init__(
        self,
        num_spherical: int,
        num_rbf: int,
        cutoff_sr: float,
        envelope_exponent: int = 5,
        repeat_m: bool = False,
        basis_cutoff: Optional[float] = None,
    ):
        from ..mp.basis.fourier_bessel import SphericalBesselRadial

        cutoff = cutoff_sr if basis_cutoff is None else basis_cutoff
        if type(repeat_m) is not bool or not 0 < cutoff <= cutoff_sr:
            raise ValueError("SphericalBesselRadial needs a boolean repeat_m and 0 < basis_cutoff <= cutoff_sr")
        width = num_rbf * (num_spherical**2 if repeat_m else num_spherical)
        super().__init__(width, cutoff_sr, apply_cutoff_fn=False)
        self.basis = SphericalBesselRadial(num_spherical, num_rbf, cutoff, envelope_exponent, repeat_m)

    def _get_rbf(self, Dij):
        return self.basis(Dij.reshape(-1)).flatten(1)


class PathRadialLayer(BaseFFLayer):
    """Precompute the edge part of a joint Fourier–Bessel path basis."""

    _joint_cpu_force_inference = True

    def __init__(self, basis):
        super().__init__(input_fields={"Dij_sr", "atom_embedding"}, output_fields={"triplet_rbf"})
        self.basis = basis

    def get_output(self, Dij_sr, atom_embedding=None):
        distance = Dij_sr.reshape(-1)
        if atom_embedding is not None:
            distance = distance.to(atom_embedding.dtype)
        return {"triplet_rbf": self.basis.radial(distance)}


class SubgraphRadialLayer(BaseFFLayer):
    """Evaluate a basis only on the edges of a strict cutoff subgraph.

    Rows follow the same input order as GraphContext.within. Selecting
    before expansion avoids allocating all magnetic orders on outer edges.
    """

    _joint_cpu_force_inference = True

    def __init__(self, basis, field, *, checkpoint_size=None):
        super().__init__(input_fields={"Dij_sr"}, output_fields={field})
        self.field = field
        self.basis = basis
        self.checkpoint_size = checkpoint_size

    def get_output(self, Dij_sr, _edge_ids=None):
        distance = Dij_sr.reshape(-1)
        selected = distance[distance < self.basis.cutoff] if _edge_ids is None else distance.index_select(0, _edge_ids)
        if self.checkpoint_size and not self.training and not torch.compiler.is_compiling():
            from ..mp.nn.md_kernels import md_cuda_enabled

            if selected.numel() > self.checkpoint_size and md_cuda_enabled(selected):
                from torch.utils.checkpoint import checkpoint

                return {self.field: torch.cat([
                    checkpoint(self.basis, part, use_reentrant=False, preserve_rng_state=False)
                    for part in selected.split(self.checkpoint_size)
                ])}
        return {self.field: self.basis(selected)}
