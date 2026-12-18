"""One distance-only radial trunk and a separate C³ window for DPA4C."""

import math
from typing import Optional

import torch
from torch import Tensor
from torch.fx.experimental.symbolic_shapes import statically_known_true

from ._base_layer import BaseFFLayer
from .rbf import BaseRBF
from ..dpa4c.defaults import DISTANCE_EPS, ENVELOPE_EXPONENT
from ..dpa4c.radial import RadialAmplitude
from ..mp.basis.radial import BesselC3RadialBasis
from ..mp.ops.geometry import smooth_norm


class DPA4CRadialLayer(BaseRBF):
    """Publish shared amplitudes and optional mode profiles in ``rbf``.

    The window must stay separate until after the pair-dependent shift.
    Use the same smoothed distance as the angular normalization, even if a
    pipeline supplies a differently rounded or clamped ``Dij_sr``.
    """

    def _init_radial_module(self, apply_cutoff_fn):
        BaseFFLayer.__init__(
            self,
            input_fields={"vij_sr", "atom_embedding"},
            output_fields={"rbf", "edge_envelope_weight", "smooth_edge_direction"},
        )

    def __init__(
        self,
        dim_embedding: int,
        cutoff_sr: float = 6.0,
        n_radial: Optional[int] = None,
        basis_type: Optional[str] = None,
        radial_modes: Optional[int] = None,
        num_rbf: Optional[int] = None,
        built_layers=None,
    ) -> None:
        if not 0 < float(cutoff_sr) < math.inf:
            raise ValueError(f"cutoff_sr must be positive, got {cutoff_sr}")
        super().__init__(num_rbf, float(cutoff_sr), apply_cutoff_fn=False)
        self.channels = int(dim_embedding)
        self._options = n_radial, None if basis_type is None else str(basis_type).lower(), radial_modes
        # A native stack can declare settings on either side of the boundary.
        # Wait for the Core in that case and initialize each projection once.
        if built_layers is None or num_rbf is not None:
            self.bind(cache_direction=built_layers is None)

    def bind(self, n_radial=None, basis_type=None, radial_modes=None, *, cache_direction=True):
        """Resolve legacy Core options and share the native angular normalization."""
        options = n_radial, None if basis_type is None else str(basis_type).lower(), radial_modes
        for explicit, requested in zip(self._options, options):
            if explicit is not None and requested is not None and explicit != requested:
                raise ValueError("DPA4CRadial requires matching Core radial settings")
        n_radial, basis_type, radial_modes = (
            a if a is not None else b if b is not None else default
            for a, b, default in zip(self._options, options, (16, "bessel", 0))
        )
        if type(n_radial) is not int or n_radial < 1:
            raise ValueError(f"n_radial must be an integer >= 1, got {n_radial}")
        if type(radial_modes) is not int or radial_modes < 0:
            raise ValueError(f"radial_modes must be a non-negative integer, got {radial_modes}")
        self.cache_direction = cache_direction
        if hasattr(self, "radial"):
            return
        width = self.channels + radial_modes
        if self.num_rbf is not None and self.num_rbf != width:
            raise ValueError(f"DPA4CRadial needs num_rbf = dim_embedding + radial_modes = {width}")
        self.num_rbf = width
        self.n_radial = n_radial
        self.radial_modes = radial_modes
        self._options = n_radial, basis_type, radial_modes
        self.radial_basis = BesselC3RadialBasis(
            rcut=self.cutoff_sr,
            n_radial=n_radial,
            basis_type=basis_type,
            exponent=ENVELOPE_EXPONENT,
            apply_envelope=False,
        )
        self.radial = RadialAmplitude(n_radial, self.channels, radial_modes)

    def get_output(self, vij_sr: Tensor, atom_embedding: Optional[Tensor] = None):
        if vij_sr is None or vij_sr.ndim != 2 or vij_sr.shape[1] != 3:
            raise ValueError("vij_sr must have shape (E, 3)")
        dtype = self.radial.in_proj.weight.dtype if atom_embedding is None else atom_embedding.dtype
        # Preserve both the shared cast and the order of the three branches
        # through the norm. Swapping them changes FP32 force accumulations.
        vector = vij_sr.to(dtype=dtype)
        length = smooth_norm(vector, DISTANCE_EPS)
        # The recipe's explicit harmonic operator owns its choice of epsilon.
        result = {"smooth_edge_direction": vector / length} if self.cache_direction else {}
        window = self.radial_basis.envelope(length).reshape(-1)
        # A compiled range filter can leave the edge count symbolic.
        if statically_known_true(vij_sr.shape[0] == 0):
            rbf = vector.new_zeros(0, self.num_rbf)
        else:
            shared, modes = self.radial(self.radial_basis(length.reshape(-1)))
            rbf = shared if modes is None else torch.cat((shared, modes), dim=-1)
        result.update(rbf=rbf, edge_envelope_weight=window)
        return result
