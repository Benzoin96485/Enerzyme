"""Ziegler–Biersack–Littmark short-range repulsion.

Matches SpookyNet ``ZBLRepulsionEnergy`` (learnable softplus params). Optional
``switch_off`` adds SO3LR's extra smooth cutoff that drives the term to zero
by that distance (typically 1.5 Å).

Coulomb prefactor: ``kehalf = 0.5 * Bohr_in_R * Hartree_in_E`` from model unit
settings (Ha/Å → Hartree_in_E=1; eV/Å → Hartree_in_E≈27.211).
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.nn import Parameter, init

from ..mp.basis.envelope import CUTOFF_KEY_TYPE, CUTOFF_REGISTER
from ..functional import softplus_inverse
from . import BaseFFLayer
from ._zbl import compact_cpu, zbl_sum


class ZBLRepulsionEnergyLayer(BaseFFLayer):
    """ZBL-inspired short-range nuclear repulsion (SpookyNet + optional SO3LR switch)."""

    def __init__(
        self,
        Bohr_in_R: float = 0.5291772105638411,
        Hartree_in_E: float = 1,
        cutoff_sr: Optional[float] = None,
        cutoff_fn: Optional[CUTOFF_KEY_TYPE] = None,
        switch_off: Optional[float] = None,
    ) -> None:
        """
        The unit conversion uses ``kehalf = 0.5 * Bohr_in_R * Hartree_in_E``.
        When ``switch_off`` is set (1.5 for SO3LR), multiply by a smooth switch
        on ``[0, switch_off]``. With ``None``, the SpookyNet envelope comes
        only from ``cutoff_values_sr``.
        """
        super().__init__(output_fields={"E_zbl_a"})
        self.a0 = Bohr_in_R
        self.kehalf = 0.5 * Bohr_in_R * Hartree_in_E
        self.switch_off = switch_off
        if cutoff_fn is not None:
            self.cutoff_fn = CUTOFF_REGISTER[cutoff_fn]
            self.cutoff_sr = cutoff_sr
        if switch_off is not None:
            self._switch = CUTOFF_REGISTER["smooth"]
        self.register_parameter("_adiv", Parameter(torch.Tensor(1)))
        self.register_parameter("_apow", Parameter(torch.Tensor(1)))
        self.register_parameter("_c1", Parameter(torch.Tensor(1)))
        self.register_parameter("_c2", Parameter(torch.Tensor(1)))
        self.register_parameter("_c3", Parameter(torch.Tensor(1)))
        self.register_parameter("_c4", Parameter(torch.Tensor(1)))
        self.register_parameter("_a1", Parameter(torch.Tensor(1)))
        self.register_parameter("_a2", Parameter(torch.Tensor(1)))
        self.register_parameter("_a3", Parameter(torch.Tensor(1)))
        self.register_parameter("_a4", Parameter(torch.Tensor(1)))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Initialize parameters to the default ZBL potential."""
        init.constant_(self._adiv, softplus_inverse(1 / (0.8854 * self.a0)))
        init.constant_(self._apow, softplus_inverse(0.23))
        init.constant_(self._c1, softplus_inverse(0.18180))
        init.constant_(self._c2, softplus_inverse(0.50990))
        init.constant_(self._c3, softplus_inverse(0.28020))
        init.constant_(self._c4, softplus_inverse(0.02817))
        init.constant_(self._a1, softplus_inverse(3.20000))
        init.constant_(self._a2, softplus_inverse(0.94230))
        init.constant_(self._a3, softplus_inverse(0.40280))
        init.constant_(self._a4, softplus_inverse(0.20160))

    def get_E_zbl_a(
        self,
        Za: Tensor,
        Dij_sr: Tensor,
        idx_i_sr: Tensor,
        idx_j_sr: Tensor,
        cutoff_values_sr: Optional[Tensor] = None,
    ) -> Tensor:
        if cutoff_values_sr is None:
            cutoff_values_sr = self.cutoff_fn(Dij_sr, cutoff=self.cutoff_sr)
        if self.switch_off is not None:
            if self.switch_off > 0 and self._switch is CUTOFF_REGISTER["smooth"]:
                Dij_sr, idx_i_sr, idx_j_sr, cutoff_values_sr = compact_cpu(
                    Dij_sr, idx_i_sr, idx_j_sr, self.switch_off, cutoff_values_sr,
                )
            cutoff_values_sr = cutoff_values_sr * self._switch(Dij_sr, self.switch_off, 0.0)
        # Keep the ten historical parameters and optimizer slots. Pack only
        # for evaluation so softplus launches once and autograd splits the VJP.
        params = F.softplus(torch.cat((
            self._adiv, self._apow, self._c1, self._c2, self._c3, self._c4,
            self._a1, self._a2, self._a3, self._a4,
        )))
        coefs = params[2:6]
        return zbl_sum(
            Za, Dij_sr, idx_i_sr, idx_j_sr, params[1:2], params[:1],
            coefs / coefs.sum(), params[6:], self.kehalf, cutoff=cutoff_values_sr,
        )
