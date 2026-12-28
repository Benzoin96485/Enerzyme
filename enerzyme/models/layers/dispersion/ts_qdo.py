"""Tkatchenko–Scheffler + vdW-QDO dispersion (SO3LR).

Distinct from Grimme D3/D4. Requires Hirshfeld volume ratios ``ha``.
Reference: DOI 10.1021/acs.jctc.3c00797; Kabylda et al., JACS 2025.

Energies are converted with ``Hartree_in_E`` (same convention as Grimme D3/D4):
Ha targets → ``Hartree_in_E=1``; eV → ``≈27.211``. Distances use ``Bohr_in_R``.

Free-atom polarizability / C6 tables cover ``Z = 1 .. MAX_ZA_TSQDO`` (102),
matching mlff / So3krates-torch. SO3LR embeddings may use ``max_Za=118``; atoms
heavier than 102 cannot use this dispersion term.
"""

from __future__ import annotations

from typing import Literal, Optional

import torch
from torch import Tensor
from ..molecular_blocks import sparse_pair_tiles
from ...mp.nn.md_kernels import md_edge_limit
from ...mp.nn.guards import needs_device_check
from ...mp.ops import scatter_sum

from ...mp.basis.envelope import CUTOFF_REGISTER
from .. import BaseFFLayer

_FINE_STRUCTURE = 0.0072973525693

# Free-atom polarizabilities and C6 (mlff / SO3LR), Z = 1..MAX_ZA_TSQDO.
_ALPHAS = [
    4.5, 1.38, 164.2, 38.0, 21.0, 12.0, 7.4, 5.4, 3.8, 2.67, 162.7, 71.0,
    60.0, 37.0, 25.0, 19.6, 15.0, 11.1, 292.9, 160.0, 120.0, 98.0, 84.0, 78.0,
    63.0, 56.0, 50.0, 48.0, 42.0, 40.0, 60.0, 41.0, 29.0, 25.0, 20.0, 16.8,
    319.2, 199.0, 126.74, 119.97, 101.6, 88.42, 80.08, 65.89, 56.1, 23.68,
    50.6, 39.7, 70.22, 55.95, 43.67, 37.65, 35.0, 27.3, 399.9, 275.0, 213.7,
    204.7, 215.8, 208.4, 200.2, 192.1, 184.2, 158.3, 169.5, 164.64, 156.3,
    150.2, 144.3, 138.9, 137.2, 99.52, 82.53, 71.04, 63.04, 55.06, 42.51,
    39.68, 36.5, 33.9, 69.92, 61.8, 49.02, 45.01, 38.93, 33.54, 317.8, 246.2,
    203.3, 217.0, 154.4, 127.8, 150.5, 132.2, 131.2, 143.6, 125.3, 121.5,
    117.5, 113.4, 109.4, 105.4,
]
_C6_COEF = [
    6.5, 1.46, 1387.0, 214.0, 99.5, 46.6, 24.2, 15.6, 9.52, 6.38, 1556.0,
    627.0, 528.0, 305.0, 185.0, 134.0, 94.6, 64.3, 3897.0, 2221.0, 1383.0,
    1044.0, 832.0, 602.0, 552.0, 482.0, 408.0, 373.0, 253.0, 284.0, 498.0,
    354.0, 246.0, 210.0, 162.0, 129.6, 4691.0, 3170.0, 1968.58, 1677.91,
    1263.61, 1028.73, 1390.87, 609.75, 469.0, 157.5, 339.0, 452.0, 707.05,
    587.42, 459.32, 396.0, 385.0, 285.9, 6846.0, 5727.0, 3884.5, 3708.33,
    3911.84, 3908.75, 3847.68, 3708.69, 3511.71, 2781.53, 3124.41, 2984.29,
    2839.95, 2724.12, 2576.78, 2387.53, 2371.8, 1274.8, 1019.92, 847.93,
    710.2, 596.67, 359.1, 347.1, 298.0, 392.0, 717.44, 697.0, 571.0, 530.92,
    457.53, 390.63, 4224.44, 4851.32, 3604.41, 4047.54, 2876.77, 2375.89,
    3102.12, 2820.47, 2794.0, 3150.95, 2756.0, 2702.57, 2626.59, 2548.62,
    2468.69, 2386.8,
]
if len(_ALPHAS) != len(_C6_COEF):
    raise RuntimeError("TS–QDO _ALPHAS and _C6_COEF must have equal length")
MAX_ZA_TSQDO = len(_ALPHAS)  # Nobelium; no free-atom refs beyond this


class TSQDODispersionEnergyLayer(BaseFFLayer):
    """TS + vdW-QDO dispersion with Hirshfeld ratios (SO3LR)."""

    def __init__(
        self,
        dispersion_energy_scale: float = 1.2,
        cutoff_lr: Optional[float] = None,
        cutoff_lr_damping: Optional[float] = None,
        neighborlist_format_lr: Literal["sparse", "ordered_sparse"] = "sparse",
        Hartree_in_E: float = 1,
        Bohr_in_R: float = 0.5291772105638411,
        eps: float = 1e-8,
    ) -> None:
        super().__init__(
            input_fields={"Za", "ha", "Dij_lr", "idx_i", "idx_j"},
            output_fields={"E_disp_a"},
        )
        if neighborlist_format_lr not in {"sparse", "ordered_sparse"}:
            raise ValueError(
                "neighborlist_format_lr must be 'sparse' or 'ordered_sparse'"
            )
        if cutoff_lr is not None and cutoff_lr_damping is None:
            raise ValueError(
                "cutoff_lr_damping is required when cutoff_lr is set "
                f"(got cutoff_lr={cutoff_lr})"
            )
        if eps <= 0:
            raise ValueError(f"eps must be positive, got {eps}")
        self.gamma_scale = float(dispersion_energy_scale)
        self.cutoff_lr = cutoff_lr
        self.cutoff_lr_damping = cutoff_lr_damping
        self.Hartree_in_E = float(Hartree_in_E)
        self.Bohr_in_R = float(Bohr_in_R)
        # HirshfeldReadout uses abs (ha≥0) but not strict positivity; ha=0 → 0/0 in C6 mixing.
        self.eps = float(eps)
        self.pair_factor = 0.5 if neighborlist_format_lr == "sparse" else 1.0
        self._switch = CUTOFF_REGISTER["smooth"]
        self.register_buffer(
            "alphas", torch.tensor(_ALPHAS, dtype=torch.float64), persistent=False
        )
        self.register_buffer(
            "c6_coef", torch.tensor(_C6_COEF, dtype=torch.float64), persistent=False
        )

    def _check_za(self, Za: Tensor) -> None:
        """Reject Z outside free-atom table (avoids silent CUDA OOB)."""
        if Za.numel() == 0:
            return
        if needs_device_check(Za):
            torch._assert_async(((Za >= 1) & (Za <= MAX_ZA_TSQDO)).all(),
                                f"TS–QDO free-atom tables cover Z=1..{MAX_ZA_TSQDO}")
            return
        if Za.is_cuda:
            z_min, z_max = torch.stack(torch.aminmax(Za)).tolist()
        else:
            z_min, z_max = int(Za.min()), int(Za.max())
        if z_min < 1 or z_max > MAX_ZA_TSQDO:
            raise ValueError(
                f"TS–QDO free-atom tables cover Z=1..{MAX_ZA_TSQDO}; "
                f"got Za in [{z_min}, {z_max}]. "
                "SO3LR embeddings may use max_Za=118, but dispersion is "
                "undefined for Z>102 without additional reference data."
            )

    def _atomic_parameters(self, Za: Tensor, ha: Tensor) -> tuple[Tensor, Tensor]:
        self._check_za(Za)
        dtype = ha.dtype
        # Floor ha so C6 mixing denominator cannot vanish (abs readout can hit 0).
        ha = ha.clamp_min(self.eps)
        alphas = self.alphas.to(device=ha.device, dtype=dtype)
        c6 = self.c6_coef.to(device=ha.device, dtype=dtype)
        species = Za - 1
        polarizability = alphas[species] * ha
        atomic_c6 = c6[species] * ha.square()
        return polarizability, atomic_c6

    def _mixing(self, polarizability, atomic_c6, idx_i, idx_j):
        alpha_i, alpha_j = polarizability[idx_i], polarizability[idx_j]
        c6_i, c6_j = atomic_c6[idx_i], atomic_c6[idx_j]
        alpha_ij = 0.5 * (alpha_i + alpha_j)
        den = alpha_i.square() * c6_j + alpha_j.square() * c6_i
        c6_ij = (
            2.0 * c6_i * c6_j * alpha_i * alpha_j / den.clamp_min(self.eps)
        )
        return alpha_ij, c6_ij

    @staticmethod
    def _gamma_cubic_fit(alpha: Tensor) -> Tensor:
        return TSQDODispersionEnergyLayer._gamma_from_root(alpha ** (1.0 / 7.0))

    @staticmethod
    def _gamma_from_root(root: Tensor) -> Tensor:
        # Share alpha**(1/7) with the damping radius. Scalar literals avoid
        # four host-to-device transfers for every pair tile.
        vdW = (_FINE_STRUCTURE ** (-4.0 / 21.0)) * root
        sigma = -0.00078893 * vdW.pow(3) + 0.04125273 * vdW.square() + 0.24428889 * vdW - 0.00433008
        return 0.5 / sigma.square()

    def get_E_disp_a(
        self, Za: Tensor, ha: Tensor, Dij_lr: Tensor, idx_i: Tensor, idx_j: Tensor
    ) -> Tensor:
        if ha.dim() > 1:
            ha = ha.squeeze(-1)
        parameters = self._atomic_parameters(Za, ha)
        r = Dij_lr.reshape(-1)
        limit = md_edge_limit(idx_i.numel())
        if limit:
            return sparse_pair_tiles(self._pair_energy, r, idx_i, idx_j, parameters, limit)
        return self._pair_energy(r, idx_i, idx_j, *parameters)

    def _pair_energy(self, r, idx_i, idx_j, polarizability, atomic_c6):
        alpha_ij, c6_ij = self._mixing(polarizability, atomic_c6, idx_i, idx_j)
        root = alpha_ij ** (1.0 / 7.0)
        gamma = self._gamma_from_root(root)
        r_au = r / self.Bohr_in_R
        c8 = 5.0 / gamma * c6_ij
        c10 = 245.0 / 8.0 / gamma.square() * c6_ij
        p = self.gamma_scale * 2.0 * 2.54 * root
        # v is in Hartree; scale to dataset energy units via Hartree_in_E.
        v = (
            -c6_ij / (r_au.pow(6) + p.pow(6))
            - c8 / (r_au.pow(8) + p.pow(8))
            - c10 / (r_au.pow(10) + p.pow(10))
        )
        edge = self.pair_factor * v * self.Hartree_in_E
        if self.cutoff_lr is not None:
            w = self._switch(
                r,
                float(self.cutoff_lr),
                float(self.cutoff_lr) - float(self.cutoff_lr_damping),
            )
            edge = edge * torch.where(r > 0, w, torch.zeros_like(w))
        return scatter_sum(edge, idx_i, len(polarizability))
