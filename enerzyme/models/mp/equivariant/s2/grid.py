"""Unified e3nn lat–long S² grid projector (flat layout).

Replaces the former ``SO3_Grid`` (eSCN / EquiformerV2, lazy ``[B,A,I]``) and
``SO3GridResolved`` (EquiformerV3, eager flat) with one class that always
registers flat buffers ``(G, D)`` / ``(D, G)`` and implements
:class:`~enerzyme.models.mp.equivariant.s2.projector.S2GridProjector`.
"""

from __future__ import annotations

import copy
import math

import torch
from e3nn.o3 import FromS2Grid, ToS2Grid
from torch import Tensor, nn

from ..so2.coefficient_mapping import CoefficientMapping
from ..rotation.fused import CoefficientMappingModule


def _weighted_dual(samples: Tensor, beta: Tensor) -> Tensor:
    """Analysis table on an even equiangular latitude grid, before order rescaling.

    The latitude quadrature diagonalizes the sampled harmonics' Gram
    matrix. Normalizing each column cancels the common integration
    constant and accommodates both integral and component normalization.
    Keep the trigonometric sums in the table dtype, including the odd modes.
    """
    odd = torch.arange(1, len(beta), 2, device=beta.device, dtype=beta.dtype)
    weights = beta.sin() * ((beta[:, None] * odd).sin() / odd).sum(-1)
    weighted = samples * weights[:, None, None]
    return weighted / (samples * weighted).sum(dim=(0, 1))


class SO3Grid(nn.Module):
    """Project between SH coeffs and an e3nn lat–long S² grid (flat).

    Parameters
    ----------
    lmax : int
        Maximum spherical degree.
    mmax : int
        Maximum order retained after masking the coefficients.
    normalization : str
        Normalization for e3nn's ``ToS2Grid`` and ``FromS2Grid``.
    resolution : int, optional
        Use this many grid points along both latitude and longitude.
    resolution_list : sequence of int, optional
        Latitude and longitude counts. These take precedence over ``resolution``.
    rescale_by_mmax : bool, optional
        Rescale high-degree columns. The default enables rescaling when
        ``lmax != mmax``.
    use_m_primary : bool
        Remap the coefficient axis with EquiformerV3's ``to_m`` ordering.
    persistent : bool
        Include the fixed quadrature matrices in the checkpoint.
    table_dtype : torch.dtype, optional
        Use torch.float64 for a double quadrature and weighted dual, or
        torch.float32 to reproduce legacy tables regardless of parameter dtype.
    """

    def __init__(
        self,
        lmax: int,
        mmax: int,
        *,
        normalization: str = "component",
        resolution: int | None = None,
        resolution_list: list[int] | None = None,
        rescale_by_mmax: bool | None = None,
        use_m_primary: bool = False,
        persistent: bool = True,
        table_dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.lmax = int(lmax)
        self.mmax = int(mmax)
        self.normalization = normalization
        self.use_m_primary = bool(use_m_primary)
        if rescale_by_mmax is None:
            rescale_by_mmax = self.lmax != self.mmax
        self.rescale_by_mmax = bool(rescale_by_mmax)

        self.lat_resolution = 2 * (self.lmax + 1)
        if self.lmax == self.mmax:
            self.long_resolution = 2 * (self.mmax + 1) + 1
        else:
            self.long_resolution = 2 * self.mmax + 1
        if resolution is not None:
            self.lat_resolution = int(resolution)
            self.long_resolution = int(resolution)
        if resolution_list is not None:
            resolution_list = copy.deepcopy(resolution_list)
            if len(resolution_list) != 2:
                raise ValueError(
                    f"resolution_list must be [lat, long], got {resolution_list}"
                )
            self.lat_resolution = int(resolution_list[0])
            self.long_resolution = int(resolution_list[1])

        if table_dtype not in (None, torch.float32, torch.float64):
            raise ValueError("table_dtype must be torch.float32, torch.float64 or None")
        if table_dtype == torch.float64:
            if (self.lat_resolution % 2 or self.lat_resolution < 2 * (self.lmax + 1)
                    or self.long_resolution <= 2 * self.mmax):
                raise ValueError("double tables need even latitude >= 2(lmax+1) and longitude > 2*mmax")

        # Used by multi-resolution embedding.to_grid / _from_grid coeff slicing.
        self.mapping = CoefficientMapping(
            [self.lmax], [self.lmax], torch.device("cpu")
        )

        mapping = CoefficientMappingModule(
            lmax=self.lmax, mmax=self.lmax, use_rotate_inv_rescale=False
        )
        to_grid = ToS2Grid(
            self.lmax,
            (self.lat_resolution, self.long_resolution),
            normalization=normalization,
            dtype=table_dtype,
            device="cpu",
        )
        to_grid_mat = torch.einsum(
            "mbi,am->bai", to_grid.shb, to_grid.sha
        ).detach()
        kept = mapping.coefficient_idx(self.lmax, self.mmax)
        if table_dtype == torch.float64:
            # Drop unresolved orders before normalizing columns. At small
            # mmax the longitude grid need only resolve the retained pairs.
            to_grid_mat = to_grid_mat[:, :, kept]
            from_grid_mat = _weighted_dual(to_grid_mat, to_grid.betas)
        else:
            from_grid = FromS2Grid(
                (self.lat_resolution, self.long_resolution),
                self.lmax,
                normalization=normalization,
                device="cpu",
                dtype=table_dtype,
            )
            from_grid_mat = torch.einsum("am,mbi->bai", from_grid.sha, from_grid.shb).detach()
            to_grid_mat = to_grid_mat[:, :, kept]
            from_grid_mat = from_grid_mat[:, :, kept]
        if self.rescale_by_mmax and self.lmax != self.mmax:
            start = (self.mmax + 1) ** 2
            width = 2 * self.mmax + 1
            for degree in range(self.mmax + 1, self.lmax + 1):
                factor = math.sqrt((2 * degree + 1) / width)
                to_grid_mat[:, :, start : start + width] *= factor
                from_grid_mat[:, :, start : start + width] *= factor
                start += width

        to_grid_mat = to_grid_mat.flatten(0, 1)
        from_grid_mat = from_grid_mat.flatten(0, 1).permute(1, 0)

        if self.use_m_primary:
            to_m = CoefficientMappingModule(self.lmax, self.mmax, False).to_m.to(to_grid_mat)
            to_grid_mat = torch.einsum("ai,ji->aj", to_grid_mat, to_m)
            from_grid_mat = torch.einsum("ia,ji->ja", from_grid_mat, to_m)

        self.register_buffer("to_grid_mat", to_grid_mat, persistent=persistent)
        self.register_buffer("from_grid_mat", from_grid_mat, persistent=persistent)
        self.grid_size = int(to_grid_mat.shape[0])
        self.n_coeff = int(to_grid_mat.shape[1])

    def get_to_grid_mat(self, device: torch.device | None = None) -> Tensor:
        mat = self.to_grid_mat
        return mat if device is None else mat.to(device=device)

    def get_from_grid_mat(self, device: torch.device | None = None) -> Tensor:
        mat = self.from_grid_mat
        return mat if device is None else mat.to(device=device)

    def to_grid(self, embedding: Tensor) -> Tensor:
        """``(N, D, C)`` → ``(N, G, C)``."""
        return torch.einsum(
            "aj,njc->nac",
            self.to_grid_mat.to(embedding),
            embedding,
        )

    def from_grid(self, grid: Tensor) -> Tensor:
        """``(N, G, C)`` → ``(N, D, C)``."""
        return torch.einsum(
            "ja,nac->njc",
            self.from_grid_mat.to(grid),
            grid,
        )

    def extra_repr(self) -> str:
        return (
            f"lmax={self.lmax}, mmax={self.mmax}, "
            f"lat_resolution={self.lat_resolution}, "
            f"long_resolution={self.long_resolution}, "
            f"normalization={self.normalization!r}, "
            f"rescale_by_mmax={self.rescale_by_mmax}, "
            f"use_m_primary={self.use_m_primary}"
        )


# Legacy aliases (same class).
SO3_Grid = SO3Grid
SO3GridResolved = SO3Grid


def build_so3_grid_table(
    lmax_max: int,
    *,
    normalization: str = "component",
    resolution: int | None = None,
    resolution_list: list[int] | None = None,
    rescale_by_mmax: bool | None = None,
    use_m_primary: bool = False,
    persistent: bool = True,
) -> nn.ModuleList:
    """Square ``ModuleList[l][m]`` of :class:`SO3Grid` for eSCN / EquiformerV2."""
    table = nn.ModuleList()
    for lval in range(int(lmax_max) + 1):
        row = nn.ModuleList()
        for mval in range(int(lmax_max) + 1):
            row.append(
                SO3Grid(
                    lval,
                    mval,
                    normalization=normalization,
                    resolution=resolution,
                    resolution_list=resolution_list,
                    rescale_by_mmax=rescale_by_mmax,
                    use_m_primary=use_m_primary,
                    persistent=persistent,
                )
            )
        table.append(row)
    return table
