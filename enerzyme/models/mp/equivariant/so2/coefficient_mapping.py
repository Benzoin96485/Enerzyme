"""Coefficient indexing helpers for spherical harmonic embeddings (l <-> m).

Adapted from fairchem v1 eSCN (Passaro & Zitnick, 2023; MIT license).
``get_rotate_inv_rescale`` follows EquiformerV2 (Liao et al., ICLR 2024).
"""

from __future__ import annotations

import math

import torch

from ..sph.embedding import SO3_Embedding
from .utils import order_permutation


def reorder_embedding(x, mapping, *, to_degree: bool):
    """Permute a native embedding without multiplying by a dense one-hot matrix.

    Preserve the embedding's own conversion for custom implementations, old
    pickles and autocast, where einsum can change the output dtype.
    """
    if (
        type(x) is SO3_Embedding
        and type(mapping) is CoefficientMapping
        and hasattr(mapping, "order_index")
        and x.embedding.device.type in ("cpu", "cuda")
        and not torch.is_autocast_enabled(x.embedding.device.type)
        and x.embedding.size(1) == mapping.order_index.numel()
    ):
        index = mapping.degree_index if to_degree else mapping.order_index
        x.embedding = x.embedding.index_select(1, index.to(x.embedding.device))
    elif to_degree:
        x._l_primary(mapping)
    else:
        x._m_primary(mapping)


class CoefficientMapping:
    """Maps between degree-major and order-major layouts of SH coefficients.

    Args:
        lmax_list: Maximum degree ``l`` for each resolution.
        mmax_list: Maximum order ``m`` for each resolution.
        device: Device for index tensors.
    """

    def __init__(
        self,
        lmax_list: list[int],
        mmax_list: list[int],
        device: torch.device,
    ) -> None:
        self.lmax_list = lmax_list
        self.mmax_list = mmax_list
        self.num_resolutions = len(lmax_list)
        self.device = device

        self.l_harmonic = torch.tensor([], device=self.device).long()
        self.m_harmonic = torch.tensor([], device=self.device).long()
        self.m_complex = torch.tensor([], device=self.device).long()

        resolution_sizes = []
        offset = 0
        for i in range(self.num_resolutions):
            for lval in range(self.lmax_list[i] + 1):
                mmax = min(self.mmax_list[i], lval)
                m = torch.arange(-mmax, mmax + 1, device=self.device).long()
                self.m_complex = torch.cat([self.m_complex, m], dim=0)
                self.m_harmonic = torch.cat(
                    [self.m_harmonic, torch.abs(m).long()], dim=0
                )
                self.l_harmonic = torch.cat(
                    [self.l_harmonic, m.fill_(lval).long()], dim=0
                )
            resolution_sizes.append(len(self.l_harmonic) - offset)
            offset = len(self.l_harmonic)

        self.resolution_sizes = tuple(resolution_sizes)
        self.res_size = torch.tensor(self.resolution_sizes, dtype=torch.long, device=self.device)

        num_coefficients = len(self.l_harmonic)
        self.to_m = torch.zeros(
            [num_coefficients, num_coefficients], device=self.device
        )
        self.order_index, self.degree_index = order_permutation(self.m_complex)
        self.to_m.scatter_(1, self.order_index[:, None], 1.)
        self.order_sizes = tuple(
            sum(max(0, degree + 1 - m) for degree, limit in zip(lmax_list, mmax_list) if limit >= m)
            for m in range(max(self.mmax_list) + 1)
        )
        self.m_size = torch.tensor(self.order_sizes, dtype=torch.long, device=self.device)
        self.to_m = self.to_m.detach()

        self._lmax_cache = None
        self._mmax_cache = None
        self._mask_indices_cache = None
        self._rotate_inv_rescale_cache = None

    def complex_idx(self, m: int, lmax: int = -1):
        """Return masks for real / imaginary coefficients of order ``m``."""
        if lmax == -1:
            lmax = max(self.lmax_list)

        indices = torch.arange(len(self.l_harmonic), device=self.device)
        mask_r = torch.bitwise_and(self.l_harmonic.le(lmax), self.m_complex.eq(m))
        mask_idx_r = torch.masked_select(indices, mask_r)

        mask_idx_i = torch.tensor([], device=self.device).long()
        if m != 0:
            mask_i = torch.bitwise_and(self.l_harmonic.le(lmax), self.m_complex.eq(-m))
            mask_idx_i = torch.masked_select(indices, mask_i)

        return mask_idx_r, mask_idx_i

    def coefficient_idx(self, lmax: int, mmax: int) -> torch.Tensor:
        """Return indices of coefficients with degree ≤ ``lmax`` and order ≤ ``mmax``."""
        if (
            self._lmax_cache is not None
            and self._mmax_cache is not None
            and self._lmax_cache == lmax
            and self._mmax_cache == mmax
            and self._mask_indices_cache is not None
        ):
            return self._mask_indices_cache

        mask = torch.bitwise_and(self.l_harmonic.le(lmax), self.m_harmonic.le(mmax))
        indices = torch.arange(len(mask), device=self.device)
        mask_indices = torch.masked_select(indices, mask)
        self._lmax_cache, self._mmax_cache = lmax, mmax
        self._mask_indices_cache = mask_indices
        self._rotate_inv_rescale_cache = None
        return mask_indices

    def get_rotate_inv_rescale(self, lmax: int, mmax: int, *, dtype=None) -> torch.Tensor:
        """Rescale for rotate-back when only ``m ≤ mmax`` components were used.

        Identity (ones) when ``mmax >= lmax``. Required by EquiformerV2 when
        ``mmax < lmax``; eSCN defaults use ``mmax == lmax`` so this is a no-op.
        """
        if (
            self._lmax_cache is not None
            and self._mmax_cache is not None
            and self._lmax_cache == lmax
            and self._mmax_cache == mmax
            and self._rotate_inv_rescale_cache is not None
            and (dtype is None or self._rotate_inv_rescale_cache.dtype == dtype)
        ):
            return self._rotate_inv_rescale_cache

        mask_indices = self.coefficient_idx(lmax, mmax)
        rotate_inv_rescale = torch.ones(
            (1, (lmax + 1) ** 2, (lmax + 1) ** 2), device=self.device, dtype=dtype
        )
        for lval in range(lmax + 1):
            if lval <= mmax:
                continue
            start_idx = lval**2
            length = 2 * lval + 1
            rescale_factor = math.sqrt(length / (2 * mmax + 1))
            rotate_inv_rescale[
                :, start_idx : (start_idx + length), start_idx : (start_idx + length)
            ] = rescale_factor
        rotate_inv_rescale = rotate_inv_rescale[:, :, mask_indices]
        self._rotate_inv_rescale_cache = rotate_inv_rescale
        return rotate_inv_rescale

    def to(self, device: torch.device) -> "CoefficientMapping":
        """Move index buffers in place. Callers share this object across layers."""
        device = torch.device(device)
        if self.device == device:
            return self
        self.device = device
        self.l_harmonic = self.l_harmonic.to(device)
        self.m_harmonic = self.m_harmonic.to(device)
        self.m_complex = self.m_complex.to(device)
        if hasattr(self, "order_index"):
            self.order_index = self.order_index.to(device)
            self.degree_index = self.degree_index.to(device)
        self.res_size = self.res_size.to(device)
        self.to_m = self.to_m.to(device)
        self.m_size = self.m_size.to(device)
        self._mask_indices_cache = None
        self._rotate_inv_rescale_cache = None
        return self
