"""Radial kernels shared by local spherical convolutions and recipe programs."""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch import Tensor


class DynamicRadialDegreeMixer(nn.Module):
    """Edge-conditioned degree mixer on m-major ``(E, D_m, C)`` features.

    Matches deepmd ``degree_channel`` with optional low-rank channel factorization:
    kernels are produced from the m=0 radial slice ``(E, (lmax+1), C)``.
    """

    def __init__(
        self,
        lmax: int,
        mmax: int,
        channels: int,
        mode: str = "degree_channel",
        rank: int = 1,
    ) -> None:
        super().__init__()
        self.lmax = int(lmax)
        self.mmax = int(mmax)
        self.channels = int(channels)
        self.mode = str(mode).lower()
        self.rank = int(rank)
        if self.mode not in {"degree", "degree_channel"}:
            raise ValueError("`mode` must be 'degree' or 'degree_channel'")
        if self.rank < 0:
            raise ValueError("`rank` must be non-negative")

        self.reduced_dim = (self.lmax + 1) + sum(
            2 * (self.lmax - m + 1) for m in range(1, self.mmax + 1)
        )
        self.degree_kernel_size = sum(
            (self.lmax - m + 1) ** 2 for m in range(self.mmax + 1)
        )
        self.input_dim = (self.lmax + 1) * self.channels
        if self.mode == "degree":
            proj_out = self.degree_kernel_size
        elif self.rank > 0:
            proj_out = self.degree_kernel_size * self.rank
        else:
            proj_out = self.degree_kernel_size * self.channels

        self.weight = nn.Parameter(torch.empty(self.input_dim, proj_out))
        nn.init.xavier_uniform_(self.weight)
        if self.mode == "degree_channel" and self.rank > 0:
            self.channel_basis = nn.Parameter(torch.empty(self.rank, self.channels))
            nn.init.xavier_uniform_(self.channel_basis)
        else:
            self.register_parameter("channel_basis", None)

        compact_idx, dense_idx = self._build_dense_scatter_indices()
        self.register_buffer(
            "kernel_compact_index", torch.as_tensor(compact_idx, dtype=torch.long)
        )
        self.register_buffer(
            "kernel_dense_index", torch.as_tensor(dense_idx, dtype=torch.long)
        )

    def _build_dense_scatter_indices(self) -> Tuple[np.ndarray, np.ndarray]:
        compact_indices: List[int] = []
        dense_indices: List[int] = []
        compact_offset = 0
        reduced_dim = self.reduced_dim

        def append_block(start_in: int, start_out: int, num_l: int) -> None:
            nonlocal compact_offset
            for l_in in range(num_l):
                for l_out in range(num_l):
                    compact_indices.append(compact_offset + l_in * num_l + l_out)
                    dense_indices.append(
                        (start_out + l_out) * reduced_dim + start_in + l_in
                    )

        num_l0 = self.lmax + 1
        append_block(0, 0, num_l0)
        compact_offset += num_l0 * num_l0
        offset = num_l0
        for m in range(1, self.mmax + 1):
            num_l = self.lmax - m + 1
            neg_start = offset
            pos_start = offset + num_l
            append_block(neg_start, neg_start, num_l)
            append_block(pos_start, pos_start, num_l)
            compact_offset += num_l * num_l
            offset += 2 * num_l
        return (
            np.asarray(compact_indices, dtype=np.int64),
            np.asarray(dense_indices, dtype=np.int64),
        )

    def forward(self, x_local: Tensor, radial_feat: Tensor) -> Tensor:
        """``x_local`` / ``radial_feat``: ``(E, D_m, C)``."""
        if x_local.shape != radial_feat.shape:
            raise ValueError("`x_local` and `radial_feat` must have the same shape")
        if x_local.shape[1] != self.reduced_dim or x_local.shape[2] != self.channels:
            raise ValueError("Input shape is incompatible with this mixer")

        return self._mix_m0(x_local, radial_feat[:, : self.lmax + 1, :])

    def _mix_m0(self, x_local: Tensor, radial_m0: Tensor, *, basis_applied: bool = False) -> Tensor:
        kernel_flat = radial_m0.reshape(x_local.shape[0], self.input_dim) @ self.weight

        if self.mode == "degree" or basis_applied:
            kernel = self._scatter_degree_kernel(kernel_flat)
            return torch.matmul(kernel, x_local)

        if self.rank > 0:
            compact = kernel_flat.reshape(
                x_local.shape[0], self.degree_kernel_size, self.rank
            )
            return self._mix_rank_compact(compact, x_local)

        compact = kernel_flat.reshape(
            x_local.shape[0], self.degree_kernel_size, self.channels
        )
        kernel = self._scatter_channel_kernel(compact)
        return (kernel * x_local[:, None, :, :]).sum(dim=2)

    def _scatter_degree_kernel(self, compact: Tensor) -> Tensor:
        n_edge = compact.shape[0]
        source = compact.index_select(1, self.kernel_compact_index)
        dense = torch.zeros(
            self.reduced_dim * self.reduced_dim,
            n_edge,
            dtype=compact.dtype,
            device=compact.device,
        )
        dense.index_add_(0, self.kernel_dense_index, source.transpose(0, 1))
        return dense.transpose(0, 1).reshape(
            n_edge, self.reduced_dim, self.reduced_dim
        )

    def _scatter_rank_kernel(self, compact: Tensor) -> Tensor:
        n_edge = compact.shape[0]
        source = compact.index_select(1, self.kernel_compact_index)
        dense = torch.zeros(
            self.reduced_dim * self.reduced_dim,
            n_edge,
            self.rank,
            dtype=compact.dtype,
            device=compact.device,
        )
        dense.index_add_(0, self.kernel_dense_index, source.permute(1, 0, 2))
        return dense.permute(1, 0, 2).reshape(
            n_edge, self.reduced_dim, self.reduced_dim, self.rank
        )

    def _scatter_channel_kernel(self, compact: Tensor) -> Tensor:
        n_edge = compact.shape[0]
        source = compact.index_select(1, self.kernel_compact_index)
        dense = torch.zeros(
            self.reduced_dim * self.reduced_dim,
            n_edge,
            self.channels,
            dtype=compact.dtype,
            device=compact.device,
        )
        dense.index_add_(0, self.kernel_dense_index, source.permute(1, 0, 2))
        return dense.permute(1, 0, 2).reshape(
            n_edge, self.reduced_dim, self.reduced_dim, self.channels
        )

    def _mix_rank_compact(self, compact: Tensor, x_local: Tensor) -> Tensor:
        kernel = self._scatter_rank_kernel(compact)
        kernel_or = kernel.permute(0, 1, 3, 2).reshape(
            x_local.shape[0], self.reduced_dim * self.rank, self.reduced_dim
        )
        mixed = torch.matmul(kernel_or, x_local)
        mixed = mixed.reshape(
            x_local.shape[0], self.reduced_dim, self.rank, self.channels
        )
        return (mixed * self.channel_basis.view(1, 1, self.rank, self.channels)).sum(
            dim=2
        )
