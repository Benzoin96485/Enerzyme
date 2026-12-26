"""Spherical harmonic channel embeddings with Wigner rotate helpers.

Adapted from fairchem v1 eSCN (Passaro & Zitnick, 2023; MIT license).
"""

from __future__ import annotations

import torch


class SO3_Embedding(torch.nn.Module):
    """Container for multi-resolution spherical harmonic node / edge features.

    Args:
        length: Number of nodes (or edges after expand).
        lmax_list: Maximum degree ``l`` per resolution.
        num_channels: Number of spherical channels.
        device: Device for the embedding tensor.
        dtype: Dtype for the embedding tensor.
    """

    def __init__(
        self,
        length: int,
        lmax_list: list[int],
        num_channels: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.num_channels = num_channels
        self.device = device
        self.dtype = dtype
        self.num_resolutions = len(lmax_list)

        self.num_coefficients = 0
        for i in range(self.num_resolutions):
            self.num_coefficients = self.num_coefficients + int((lmax_list[i] + 1) ** 2)

        embedding = torch.zeros(
            length,
            self.num_coefficients,
            self.num_channels,
            device=self.device,
            dtype=self.dtype,
        )

        self.set_embedding(embedding)
        self.set_lmax_mmax(lmax_list, lmax_list.copy())

    def clone(self) -> SO3_Embedding:
        clone = SO3_Embedding(
            0,
            self.lmax_list.copy(),
            self.num_channels,
            self.device,
            self.dtype,
        )
        clone.set_embedding(self.embedding.clone())
        return clone

    def set_embedding(self, embedding: torch.Tensor) -> None:
        self.length = len(embedding)
        self.embedding = embedding

    def set_lmax_mmax(self, lmax_list: list[int], mmax_list: list[int]) -> None:
        self.lmax_list = lmax_list
        self.mmax_list = mmax_list

    def _expand_edge(self, edge_index: torch.Tensor) -> None:
        embedding = self.embedding[edge_index]
        self.set_embedding(embedding)

    def expand_edge(self, edge_index: torch.Tensor) -> SO3_Embedding:
        x_expand = SO3_Embedding(
            0,
            self.lmax_list.copy(),
            self.num_channels,
            self.device,
            self.dtype,
        )
        x_expand.set_embedding(self.embedding[edge_index])
        return x_expand

    def _reduce_edge(self, edge_index: torch.Tensor, num_nodes: int) -> None:
        new_embedding = torch.zeros(
            num_nodes,
            self.num_coefficients,
            self.num_channels,
            device=self.embedding.device,
            dtype=self.embedding.dtype,
        )
        new_embedding.index_add_(0, edge_index, self.embedding)
        self.set_embedding(new_embedding)

    def _m_primary(self, mapping) -> None:
        to_m = mapping.to_m.to(dtype=self.embedding.dtype, device=self.embedding.device)
        self.embedding = torch.einsum("nac,ba->nbc", self.embedding, to_m)

    def _l_primary(self, mapping) -> None:
        to_m = mapping.to_m.to(dtype=self.embedding.dtype, device=self.embedding.device)
        self.embedding = torch.einsum("nac,ab->nbc", self.embedding, to_m)

    def _single_rotation(self, rotation, width):
        # A native bmm produces fresh storage. A custom rotation may return
        # its input, and cat with the empty seed can promote the result.
        if (torch.compiler.is_compiling() or torch.jit.is_tracing()
                or self.num_resolutions != 1 or type(width) is not int
                or type(self.embedding) is not torch.Tensor or self.embedding.layout != torch.strided
                or self.embedding.device.type != "cpu" or self.embedding.device != self.device
                or self.embedding.ndim != 3 or self.embedding.shape[1] != width
                or self.embedding.dtype != self.dtype or self.dtype not in (torch.float32, torch.float64)
                or torch.is_autocast_enabled("cpu")):
            return False
        from ..rotation.so3_rotation import DegreeRotation, SO3_Rotation

        return (type(rotation) in (DegreeRotation, SO3_Rotation)
                and "rotate" not in vars(rotation) and "rotate_inv" not in vars(rotation))

    def _rotate(self, SO3_rotation, lmax_list: list[int], mmax_list: list[int]) -> None:
        embedding_rotate = torch.tensor([], device=self.device, dtype=self.dtype)

        offset = 0
        for i in range(self.num_resolutions):
            num_coefficients = int((self.lmax_list[i] + 1) ** 2)
            rotation = SO3_rotation[i]
            if self._single_rotation(rotation, num_coefficients):
                embedding_rotate = rotation.rotate(self.embedding, lmax_list[i], mmax_list[i])
                break
            embedding_i = self.embedding[:, offset : offset + num_coefficients]
            embedding_rotate = torch.cat(
                [
                    embedding_rotate,
                    rotation.rotate(embedding_i, lmax_list[i], mmax_list[i]),
                ],
                dim=1,
            )
            offset = offset + num_coefficients

        self.embedding = embedding_rotate
        self.set_lmax_mmax(lmax_list.copy(), mmax_list.copy())

    def _rotate_inv(self, SO3_rotation, mappingReduced) -> None:
        embedding_rotate = torch.tensor([], device=self.device, dtype=self.dtype)

        offset = 0
        for i in range(self.num_resolutions):
            num_coefficients = mappingReduced.resolution_sizes[i]
            rotation = SO3_rotation[i]
            if self._single_rotation(rotation, num_coefficients):
                embedding_rotate = rotation.rotate_inv(self.embedding, self.lmax_list[i], self.mmax_list[i])
                break
            embedding_i = self.embedding[:, offset : offset + num_coefficients]
            embedding_rotate = torch.cat(
                [
                    embedding_rotate,
                    rotation.rotate_inv(
                        embedding_i, self.lmax_list[i], self.mmax_list[i]
                    ),
                ],
                dim=1,
            )
            offset = offset + num_coefficients

        self.embedding = embedding_rotate

        for i in range(self.num_resolutions):
            self.mmax_list[i] = int(self.lmax_list[i])

        self.set_lmax_mmax(self.lmax_list, self.mmax_list)

    def _grid_act(self, SO3_grid, act, mappingReduced) -> None:
        offset = 0
        for i in range(self.num_resolutions):
            num_coefficients = mappingReduced.resolution_sizes[i]
            x_res = self.embedding[:, offset : offset + num_coefficients].contiguous()
            grid_i = SO3_grid[self.lmax_list[i]][self.mmax_list[i]]
            x_grid = act(grid_i.to_grid(x_res))
            self.embedding[:, offset : offset + num_coefficients] = grid_i.from_grid(
                x_grid
            )
            offset = offset + num_coefficients

    def to_grid(self, SO3_grid, lmax: int = -1) -> torch.Tensor:
        """Project multi-resolution coeffs to a flat S² grid ``(N, G, C_tot)``."""
        if lmax == -1:
            lmax = max(self.lmax_list)

        to_grid_mat_lmax = SO3_grid[lmax][lmax].get_to_grid_mat(self.device)
        grid_mapping = SO3_grid[lmax][lmax].mapping

        offset = 0
        parts = []
        for i in range(self.num_resolutions):
            num_coefficients = int((self.lmax_list[i] + 1) ** 2)
            x_res = self.embedding[:, offset : offset + num_coefficients].contiguous()
            coeff_idx = grid_mapping.coefficient_idx(
                self.lmax_list[i], self.lmax_list[i]
            ).to(device=to_grid_mat_lmax.device)
            to_grid_mat = to_grid_mat_lmax[:, coeff_idx].to(dtype=x_res.dtype)
            parts.append(torch.einsum("aj,njc->nac", to_grid_mat, x_res))
            offset = offset + num_coefficients

        return torch.cat(parts, dim=2)

    def _from_grid(self, x_grid: torch.Tensor, SO3_grid, lmax: int = -1) -> None:
        if lmax == -1:
            lmax = max(self.lmax_list)

        from_grid_mat_lmax = SO3_grid[lmax][lmax].get_from_grid_mat(self.device)
        grid_mapping = SO3_grid[lmax][lmax].mapping

        offset = 0
        offset_channel = 0
        for i in range(self.num_resolutions):
            coeff_idx = grid_mapping.coefficient_idx(
                self.lmax_list[i], self.lmax_list[i]
            ).to(device=from_grid_mat_lmax.device)
            from_grid_mat = from_grid_mat_lmax[coeff_idx, :].to(dtype=x_grid.dtype)
            x_res = torch.einsum(
                "ja,nac->njc",
                from_grid_mat,
                x_grid[
                    :,
                    :,
                    offset_channel : offset_channel + self.num_channels,
                ],
            )
            num_coefficients = int((self.lmax_list[i] + 1) ** 2)
            self.embedding[:, offset : offset + num_coefficients] = x_res
            offset = offset + num_coefficients
            offset_channel = offset_channel + self.num_channels
