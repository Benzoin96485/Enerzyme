# SPDX-License-Identifier: MIT
# Adapted from fairchem AllScAIP (https://github.com/FAIR-Chem/fairchem), MIT License.
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from ..mp.nonlocal_ import GlobalAttention
from .nn_utils import get_normalization
from .types import GraphAttentionData


class DirectionalAttention(GlobalAttention):
    """Attend in a single ordering of BiKNN slots with SH-modulated Q and K."""

    def __init__(self, hidden_size, attn_num_heads, atten_dropout, freequency_list, reverse):
        super().__init__(hidden_size, attn_num_heads, atten_dropout)
        self.reverse = reverse
        self.repeating_dimensions_list = list(freequency_list)
        self.rep_dim_len = len(freequency_list)
        freq_dim = sum(count * (2 * degree + 1) for degree, count in enumerate(freequency_list))
        self.padding_size = -freq_dim % 8

    def forward(self, x: Tensor, data: GraphAttentionData) -> Tensor:
        q, k, v = self.qkv_projection(x, x, x)
        mask = data.dst_neighbor_attn_mask if self.reverse else data.src_neighbor_attn_mask
        frequency = data.frequency_vectors
        if self.repeating_dimensions_list and frequency is not None:
            if self.reverse:
                frequency = frequency[data.dst_index[0], data.dst_index[1]]
            q, k = self.apply_frequency_embedding(q, k, frequency)
        return self.scaled_dot_product_attention(q, k, v, mask[:, None, None, :])

    def apply_frequency_embedding(
        self,
        q: Tensor,
        k: Tensor,
        frequency_vectors: Tensor,
    ) -> tuple[Tensor, Tensor]:
        num_nodes, num_heads, num_neighbors, head_dim = q.shape
        freq_vecs = frequency_vectors.unsqueeze(1)

        q_expanded_sections: list[Tensor] = []
        k_expanded_sections: list[Tensor] = []
        curr_pos = 0

        for _l in range(self.rep_dim_len):
            rep_count = self.repeating_dimensions_list[_l]
            if rep_count == 0:
                continue
            if curr_pos >= head_dim:
                break
            sh_dim = 2 * _l + 1
            end_pos = min(curr_pos + rep_count, head_dim)
            q_section = q[..., curr_pos:end_pos]
            k_section = k[..., curr_pos:end_pos]
            q_section = q_section.unsqueeze(-1)
            k_section = k_section.unsqueeze(-1)
            q_expanded = q_section.expand(-1, -1, -1, -1, sh_dim)
            k_expanded = k_section.expand(-1, -1, -1, -1, sh_dim)
            q_expanded = q_expanded.reshape(num_nodes, self.attn_num_heads, num_neighbors, -1)
            k_expanded = k_expanded.reshape(num_nodes, self.attn_num_heads, num_neighbors, -1)
            q_expanded_sections.append(q_expanded)
            k_expanded_sections.append(k_expanded)
            curr_pos = end_pos

        if q_expanded_sections:
            q = torch.cat(q_expanded_sections, dim=-1)
            k = torch.cat(k_expanded_sections, dim=-1)

        q = q * freq_vecs
        k = k * freq_vecs

        if self.padding_size > 0:
            q = F.pad(q, (0, self.padding_size))
            k = F.pad(k, (0, self.padding_size))
        return q, k


class NeighborhoodAttention(nn.Module):
    """Self-attention over neighbors per source node (fairchem AllScAIP).

    With rotation-invariant scalar messages (``EquivariantInputBlock`` + no SH frequency
    mask), query/key dot-product logits are invariant; value projections remain standard.
    """

    def __init__(
        self,
        hidden_size: int,
        num_layers: int,
        attn_num_heads: int,
        atten_dropout: float,
        use_freq_mask: bool,
        freequency_list: list[int],
        use_residual_scaling: bool,
        normalization: str,
    ) -> None:
        super().__init__()
        frequencies = freequency_list if use_freq_mask else []
        self.src_attn = DirectionalAttention(hidden_size, attn_num_heads, atten_dropout, frequencies, False)
        self.dst_attn = DirectionalAttention(hidden_size, attn_num_heads, atten_dropout, frequencies, True)

        self.src_attn_norm = get_normalization(normalization, hidden_size)
        self.dst_attn_norm = get_normalization(normalization, hidden_size)

        if use_residual_scaling:
            s = 1.0 / num_layers
            self.src_attn_res_scale = nn.Parameter(torch.tensor(s), requires_grad=True)
            self.dst_attn_res_scale = nn.Parameter(torch.tensor(s), requires_grad=True)
        else:
            self.src_attn_res_scale = nn.Parameter(torch.tensor(1.0), requires_grad=False)
            self.dst_attn_res_scale = nn.Parameter(torch.tensor(1.0), requires_grad=False)

    def forward(self, data: GraphAttentionData, neighbor_reps: Tensor) -> Tensor:
        update = self.src_attn(self.src_attn_norm(neighbor_reps), data)
        neighbor_reps = neighbor_reps + self.src_attn_res_scale * update
        neighbor_reps = neighbor_reps[data.dst_index[0], data.dst_index[1]]
        update = self.dst_attn(self.dst_attn_norm(neighbor_reps), data)
        neighbor_reps = neighbor_reps + self.dst_attn_res_scale * update
        return neighbor_reps[data.src_index[0], data.src_index[1]]
