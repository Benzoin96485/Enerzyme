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


class RadialAttention(GlobalAttention):
    """Global node attention with a learned bias over pairwise radial frequencies."""

    def __init__(self, hidden_size, attn_num_heads, attn_num_freq, atten_dropout, use_sincx_mask):
        super().__init__(hidden_size, attn_num_heads, atten_dropout)
        self.num_heads = attn_num_heads
        self.use_sincx_mask = use_sincx_mask
        if use_sincx_mask:
            self.radial_weight = nn.Parameter(
                torch.ones(attn_num_heads, attn_num_freq) / attn_num_freq,
                requires_grad=True,
            )
        else:
            self.radial_weight = None

    def forward(self, x: Tensor, data: GraphAttentionData) -> Tensor:
        features = x.unsqueeze(0)
        if data.node_pair_distances is None:
            node_attn_mask = self.get_node_attention_mask(data, self.radial_weight)
            attn_output = super().forward(features, features, features, node_attn_mask)
        else:
            attn_output = self._tiled_attention(features, data.node_pair_distances)
        return attn_output.squeeze(0)

    def _tiled_attention(self, features, distances, rows=None):
        from torch.utils.checkpoint import checkpoint
        from .graph_preprocess import radial_frequencies, radial_sinc

        frequencies = radial_frequencies(distances, self.radial_weight.shape[-1])
        q, k, v = self.qkv_projection(features, features, features)
        if rows is None:
            row_bytes = distances.shape[1] * frequencies.numel() * distances.element_size()
            rows = max(1, (32 << 20) // max(1, row_bytes))

        def attend(query, dist):
            basis = radial_sinc(dist.unsqueeze(-1) * frequencies)
            bias = F.softplus(torch.einsum("ijk,hk->hij", basis, self.radial_weight)) + 1e-6
            # Normalizing the weights over all pairs adds one constant per
            # head to log(bias). Softmax cancels it for each query.
            return self.scaled_dot_product_attention(query, k, v, bias.log().to(query.dtype))

        parts = [checkpoint(attend, query, dist, use_reentrant=False, preserve_rng_state=False)
                 for query, dist in zip(q.split(rows, dim=2), distances.split(rows))]
        return torch.cat(parts, dim=1)

    def get_node_attention_mask(
        self,
        data: GraphAttentionData,
        radial_weight: Tensor | None,
        eps: float = 1e-6,
        normalize: bool = True,
    ) -> Tensor | None:
        if data.node_base_attn_mask is None and not self.use_sincx_mask:
            return None

        if self.use_sincx_mask:
            if radial_weight is None:
                raise ValueError("radial_weight is None when use_sincx_mask is True")
            if data.node_sincx_matrix is None:
                raise ValueError("node_sincx_matrix is None when use_sincx_mask is True")
            if data.node_valid_mask is None:
                raise ValueError("node_valid_mask is None when use_sincx_mask is True")

            freq_weight = torch.einsum("ijk,hk->hij", data.node_sincx_matrix, radial_weight)
            freq_weight = freq_weight.masked_fill(~data.node_valid_mask.unsqueeze(0), 0)
            freq_weight = F.softplus(freq_weight) + eps
            if normalize:
                denom = freq_weight.sum(dim=(1, 2), keepdim=True).clamp_min(eps)
                freq_weight = freq_weight * (data.node_valid_mask.sum() / denom)
            attn_bias = freq_weight.log()
            if data.node_base_attn_mask is not None:
                return attn_bias + data.node_base_attn_mask.expand(self.num_heads, -1, -1)
            return attn_bias

        if data.node_base_attn_mask is None:
            return None
        return data.node_base_attn_mask.expand(self.num_heads, -1, -1)


class NodeAttention(RadialAttention):
    """All-to-all node self-attention with optional sinc radial bias (fairchem AllScAIP)."""

    def __init__(
        self,
        hidden_size: int,
        num_layers: int,
        attn_num_heads: int,
        attn_num_freq: int,
        atten_dropout: float,
        use_sincx_mask: bool,
        use_residual_scaling: bool,
        normalization: str,
    ) -> None:
        super().__init__(hidden_size, attn_num_heads, attn_num_freq, atten_dropout, use_sincx_mask)
        self.node_norm = get_normalization(normalization, hidden_size)
        if use_residual_scaling:
            self.node_attn_res_scale = nn.Parameter(
                torch.tensor(1.0 / num_layers), requires_grad=True
            )
        else:
            self.node_attn_res_scale = nn.Parameter(torch.tensor(1.0), requires_grad=False)

    def forward(self, data: GraphAttentionData, node_reps: Tensor) -> Tensor:
        attended = super().forward(self.node_norm(node_reps), data)
        return self.node_attn_res_scale * attended + node_reps
