"""Elementwise dropout and stochastic depth for message-passing blocks."""

from __future__ import annotations

import torch
import torch.nn as nn


class NativeDropout(nn.Dropout):
    """Keep the mask draw explicit during compiled force training."""

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        # The native op handles symbolic sizes under a coordinate VJP and
        # preserves the RNG effect when an unused final bond update is pruned.
        if torch.compiler.is_compiling() and self.training and 0 < self.p < 1 and not self.inplace:
            return torch.ops.aten.native_dropout.default(values, self.p, True)[0]
        return super().forward(values)


def drop_path(x, drop_prob: float = 0.0, training: bool = False):
    """Drop paths (Stochastic Depth) per sample."""
    if drop_prob == 0.0 or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
    random_tensor.floor_()
    return x.div(keep_prob) * random_tensor


class DropPath(nn.Module):
    """Drop paths (Stochastic Depth) per sample."""

    def __init__(self, drop_prob=None):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training)

    def extra_repr(self):
        return "drop_prob={}".format(self.drop_prob)


class GraphDropPath(nn.Module):
    """Stochastic depth with per-graph masks via ``batch`` indices."""

    def __init__(self, drop_prob=None):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x, batch, num_graphs=None):
        if not self.training or self.drop_prob == 0 or not x.shape[0]:
            return x
        # Batch metadata avoids a device read inside a compiled coordinate VJP.
        # Include empty structures so each branch advances the RNG identically.
        if num_graphs is None:
            num_graphs = batch.max() + 1
        shape = (num_graphs,) + (1,) * (x.ndim - 1)
        ones = torch.ones(shape, dtype=x.dtype, device=x.device)
        drop = drop_path(ones, self.drop_prob, self.training)
        return x * drop[batch]

    def extra_repr(self):
        return "drop_prob={}".format(self.drop_prob)
