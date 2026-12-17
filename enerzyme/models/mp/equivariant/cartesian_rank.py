"""Maps on Cartesian tensors with shape [items, channels, 3, ..., 3]."""

from __future__ import annotations

import math
import string
from typing import Tuple

import torch
from torch import Tensor, nn


def project_rank(tensor: Tensor, matrix: Tensor) -> Tensor:
    """Apply a common Cartesian projector to each channel."""
    return (tensor.flatten(2) @ matrix.to(dtype=tensor.dtype)).reshape_as(tensor)


class RankLinear(nn.Module):
    """Mix channels independently of the spatial axes, with bias only on scalars."""

    def __init__(self, in_c: int, out_c: int, l: int, bias: bool = False):  # noqa: E741 - native l= keyword
        super().__init__()
        self.l = l
        self.alpha = 1.0 / math.sqrt(max(in_c, 1))
        self.weight = nn.Parameter(torch.empty(out_c, in_c))
        torch.nn.init.uniform_(self.weight, -math.sqrt(3), math.sqrt(3))
        if bias and l == 0:
            self.bias = nn.Parameter(torch.zeros(out_c))
        else:
            self.register_parameter("bias", None)
        letters = [c for c in string.ascii_letters[3:] if c not in ("C", "z")]
        idx = "".join(letters[:l])
        self.expr = f"Cc,bc{idx}->bC{idx}"

    def forward(self, t: Tensor) -> Tensor:
        out = torch.einsum(self.expr, self.weight * self.alpha, t)
        if self.bias is not None:
            out = out + self.bias
        return out


class ElementRankLinear(nn.Module):
    """Select or blend a rank map using scalar attributes of each item."""

    def __init__(self, in_c: int, out_c: int, l: int, num_elements: int, bias: bool = False):  # noqa: E741 - native l= keyword
        super().__init__()
        self.l = l
        self.alpha = 1.0 / math.sqrt(max(in_c, 1))
        self.weight = nn.Parameter(torch.empty(num_elements, out_c, in_c))
        torch.nn.init.uniform_(self.weight, -math.sqrt(3), math.sqrt(3))
        if bias and l == 0:
            self.bias = nn.Parameter(torch.zeros(num_elements, out_c))
        else:
            self.register_parameter("bias", None)
        letters = [c for c in string.ascii_letters[3:] if c not in ("C", "z")]
        idx = "".join(letters[:l])
        self.expr = f"bz,zCc,bc{idx}->bC{idx}"

    def forward(self, t: Tensor, attrs: Tensor) -> Tensor:
        out = torch.einsum(self.expr, attrs, self.weight * self.alpha, t)
        if self.bias is not None:
            out = out + torch.einsum("bz,zC->bC", attrs, self.bias)
        return out


class InterEinsum(nn.Module):
    """Contract the last k spatial axes of both tensors, scaled by 3**(-k/2).

    Free axes from the left tensor precede free axes from the right. A
    singleton channel can supply the same geometric factor to every channel.
    """

    def __init__(self, comb: Tuple[int, int, int, int]):
        super().__init__()
        l1, l2, l3, k = comb
        self.comb = comb
        free = [c for c in string.ascii_lowercase if c not in ("b", "c")]
        in1_idx = free[:l1]
        in2_idx = free[l1 : l1 + l2]
        for i in range(k):
            in2_idx[l2 - 1 - i] = in1_idx[l1 - 1 - i]
        out_idx = in1_idx[: l1 - k] + [in2_idx[i] for i in range(l2 - k)]
        assert len(out_idx) == l3
        self.expr = f"bc{''.join(in1_idx)},bc{''.join(in2_idx)}->bc{''.join(out_idx)}"
        self.normalizer = 1.0 / math.sqrt(3**k) if k > 0 else 1.0

    def forward(self, t1: Tensor, t2: Tensor) -> Tensor:
        return torch.einsum(self.expr, t1, t2) * self.normalizer
