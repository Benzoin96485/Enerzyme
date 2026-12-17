"""Rotary dot products for signed SO(2) orders in the bond frame."""

from typing import Optional

import torch
from torch import Tensor


def rotary_score(query: Tensor, key: Tensor, phase: Optional[Tensor], lmax: int, mmax: int, heads: int) -> Tensor:
    """Contract each head after rotating key order m by m times its angle.

    Inputs are m-major [edges, components, channels] arrays with each
    positive order stored as two consecutive real and imaginary blocks.
    Angles have shape [edges, heads] in radians. Keep order zero real.
    """
    edges = query.size(0)
    width = query.size(-1) // heads
    offset = lmax + 1
    q0 = query[:, :offset].view(edges, offset, heads, width)
    k0 = key[:, :offset].view(edges, offset, heads, width)
    score = (q0 * k0).sum(dim=(1, 3))
    for m in range(1, mmax + 1):
        count = lmax + 1 - m
        stop = offset + 2 * count
        q = query[:, offset:stop].view(edges, 2, count, heads, width)
        k = key[:, offset:stop].view(edges, 2, count, heads, width)
        offset = stop
        if phase is None:
            real, imag = k[:, 0], k[:, 1]
        else:
            angle = (m * phase).view(edges, 1, heads, 1)
            c, s = torch.cos(angle), torch.sin(angle)
            real = c * k[:, 0] - s * k[:, 1]
            imag = s * k[:, 0] + c * k[:, 1]
        score = score + (q[:, 0] * real + q[:, 1] * imag).sum(dim=(1, 3))
    return score
