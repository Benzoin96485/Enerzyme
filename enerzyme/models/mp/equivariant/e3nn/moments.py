"""Smooth lengths and affine normalization of complete irrep copies."""

import math

import torch
from torch import nn


def valid_smoothing(value):
    """Require a finite positive squared radius in the normal fp32 range."""
    limits = torch.finfo(torch.float32)
    return (type(value) in (float, int)
            and math.sqrt(limits.tiny) <= value <= math.sqrt(limits.max))


def smooth_sqrt(squared, radius):
    # Half precision may round the squared radius to zero before sqrt.
    if squared.dtype in (torch.float16, torch.bfloat16):
        return (squared.float() + radius * radius).sqrt().to(squared.dtype)
    return (squared + radius * radius).sqrt()


class SmoothLength(nn.Module):
    """Take one regularized norm per irrep, retaining the original contraction."""

    def __init__(self, norm, smoothing, offset=0.0):
        super().__init__()
        if not valid_smoothing(smoothing):
            raise ValueError("smoothing needs a positive radius whose square is finite and normal in float32.")
        self.invariant = norm
        self.invariant.squared = True
        self.smoothing = smoothing
        self.offset = offset

    def forward(self, x):
        return smooth_sqrt(self.invariant(x), self.smoothing) + self.offset


def normalize_copies(x, idx, lengths, scale, weight, bias, smoothing=None, component_shift=0.0, offset=0.0):
    """Center even scalars and normalize jointly over all irrep copies."""
    if idx.numel():
        scalars = x.index_select(1, idx)
        x = x.index_add(1, idx, -scalars.mean(1, keepdim=True).expand_as(scalars))
    values = lengths(x + component_shift)
    # With a regularized RMS and no offset, contract squared lengths
    # directly. Taking a square root first loses the Hessian at zero.
    squares = values if smoothing is not None and not offset else (values + offset).square()
    mean_square = squares.mean(1, keepdim=True)
    if smoothing is None:
        # Leave a zero-norm row unscaled, including through the backward.
        safe = torch.where(mean_square == 0, torch.ones_like(mean_square), mean_square)
        normalized = x * safe.sqrt().reciprocal()
    else:
        rms = smooth_sqrt(mean_square, smoothing)
        normalized = x / rms if x.dtype == torch.float16 else x * rms.reciprocal()
    scaled = scale(normalized, weight.unsqueeze(0))
    return scaled.index_add(1, idx, bias.expand(x.shape[0], -1))
