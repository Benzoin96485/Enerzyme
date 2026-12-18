"""Uniform cubic Hermite tables for radial functions and their distance derivatives."""

from typing import Optional

import torch
from torch import Tensor


def hermite_coefficients(
    samples: Tensor, slopes: Tensor, spacing: float, dtype: Optional[torch.dtype] = None
) -> Tensor:
    """Fit [..., knots, channels] values and d(value)/dr on a uniform grid.

    Output is contiguous [..., intervals, 4, channels] in ascending powers
    of the local coordinate t = (r - r_left) / spacing. Cast only after
    fitting so small knot differences retain the precision of the samples.
    """
    if samples.shape != slopes.shape or samples.ndim < 2 or samples.shape[-2] < 2:
        raise ValueError("samples and slopes must match [..., knots, channels] with at least two knots")
    if not 0 < spacing < float("inf"):
        raise ValueError("spacing must be finite and positive")
    delta = samples[..., 1:, :] - samples[..., :-1, :]
    scaled = slopes * spacing
    left, right = scaled[..., :-1, :], scaled[..., 1:, :]
    coefficients = torch.stack((
        samples[..., :-1, :], left, 3 * delta - 2 * left - right, left + right - 2 * delta
    ), dim=-2)
    return coefficients.to(dtype=dtype).contiguous()


def hermite_values(
    radius: Tensor, coefficients: Tensor, spacing: float, pair: Optional[Tensor] = None
) -> Tensor:
    """Evaluate a zero-origin table, optionally selecting a pair row per radius.

    The last knot belongs to the last interval at t=1. Outside the grid,
    continue the endpoint polynomial, leaving cutoff handling to the caller.
    """
    coordinate = radius / spacing
    index = coordinate.long().clamp(0, coefficients.shape[-3] - 1)
    t = (coordinate - index).unsqueeze(-1)
    rows = coefficients[index] if pair is None else coefficients[pair, index]
    c0, c1, c2, c3 = rows.unbind(-2)
    return c0 + t * (c1 + t * (c2 + t * c3))
