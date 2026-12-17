"""Real Cartesian harmonics and bispectrum layout for DPA4C.

The polynomials and the Gaunt tables follow Li et al., arXiv:2608.19041,
and the degree profile used by the DeePMD-kit descriptor. DeePMD-kit is
LGPL-3.0 and is not imported.
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

import torch
from torch import Tensor

from ..mp.basis.angular import cartesian_harmonics as cartesian_harmonics
from ..mp.equivariant.cartesian import packed_l2_to_stf as packed_l2_to_stf
from ..mp.equivariant.gaunt import (
    DegreeTriple as DegreeTriple,
    cached_couplings as cached_couplings,
    coupling_tables as coupling_tables,
    enumerate_degree_triples,
    probe_entries as probe_entries,
    probe_feature_count,
)


SUPPORTED_CHANNELS = (8, 16, 32, 64, 128)
SUPPORTED_LMAX = (2, 3, 4)


def require_profile(channels: int, lmax: int) -> Tuple[int, int]:
    """Validate the compiled channel width and angular degree."""
    if isinstance(channels, bool) or not isinstance(channels, int):
        raise TypeError(f"channels must be an integer, got {type(channels).__name__}")
    if isinstance(lmax, bool) or not isinstance(lmax, int):
        raise TypeError(f"lmax must be an integer, got {type(lmax).__name__}")
    if channels not in SUPPORTED_CHANNELS:
        raise ValueError(f"channels must be one of {SUPPORTED_CHANNELS}, got {channels}")
    if lmax not in SUPPORTED_LMAX:
        raise ValueError(f"lmax must be one of {SUPPORTED_LMAX}, got {lmax}")
    return int(channels), int(lmax)


def derive_degree_channels(channels: int, lmax: int) -> List[int]:
    """Channel counts ``C_0, ..., C_L``.

    Degree one is ``max(4, 2^{ceil(log2(C_0) / 2)})``, degree two is half of
    that (at least 4), and every higher degree keeps one channel.
    """
    channels, lmax = require_profile(channels, lmax)
    exponent = channels.bit_length() - 1
    degree_one = max(4, 1 << ((exponent + 1) // 2))
    degree_two = max(4, degree_one >> 1)
    return [channels, degree_one, degree_two] + [1] * (lmax - 2)


def derive_bispectrum_ranks(degree_channels: Sequence[int]) -> List[int]:
    """Probe ranks ``K_1 = C_2``, ``K_2 = 2``, and ``K_ℓ = 1`` for ``ℓ ≥ 3``."""
    if len(degree_channels) not in (3, 4, 5):
        raise ValueError(
            "degree_channels must cover lmax 2, 3, or 4, "
            f"got {len(degree_channels)} entries"
        )
    return [int(degree_channels[2]), 2] + [1] * (len(degree_channels) - 3)


def degree_offsets(degree_channels: Sequence[int]) -> Tuple[int, ...]:
    """Flat moment offsets, one past the last degree."""
    offsets = [0]
    for degree, width in enumerate(degree_channels):
        offsets.append(offsets[-1] + (2 * degree + 1) * int(width))
    return tuple(offsets)


def bispectrum_feature_count(lmax: int, ranks: Sequence[int]) -> int:
    """Number of independent cubic probe contractions."""
    return sum(probe_feature_count(degrees, ranks) for degrees in enumerate_degree_triples(lmax))


def invariant_width(channels: int, lmax: int) -> int:
    """Width of the calibrated descriptor, including both masses and ``X0``."""
    degree_channels = derive_degree_channels(channels, lmax)
    ranks = derive_bispectrum_ranks(degree_channels)
    grams = sum(width * (width + 1) // 2 for width in degree_channels[1:])
    return (
        2 * channels
        + 2
        + grams
        + bispectrum_feature_count(lmax, ranks)
        + ranks[0] * ranks[1]
    )


def legendre(degree: int, value: Tensor) -> Tensor:
    """Legendre polynomial ``P_ℓ`` used by the addition theorem."""
    if degree == 0:
        return torch.ones_like(value)
    if degree == 1:
        return value
    if degree == 2:
        return 0.5 * (3.0 * value * value - 1.0)
    if degree == 3:
        return 0.5 * (5.0 * value**3 - 3.0 * value)
    if degree == 4:
        square = value * value
        return (35.0 * square * square - 30.0 * square + 3.0) / 8.0
    raise ValueError(f"legendre degree must be in [0, 4], got {degree}")
