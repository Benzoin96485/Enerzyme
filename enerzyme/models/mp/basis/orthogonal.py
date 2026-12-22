"""Unwindowed Chebyshev and spherical Bessel bases on a finite interval."""

import math

import torch
from torch import Tensor

from .hybrid import safe_sinc
from .radial import chebyshev_first


def chebyshev_basis(distance: Tensor, n_basis: int, cutoff: float) -> Tensor:
    """Evaluate the first n Chebyshev polynomials on scaled distances.

    Return ``T_0`` through ``T_{n-1}`` of ``2r/rc - 1`` with shape ``[E, n]``.
    """
    if n_basis < 1:
        raise ValueError(f"n_basis must be >= 1, got {n_basis}")
    argument = 2.0 * (distance / cutoff) - 1.0
    return chebyshev_first(n_basis - 1, argument, dim=-1)


def spherical_bessel_basis(distance: Tensor, n_basis: int, cutoff: float) -> Tensor:
    """Evaluate the first n radial sine modes with a finite limit at the origin.

    ``sqrt(2/rc) sin(n π r / rc) / r`` for ``n = 1 ... n_basis`` matches
    ``BesselRBF(flavor="default")``. The local sinc expansion preserves
    the limit and curvature at the origin.
    """
    if n_basis < 1:
        raise ValueError(f"n_basis must be >= 1, got {n_basis}")
    frequencies = torch.arange(1, n_basis + 1, device=distance.device, dtype=distance.dtype)
    cycles = frequencies / cutoff
    return (math.sqrt(2.0 / cutoff) * math.pi * cycles) * safe_sinc(distance.unsqueeze(-1) * cycles)
