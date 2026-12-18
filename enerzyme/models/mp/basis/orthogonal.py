"""Unwindowed Chebyshev and spherical Bessel bases on a finite interval."""

import math

import torch
from torch import Tensor

from .radial import chebyshev_first


def chebyshev_basis(distance: Tensor, n_basis: int, cutoff: float) -> Tensor:
    """Chebyshev polynomials ``T_0 ... T_{n-1}`` of ``2r/rc - 1``. Shape ``[E, n]``."""
    if n_basis < 1:
        raise ValueError(f"n_basis must be >= 1, got {n_basis}")
    argument = 2.0 * (distance / cutoff) - 1.0
    return chebyshev_first(n_basis - 1, argument, dim=-1)


def spherical_bessel_basis(distance: Tensor, n_basis: int, cutoff: float) -> Tensor:
    """``sqrt(2/rc) sin(n π r / rc) / r`` for ``n = 1 ... n_basis``.

    Same radial functions as ``BesselRBF(flavor="default")``. The ``r → 0``
    limit ``sqrt(2/rc) * n π / rc`` is filled in explicitly.
    """
    if n_basis < 1:
        raise ValueError(f"n_basis must be >= 1, got {n_basis}")
    frequencies = torch.arange(1, n_basis + 1, device=distance.device, dtype=distance.dtype)
    prefactor = math.sqrt(2.0 / cutoff)
    argument = distance.unsqueeze(-1) * (math.pi / cutoff) * frequencies
    safe = distance.unsqueeze(-1).clamp_min(1e-12)
    values = prefactor * torch.sin(argument) / safe
    small = distance < 1e-8
    limit = prefactor * (math.pi / cutoff) * frequencies
    return torch.where(small.unsqueeze(-1), limit, values)
