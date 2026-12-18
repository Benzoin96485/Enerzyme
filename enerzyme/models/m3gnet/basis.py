"""Spherical Bessel features for M3GNet bonds and triplets.

Chen and Ong, Nat. Comput. Sci. 2022. The radial factor is

``j_l(z_{ln} r / c) * sqrt(2) / (c^{3/2} |j_{l+1}(z_{ln})|)``

with ``l`` major and ``n`` minor. Channels vanish at ``r = c``. There is no
polynomial envelope on this expansion; the three-body weight is applied later.
Zeros and ``Y_l^0`` are the shared DimeNet helpers. ``l = 0`` reduces to
``sqrt(2/c) sin(n π r / c) / r``.
"""

from __future__ import annotations

from ..layers.rbf import SphericalBesselRBFLayer
from ..mp.basis.fourier_bessel import real_sph_harm_l0, spherical_bessel_expansion
from ..mp.basis.triplet import joint_zonal_basis

__all__ = ["SphericalBesselRBFLayer", "joint_zonal_basis", "real_sph_harm_l0", "spherical_bessel_expansion"]
