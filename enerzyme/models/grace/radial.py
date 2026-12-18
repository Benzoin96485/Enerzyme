"""Radial bases for GRACE.

Foundation GRACE models map a Chebyshev expansion through a two-hidden-layer
MLP and a smooth cutoff (Lysogorskiy, Bochkarev, Drautz, 2025, Supplementary
Information A). The Finnis–Sinclair student uses a linear map on spherical
Bessel functions, the same ``l = 0`` basis as :class:`~enerzyme.models.layers.rbf.BesselRBFLayer`
with ``flavor="default"``. The cutoff is applied to the radial functions
themselves so they vanish at ``cutoff`` independently of the MLP bias.
The window is :func:`enerzyme.models.mp.basis.envelope.powered_cosine_window`. Neighbor
sums use :func:`enerzyme.models.mp.ops.scatter_sum`. The spherical Bessel
formula matches ``BesselRBF(flavor="default")`` and fills the ``r → 0`` limit,
which that layer leaves as a division by ``r``.
"""

from __future__ import annotations

from torch import Tensor
from torch.nn import Linear, Module, Sequential, SiLU, Tanh

from ..mp.basis.envelope import powered_cosine_window
from ..mp.basis.orthogonal import chebyshev_basis, spherical_bessel_basis


def _activation(name: str) -> Module:
    key = name.lower()
    if key == "silu":
        return SiLU()
    if key == "tanh":
        return Tanh()
    raise ValueError(f"Unknown radial activation {name!r}; expected 'silu' or 'tanh'")


def radial_network(n_basis: int, width: int, hidden: int, activation: str) -> Module:
    """Project a shared distance expansion to one set of degree gates."""
    if hidden <= 0:
        return Linear(n_basis, width)
    return Sequential(
        Linear(n_basis, hidden),
        _activation(activation),
        Linear(hidden, hidden),
        _activation(activation),
        Linear(hidden, width),
    )


class RadialEmbedding(Module):
    """Map a small radial basis to ``R_{nl}(r)`` with shape ``[E, n_rad, lmax+1]``.

    ``hidden <= 0`` is the linear Finnis–Sinclair map. A positive width builds
    the foundation-model MLP: basis → hidden → hidden → ``n_rad * (lmax+1)``.
    """

    def __init__(
        self,
        n_basis: int,
        n_rad: int,
        lmax: int,
        cutoff: float,
        cutoff_order: int,
        basis: str = "chebyshev",
        hidden: int = 64,
        activation: str = "silu",
    ) -> None:
        super().__init__()
        if n_rad < 1:
            raise ValueError(f"n_rad must be >= 1, got {n_rad}")
        if lmax < 0:
            raise ValueError(f"lmax must be >= 0, got {lmax}")
        key = basis.lower()
        if key not in {"chebyshev", "sbessel"}:
            raise ValueError(
                f"Unknown radial basis {basis!r}; expected 'chebyshev' or 'sbessel'"
            )
        self.n_basis = int(n_basis)
        self.n_rad = int(n_rad)
        self.lmax = int(lmax)
        self.cutoff = float(cutoff)
        self.cutoff_order = int(cutoff_order)
        self.basis = key
        self.hidden = int(hidden)
        self.network = radial_network(self.n_basis, self.n_rad * (self.lmax + 1), self.hidden, activation)

    def forward(self, distance: Tensor) -> Tensor:
        if distance.numel() == 0:
            return distance.new_zeros((0, self.n_rad, self.lmax + 1))
        if self.basis == "chebyshev":
            raw = chebyshev_basis(distance, self.n_basis, self.cutoff)
        else:
            raw = spherical_bessel_basis(distance, self.n_basis, self.cutoff)
        window = powered_cosine_window(distance, self.cutoff, self.cutoff_order)
        embedded = self.network(raw).view(-1, self.n_rad, self.lmax + 1)
        return embedded * window.unsqueeze(-1).unsqueeze(-1)
