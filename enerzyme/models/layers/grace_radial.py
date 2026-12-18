"""Independent radial projections on a shared edge basis and cutoff window."""

from __future__ import annotations

import math
from typing import Optional, Sequence

import torch
from torch import Tensor, nn

from ..grace.radial import radial_network
from ..mp.basis.envelope import powered_cosine_window
from ..mp.basis.orthogonal import chebyshev_basis, spherical_bessel_basis
from .rbf import BaseRBF


def projection_widths(config):
    """Flatten (radial channel, degree) in each block's input order."""
    orders = (layer["orders"][0] for layer in config["layers"])
    return tuple(first.channels * (first.lmax + 1) for first in orders)


class GRACERadialLayer(BaseRBF):
    """Map edge distances to concatenated radial gates before message passing.

    A recipe declares its projection widths explicitly. The native stack can
    leave them unspecified so the following Core supplies its preset, even
    when the preset was changed only in the Core's YAML parameters.
    """

    def __init__(
        self,
        cutoff_sr: float,
        preset: Optional[str] = None,
        widths: Optional[Sequence[int]] = None,
        n_basis: Optional[int] = None,
        basis: str = "chebyshev",
        cutoff_order: int = 16,
        hidden: int = 64,
        activation: str = "silu",
        num_rbf: Optional[int] = None,
    ) -> None:
        super().__init__(num_rbf, float(cutoff_sr), apply_cutoff_fn=False)
        if not 0 < float(cutoff_sr) < math.inf:
            raise ValueError("GRACERadial needs a positive cutoff_sr")
        self.networks = nn.ModuleList()
        if widths is None and n_basis is None:
            if preset is None:
                return
            from ..grace.presets import resolve_grace_preset

            self.bind_preset(resolve_grace_preset(preset)[1])
        else:
            if preset is not None:
                raise ValueError("GRACERadial accepts either a preset or explicit projection widths")
            self._configure(widths, n_basis, basis, cutoff_order, hidden, activation)
        for index in range(len(self.widths)):
            self.add_projection(index)

    def bind_preset(self, config):
        self._configure(
            projection_widths(config),
            config["n_rad_base"],
            config["basis"],
            config["cutoff_order"],
            config["radial_hidden"],
            config["radial_activation"],
        )

    def _configure(self, widths, n_basis, basis, cutoff_order, hidden, activation):
        if not widths or any(type(w) is not int or w < 1 for w in widths):
            raise ValueError("GRACERadial needs positive projection widths")
        if self.num_rbf is not None and self.num_rbf != sum(widths):
            raise ValueError(f"GRACERadial projection widths must sum to num_rbf={self.num_rbf}")
        if type(n_basis) is not int or n_basis < 1 or type(cutoff_order) is not int or cutoff_order < 1:
            raise ValueError("GRACERadial needs positive n_basis and cutoff_order")
        if basis not in ("chebyshev", "sbessel") or activation not in ("silu", "tanh"):
            raise ValueError("GRACERadial needs a chebyshev or sbessel basis and silu or tanh activation")
        if type(hidden) is not int or hidden < 0:
            raise ValueError("GRACERadial needs a nonnegative hidden width")
        self.widths = tuple(widths)
        self.num_rbf = sum(widths)
        self.n_basis = n_basis
        self.basis = basis
        self.cutoff_order = cutoff_order
        self.hidden = hidden
        self.activation = activation

    def add_projection(self, index):
        # Interleave initialization with the native blocks to retain seeded weights.
        if index == len(self.networks):
            self.networks.append(radial_network(self.n_basis, self.widths[index], self.hidden, self.activation))

    def get_rbf(self, Dij_sr: Tensor) -> Tensor:
        if not self.networks:
            raise ValueError("GRACERadial requires projection widths or a GRACE preset")
        # Geometry may be stored at a different precision from the model.
        # The old in-block path received distances cast by GraphContext.
        first = self.networks[0][0] if self.hidden else self.networks[0]
        distance = Dij_sr.reshape(-1).to(dtype=first.weight.dtype)
        if distance.numel() == 0:
            return distance.new_zeros((0, self.num_rbf))
        basis = chebyshev_basis if self.basis == "chebyshev" else spherical_bessel_basis
        raw = basis(distance, self.n_basis, self.cutoff_sr)
        window = powered_cosine_window(distance, self.cutoff_sr, self.cutoff_order)
        projected = [network(raw) for network in self.networks]
        gates = projected[0] if len(projected) == 1 else torch.cat(projected, dim=-1)
        return gates * window.unsqueeze(-1)
