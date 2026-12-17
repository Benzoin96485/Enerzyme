# Adapted from liyy2/E2Former (MIT) https://github.com/liyy2/E2Former
"""SO(3) helpers used by E2Former attention (raw SH-array layout)."""

from __future__ import annotations

import torch
from torch import nn

from ..mp.equivariant.sph.bilinear import DegreeBilinear
from ..mp.equivariant.sph.linear import SO3Linear


class SO3Linear2Scalar(DegreeBilinear):
    """Map SH coeffs ``[N, (lmax+1)^2, C]`` to invariant vectors ``[N, out]``.

    Port of upstream ``SO3_Linear2Scalar_e2former`` used by QK attention alphas.
    """

    def __init__(self, in_features: int, out_features: int, lmax: int, *,
                 hidden_features: int | None = None) -> None:
        half = out_features // 2
        super().__init__(in_features, half, lmax)
        self.out_features = out_features
        hidden = out_features if hidden_features is None else hidden_features
        self.final_linear = nn.Sequential(
            nn.Linear(half * (lmax + 1), hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, out_features),
        )

    def forward(self, input_embedding: torch.Tensor) -> torch.Tensor:
        scalar = self.final_linear(self._project(input_embedding))
        return scalar.reshape(input_embedding.shape[:-2] + (self.out_features,))


# Alias for call sites that mirror upstream naming.
SO3_Linear_e2former = SO3Linear
