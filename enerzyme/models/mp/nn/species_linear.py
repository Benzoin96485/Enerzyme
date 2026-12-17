"""Linear maps conditioned on the species of the central atom."""

import torch
from torch import Tensor
from torch.nn import Module, Parameter


class SpeciesChannelLinear(Module):
    """Species-dependent linear map, shared across ``m``.

    A bias is equivariant only for ``l = 0``. Pass ``bias=False`` for vectors.
    """

    def __init__(self, n_species: int, channels_in: int, channels_out: int, bias: bool = False) -> None:
        super().__init__()
        if channels_in < 1 or channels_out < 1:
            raise ValueError(f"channel widths must be positive, got {channels_in} -> {channels_out}")
        self.n_species = int(n_species)
        self.channels_in = int(channels_in)
        self.channels_out = int(channels_out)
        self.weight = Parameter(torch.empty(self.n_species, self.channels_out, self.channels_in))
        self.bias = Parameter(torch.zeros(self.n_species, self.channels_out)) if bias else None
        torch.nn.init.xavier_uniform_(self.weight)
        with torch.no_grad():
            self.weight.mul_(0.1)

    def forward(self, features: Tensor, species: Tensor) -> Tensor:
        vector = features.ndim == 3
        if not vector:
            if features.ndim != 2:
                raise ValueError(f"species linear expected [N, C] or [N, C, M], got {tuple(features.shape)}")
            features = features.unsqueeze(-1)
        weight = self.weight[species]
        mixed = torch.einsum("noi,nim->nom", weight, features)
        if self.bias is not None:
            mixed = mixed + self.bias[species].unsqueeze(-1)
        return mixed if vector else mixed.squeeze(-1)
