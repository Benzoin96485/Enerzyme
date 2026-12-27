"""Channelwise radial maps for Cartesian angular shells."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from ..basis.cartesian import CartesianAngularBasis


def angular_shells(shells: Tensor, width: int) -> Tensor:
    """Map each angular coefficient to its shell without reading device scalars."""
    counts = shells[:, 1] - shells[:, 0]
    shell_ids = torch.arange(shells.shape[0], device=shells.device)
    return torch.repeat_interleave(shell_ids, counts, output_size=width)


def scale_shells(density, coefficient, shell):
    """Apply a [shell, radial, channel] diagonal map, optionally per edge."""
    return density * coefficient.index_select(-3, shell).transpose(-3, -2)


def decay_shells(density, distance, window, inv_r0, prefactor, shell):
    decay = torch.exp(-distance.reshape(-1, 1, 1, 1) * inv_r0)
    decay = decay * prefactor * window.reshape(-1, 1, 1, 1)
    return scale_shells(density, decay, shell)


class ShellScale(nn.Module):
    """Train one coefficient per degree, radial function and channel."""

    def __init__(self, lmax, radial, channels, initial):
        super().__init__()
        self.register_buffer("shell", CartesianAngularBasis(lmax).l_index, persistent=False)
        self.weight = nn.Parameter(torch.full((lmax + 1, radial, channels), initial))

    def forward(self, density):
        return scale_shells(density, self.weight, self.shell)


class ShellDecay(nn.Module):
    """Exponential radial filter with separate amplitudes and decay rates."""

    def __init__(self, lmax, radial, channels, length):
        super().__init__()
        self.register_buffer("shell", CartesianAngularBasis(lmax).l_index, persistent=False)
        shape = (lmax + 1, radial, channels)
        self.prefactor = nn.Parameter(torch.rand(shape))
        self.inv_r0 = nn.Parameter((1.0 / length) * (torch.rand(shape) + 0.5))

    def forward(self, density, distance, window):
        return decay_shells(density, distance, window, self.inv_r0, self.prefactor, self.shell)


class _ShellWeights(nn.Module):
    """Weights indexed by degree, input and output radial functions, and channel."""

    def __init__(
        self,
        n_raw: int,
        n_radial: int,
        n_channels: int,
        shells: Tensor,
    ) -> None:
        super().__init__()
        self.n_raw = int(n_raw)
        self.n_radial = int(n_radial)
        self.n_channels = int(n_channels)
        self.register_buffer("shells", shells.detach().to(dtype=torch.long).clone())
        weight = torch.empty(self.shells.shape[0], self.n_raw, self.n_radial * self.n_channels)
        for shell in range(weight.shape[0]):
            nn.init.xavier_uniform_(weight[shell])
        self.weight = nn.Parameter(weight.view(self.shells.shape[0], self.n_raw, self.n_radial, self.n_channels))


class ShellFilter(_ShellWeights):
    """Expose the same learned bank to multiple contractions within one graph."""

    def forward(self) -> tuple[Tensor, Tensor]:
        return self.weight, self.shells


class RadialChannelMix(_ShellWeights):
    """Per-shell map from raw radial channels to the mixed radial basis."""

    def forward(self, raw: Tensor) -> Tensor:
        if raw.shape[1] != self.n_raw or raw.shape[-1] != self.n_channels:
            raise ValueError(
                f"raw density must be [N, {self.n_raw}, angular, {self.n_channels}], got {tuple(raw.shape)}"
            )
        return mix_shells(raw, self.weight, self.shells)


def mix_shells(raw: Tensor, weight: Tensor, shells: Tensor) -> Tensor:
    """Mix radial channels independently at each angular degree and channel."""
    # Legacy functorch wrappers may not expose storage for shells.tolist().
    if torch.compiler.is_compiling() or torch._C._are_functorch_transforms_active():
        shell = angular_shells(shells, raw.shape[2])
        weight = weight.index_select(0, shell)
        # The batched product leaves the channel axis outermost, so the
        # atom count enters the stride of the last axis. A compiled
        # backward then specializes that stride to the first dynamic
        # system and rejects the next size. Keep the atom axis outermost.
        return torch.einsum("irkc,kroc->iokc", raw, weight).contiguous()
    mixed = raw.new_zeros(raw.shape[0], weight.shape[2], raw.shape[2], weight.shape[3])
    for shell, (start, end) in enumerate(shells.tolist()):
        group = raw[:, :, start:end, :]
        mixed[:, :, start:end, :] = torch.einsum("irkc,roc->iokc", group, weight[shell])
    return mixed
