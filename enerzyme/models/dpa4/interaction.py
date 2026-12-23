"""Interaction block and equivariant FFN for DPA4.

Reimplemented in PyTorch from DPA4/SeZM concepts (arXiv:2606.02419).
"""

from __future__ import annotations

from typing import Optional

import torch.nn as nn
from torch import Tensor

from ..mp.nn.activation import SwiGLU
from ..mp.equivariant.sph.gated import SO3GatedActivation
from ..mp.equivariant.sph.layer_norm import EquivariantDegreeRMSNorm
from ..mp.equivariant.s2.lebedev import S2LebedevProjector
from ..mp.equivariant.sph.linear import SO3FocusLinear
from ..mp.equivariant.s2.projector import S2GridProjector
from .so2 import EdgeCache, SO2Convolution


class EquivariantFFN(nn.Module):
    """Equivariant feed-forward network.

    ``SO3FocusLinear`` → gate, sampled SwiGLU or product → zero-init ``SO3FocusLinear``.
    """

    def __init__(
        self,
        lmax: int,
        channels: int,
        hidden_channels: int,
        glu_activation: bool = True,
        activation: str = "silu",
        ffn_so3_grid: bool = False,
        lebedev_quadrature: bool = True,
        ffn_grid_mode: str = "swiglu",
        ffn_grid_precision: Optional[int] = None,
    ) -> None:
        super().__init__()
        if ffn_grid_mode not in ("swiglu", "product"):
            raise ValueError("ffn_grid_mode must be swiglu or product")
        if ffn_grid_precision is not None and not (ffn_so3_grid and lebedev_quadrature):
            raise ValueError("ffn_grid_precision requires a Lebedev grid")
        if ffn_grid_mode == "product" and not (ffn_so3_grid and lebedev_quadrature):
            raise ValueError("The product mode needs the Lebedev grid path.")
        self.lmax = lmax
        self.channels = channels
        self.hidden_channels = hidden_channels
        self.glu_activation = glu_activation
        self.use_grid = ffn_so3_grid
        self.grid_proj: S2GridProjector | None = None

        if self.use_grid:
            self.so3_linear_1 = SO3FocusLinear(
                lmax, channels, 2 * hidden_channels, n_focus=1
            )
            product = ffn_grid_mode == "product"
            self.grid_proj = S2LebedevProjector(lmax, ffn_grid_precision, normalization="norm" if product else "component")
            self.grid_act = None if product else SwiGLU()
        else:
            out_ch = 2 * hidden_channels if glu_activation else hidden_channels
            self.so3_linear_1 = SO3FocusLinear(
                lmax, channels, out_ch, n_focus=1
            )
            self.act = SO3GatedActivation(
                lmax=lmax,
                channels=hidden_channels,
                activation=activation,
                layout="ndfc",
            )

        self.so3_linear_2 = SO3FocusLinear(
            lmax, hidden_channels, channels, n_focus=1, init_std=0.0
        )

    def forward(self, x: Tensor) -> Tensor:
        """x: (N, D, F, C) -> (N, D, F, C)."""
        h = self.so3_linear_1(x)

        if self.use_grid:
            nc = self.hidden_channels
            n, d, f, _ = h.shape
            h_flat = h.reshape(n * f, d, -1)
            g = self.grid_proj.to_grid(h_flat)
            if self.grid_act is None:
                left, right = g.chunk(2, dim=-1)
                g = left * right
            else:
                g = self.grid_act(g)
            h = self.grid_proj.from_grid(g).reshape(n, d, f, nc)
        elif self.glu_activation:
            nc = self.hidden_channels
            h = self.act(h[..., :nc], gate=h[..., nc:])
        else:
            h = self.act(h)

        return self.so3_linear_2(h)


class SeZMInteractionBlock(nn.Module):
    """SeZM interaction block: SO(2) conv + FFN with pre/post norms.

    sandwich_norm controls which norms are applied:
    [so2_pre, so2_post, ffn_pre, ffn_post]
    Default for water-mini: [False, True, True, False]
    """

    def __init__(
        self,
        lmax: int,
        mmax: int,
        channels: int,
        n_focus: int = 1,
        focus_dim: int = 0,
        mixing_layers: int = 3,
        n_atten_head: int = 1,
        radial_so2_mode: str = "degree_channel",
        radial_so2_rank: int = 1,
        n_radial: int = 16,
        ffn_neurons: int = 96,
        ffn_blocks: int = 1,
        ffn_so3_grid: bool = True,
        lebedev_quadrature: bool = True,
        glu_activation: bool = True,
        activation: str = "silu",
        sandwich_norm: Optional[list] = None,
        message_node_so3: bool = False,
        inverse_rescale: str = "retained",
        ffn_grid_mode: str = "swiglu",
        ffn_grid_precision: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.lmax = lmax
        self.channels = channels
        self.ffn_blocks_count = ffn_blocks

        if sandwich_norm is None:
            sandwich_norm = [False, True, True, False]

        self.pre_so2_norm = (
            EquivariantDegreeRMSNorm(lmax, channels)
            if sandwich_norm[0]
            else nn.Identity()
        )
        self.post_so2_norm = (
            EquivariantDegreeRMSNorm(lmax, channels)
            if sandwich_norm[1]
            else nn.Identity()
        )

        self.so2_conv = SO2Convolution(
            lmax=lmax,
            mmax=mmax,
            channels=channels,
            n_focus=n_focus,
            focus_dim=focus_dim,
            mixing_layers=mixing_layers,
            n_atten_head=n_atten_head,
            radial_so2_mode=radial_so2_mode,
            radial_so2_rank=radial_so2_rank,
            n_radial=n_radial,
            glu_activation=glu_activation,
            activation=activation,
            message_node_so3=message_node_so3,
            inverse_rescale=inverse_rescale,
        )

        self.pre_ffn_norms = nn.ModuleList()
        self.post_ffn_norms = nn.ModuleList()
        self.ffns = nn.ModuleList()
        for _ in range(ffn_blocks):
            self.pre_ffn_norms.append(
                EquivariantDegreeRMSNorm(lmax, channels)
                if sandwich_norm[2]
                else nn.Identity()
            )
            self.post_ffn_norms.append(
                EquivariantDegreeRMSNorm(lmax, channels)
                if sandwich_norm[3]
                else nn.Identity()
            )
            self.ffns.append(
                EquivariantFFN(
                    lmax=lmax,
                    channels=channels,
                    hidden_channels=ffn_neurons,
                    glu_activation=glu_activation,
                    activation=activation,
                    ffn_so3_grid=ffn_so3_grid,
                    lebedev_quadrature=lebedev_quadrature,
                    ffn_grid_mode=ffn_grid_mode,
                    ffn_grid_precision=ffn_grid_precision,
                )
            )

    def forward(self, x: Tensor, edge_cache: EdgeCache, radial_feat: Tensor) -> Tensor:
        """
        Args:
            x: (N, D, 1, C) canonical node layout
            edge_cache: EdgeCache
            radial_feat: (E, lmax+1, C)

        Returns:
            (N, D, 1, C) updated features
        """
        x_pre = self.pre_so2_norm(x)
        so2_out = self.so2_conv(x_pre.squeeze(2), edge_cache, radial_feat)
        so2_out = self.post_so2_norm(so2_out.unsqueeze(2))
        x = x + so2_out

        for i in range(self.ffn_blocks_count):
            x_ffn = self.pre_ffn_norms[i](x)
            y = self.ffns[i](x_ffn)
            y = self.post_ffn_norms[i](y)
            x = x + y

        return x
