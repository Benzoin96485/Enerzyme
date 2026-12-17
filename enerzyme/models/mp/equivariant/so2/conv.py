"""SO(2) convolution blocks for edge-aligned spherical features.

Adapted from fairchem v1 eSCN (Passaro & Zitnick, 2023; MIT license).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .utils import combine_complex_pair, order_block_sizes
from .coefficient_mapping import reorder_embedding


class SO2Conv(torch.nn.Module):
    """SO(2) convolution for a single nonzero order ``m``."""

    def __init__(
        self,
        m: int,
        sphere_channels: int,
        hidden_channels: int,
        edge_channels: int,
        lmax_list: list[int],
        mmax_list: list[int],
        act,
    ) -> None:
        super().__init__()
        self.hidden_channels = hidden_channels
        self.lmax_list = lmax_list
        self.mmax_list = mmax_list
        self.sphere_channels = sphere_channels
        self.num_resolutions: int = len(self.lmax_list)
        self.m = m
        self.act = act

        num_channels = 0
        for i in range(self.num_resolutions):
            num_coefficients = 0
            if self.mmax_list[i] >= m:
                num_coefficients = self.lmax_list[i] - m + 1
            num_channels = num_channels + num_coefficients * self.sphere_channels

        assert num_channels > 0

        self.fc1_dist = nn.Linear(edge_channels, 2 * self.hidden_channels)
        self.fc1_r = nn.Linear(num_channels, self.hidden_channels, bias=False)
        self.fc2_r = nn.Linear(self.hidden_channels, num_channels, bias=False)
        self.fc1_i = nn.Linear(num_channels, self.hidden_channels, bias=False)
        self.fc2_i = nn.Linear(self.hidden_channels, num_channels, bias=False)

    def forward(self, x_m: torch.Tensor, x_edge: torch.Tensor) -> torch.Tensor:
        x_edge = self.act(self.fc1_dist(x_edge))
        x_edge = x_edge.view(-1, 2, self.hidden_channels)

        x_r = self.fc1_r(x_m)
        x_r = x_r * x_edge[:, 0:1, :]
        x_r = self.fc2_r(x_r)

        x_i = self.fc1_i(x_m)
        x_i = x_i * x_edge[:, 1:2, :]
        x_i = self.fc2_i(x_i)

        return combine_complex_pair(x_r, x_i)


class SO2Block(torch.nn.Module):
    """SO(2) block: convolutions for all orders ``m`` including ``m=0``."""

    def __init__(
        self,
        sphere_channels: int,
        hidden_channels: int,
        edge_channels: int,
        lmax_list: list[int],
        mmax_list: list[int],
        act,
    ) -> None:
        super().__init__()
        self.sphere_channels = sphere_channels
        self.hidden_channels = hidden_channels
        self.lmax_list = lmax_list
        self.mmax_list = mmax_list
        self.num_resolutions: int = len(lmax_list)
        self.act = act

        num_channels_m0 = 0
        for i in range(self.num_resolutions):
            num_coefficients = self.lmax_list[i] + 1
            num_channels_m0 = num_channels_m0 + num_coefficients * self.sphere_channels

        self.fc1_dist0 = nn.Linear(edge_channels, self.hidden_channels)
        self.fc1_m0 = nn.Linear(num_channels_m0, self.hidden_channels, bias=False)
        self.fc2_m0 = nn.Linear(self.hidden_channels, num_channels_m0, bias=False)

        self.so2_conv = nn.ModuleList()
        for m in range(1, max(self.mmax_list) + 1):
            so2_conv = SO2Conv(
                m,
                self.sphere_channels,
                self.hidden_channels,
                edge_channels,
                self.lmax_list,
                self.mmax_list,
                self.act,
            )
            self.so2_conv.append(so2_conv)

    def forward(self, x, x_edge: torch.Tensor, mappingReduced):
        num_edges = len(x_edge)

        reorder_embedding(x, mappingReduced, to_degree=False)
        sizes = mappingReduced.order_sizes
        parts = x.embedding.split(order_block_sizes(sizes), dim=1)

        x_edge_0 = self.act(self.fc1_dist0(x_edge))

        x_0 = parts[0].contiguous().view(num_edges, self.fc1_m0.in_features)

        x_0 = self.fc1_m0(x_0)
        x_0 = x_0 * x_edge_0
        x_0 = self.fc2_m0(x_0)
        x_0 = x_0.view(num_edges, sizes[0], x.num_channels)

        orders = [x_0]

        for m, conv in enumerate(self.so2_conv, 1):
            x_m = parts[m].contiguous().view(num_edges, 2, sizes[m] * x.num_channels)
            orders.append(conv(x_m, x_edge).view(num_edges, 2 * sizes[m], x.num_channels))

        x.embedding = torch.cat(orders, dim=1)
        reorder_embedding(x, mappingReduced, to_degree=True)
        return x
