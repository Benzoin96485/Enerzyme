"""Degree-wise projections, polar frame rotations and antipodal grid products."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from ...basis.angular import spherical_harmonics
from ..degree_blocks import rms_norm
from ..rotation.wigner_cg import wigner_from_cg
from ..s2.lebedev import load_lebedev_rule, resolve_lebedev_precision
from ..so2.utils import so2_expand_index


def quadrature(lmax):
    """Store one representative of each antipodal pair and twice its weight."""
    points, weights = load_lebedev_rule(resolve_lebedev_precision(lmax))
    points = torch.from_numpy(points)
    # Tied absolute coordinates differ by a few ulps in the stored rule.
    # Select by pair index so neither endpoint can be counted twice.
    opposite = (points @ points.T).argmin(1)
    keep = torch.arange(len(points)) < opposite
    y = spherical_harmonics(points[keep], lmax, layout="e3nn", normalization="component")
    degree = torch.tensor([j for j in range(lmax + 1) for _ in range(2 * j + 1)])
    even = torch.where(degree % 2 == 0)[0]
    odd = torch.where(degree % 2 == 1)[0]
    return y[:, even], y[:, odd], 2 * torch.from_numpy(weights)[keep], torch.cat((even, odd)).argsort()


def grid_product(features, shift, tables):
    """Project a(b+shift) exactly, separating even and odd parts under inversion."""
    even, odd, weights, order, restore = tables
    parity = features.index_select(1, order)
    a, b = (even @ parity[:, : even.size(1)]).chunk(2, -1)
    c, d = (odd @ parity[:, even.size(1) :]).chunk(2, -1)
    b = b + shift[:, None]
    # Y_l(-n) = (-1)^l Y_l(n). Integrate both points without forming -n.
    plus = (even.T * weights) @ (a * b + c * d)
    minus = (odd.T * weights) @ (a * d + c * b)
    return torch.cat((plus, minus), 1).index_select(1, restore)


def order_rows(lmax, mmax):
    """Gather signed orders in (+m,-m) order, sharing their radial gates."""
    rows = [
        j * j + j + k
        for m in range(mmax + 1)
        for k in ((m, -m) if m else (0,))
        for j in range(m, lmax + 1)
    ]
    _, radial = so2_expand_index(mmax, lmax)
    return torch.tensor(rows), radial


def polar_rotation(u, lmax, rows):
    """Align the bond with the e3nn polar y axis, then keep the requested orders."""
    axis = F.one_hot(u.abs().argmin(-1), 3).to(u)
    x = F.normalize(torch.linalg.cross(u, axis), dim=-1)
    frame = torch.stack((x, u, torch.linalg.cross(x, u)), 1)
    return wigner_from_cg(frame, lmax).index_select(1, rows)


class DegreeLinear(nn.Module):
    """Bias-free channel maps shared over all components of the same degree."""

    def __init__(self, lmax, inputs, outputs, scale=1.0, eps=None):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(lmax + 1, inputs, outputs) * (scale / math.sqrt(inputs)))
        self.eps = eps
        if eps is not None:
            self.gain = nn.Parameter(torch.ones(lmax + 1, inputs))

    def forward(self, x):
        parts = []
        for j, weight in enumerate(self.weight.unbind()):
            part = x[:, j * j : (j + 1) ** 2]
            if self.eps is not None:
                part = rms_norm(part, self.eps) * self.gain[j]
            parts.append(part @ weight)
        return torch.cat(parts, 1)
