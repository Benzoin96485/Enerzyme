"""Per-forward HyFF geometry and shared molecular conditioning."""

import math

import torch
from torch import nn

from ..mp.basis.radial import GaussianSmearing
from ..mp.ops import segment_softmax


def switch(r, cutoff, width, c3):
    # Evaluate from the outside to avoid cancellation near the cutoff.
    x = ((cutoff - r) / width).clamp(0, 1)
    if c3:
        return x**4 * (35 + x * (-84 + x * (70 - 20 * x)))
    return x**3 * (10 + x * (-15 + 6 * x))


class RadialBasis(GaussianSmearing):
    def __init__(self, count, cutoff, family):
        super().__init__(0.0, cutoff, count)
        self.cutoff = cutoff
        self.clamped = family in ("flash", "pro")
        self.cosine = family != "pro"

    def forward(self, r):
        if self.clamped:
            x = ((r - 0.55) / 0.4).clamp(0, 1)
            bridge = 0.55 + 0.4 * x**4 * (20 + x * (-45 + x * (36 - 10 * x)))
            r = torch.where(r >= 0.95, r, bridge)
        basis = super().forward(r)
        if self.cosine:
            basis = basis * (0.5 + 0.5 * torch.cos(r * (math.pi / self.cutoff)))[:, None]
        return basis


def coordination(degree, typical):
    return torch.stack((torch.log1p(degree / typical), degree / (degree + typical)), -1)


class ElectronicAttention(nn.Module):
    """Distribute each graph's Q and S independently across its atoms."""

    def __init__(self, hidden, chem=0):
        super().__init__()
        self.film = bool(chem)
        width = 16 if chem else 8
        self.norm = nn.LayerNorm(hidden, elementwise_affine=self.film)
        self.score = nn.Sequential(nn.Linear(hidden + chem + 3, width), nn.SiLU(), nn.Linear(width, 2))
        self.inject = nn.Linear(2, hidden * (2 if chem else 1), bias=False)

    def forward(self, s, ctx):
        graphs = ctx.inputs["graph_state"]
        batch = ctx.batch
        if batch is None:
            batch = s.new_zeros(len(s), dtype=torch.long)
        graph = graphs.index_select(0, batch)
        parts = [self.norm(s)]
        if self.film:
            parts.append(ctx.inputs["element_embedding"])
        logits = self.score(torch.cat((*parts, graph), -1))
        weights = segment_softmax(logits, batch, len(graphs), detach_max=True)
        allocation = weights * graph[:, :2]
        shift = self.inject(allocation)
        if self.film:
            scale, shift = shift.chunk(2, -1)
            s = s * (1 + 0.25 * scale.tanh())
        return s + shift, allocation
