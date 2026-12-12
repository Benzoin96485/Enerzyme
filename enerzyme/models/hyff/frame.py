"""Andante and Largo edge-frame mixing via Cartesian projectors."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .cartesian import aggregate, geometry
from .common import switch


class FrameLayer(nn.Module):
    """m=0 mixes densely and supplies gates for the transverse components."""

    def __init__(self, channels, scalar_only, initial):
        super().__init__()
        self.initial = initial
        c = channels
        inputs = 2 if scalar_only else 4
        self.m0 = nn.Linear((inputs if initial else 3) * c, 3 * c)
        self.gate = nn.Linear(c, (2 if scalar_only else 5) * c)
        if not scalar_only:
            self.m1 = nn.Linear(2 * c, 2 * c, bias=False)
            self.m2 = nn.Linear(c, c, bias=False)

    def forward(self, axial, plane, traceless):
        s, a, b = self.m0(axial).chunk(3, -1)
        az, bz, *rest = self.gate(s).sigmoid().split(s.size(-1), -1)
        out = torch.cat((F.silu(s), az * a, bz * b), -1)
        if not self.initial:
            out = out + axial
        if plane is not None:
            g1, g2 = torch.cat(rest[:2], -1), rest[2]
            p, t = self.m1(plane) * g1[:, None], self.m2(traceless) * g2[:, None]
            plane, traceless = (p, t) if self.initial else (plane + p, traceless + t)
        return out, plane, traceless


class FrameMixing(nn.Module):
    def __init__(self, hidden, tensor, count, edge, index, cutoff, prune):
        super().__init__()
        self.first = index == 0
        self.radius = cutoff
        self.prune = prune
        depth, c = (3, 2 * edge) if index < 3 else (1, edge)
        self.s = nn.Linear(hidden, c)
        if not self.first:
            self.v = nn.Linear(tensor, c, bias=False)
            self.t = nn.Linear(tensor, c, bias=False)
        self.radial = nn.Sequential(nn.Linear(count, c), nn.SiLU(), nn.Linear(c, c if self.first else 4 * c))
        self.layers = nn.ModuleList(FrameLayer(c, self.first, i == 0) for i in range(depth))
        self.exit = nn.ModuleList(nn.Linear(c, size, bias=False) for size in (hidden, tensor, tensor))

    def forward(self, norm, state, ctx):
        graph = ctx.within(self.radius) if self.prune else ctx
        src = graph.sender
        u, b, q = graph.cached("hyff_angles", lambda: geometry(graph, state.aux["stf"]))
        env = graph.cached(
            ("hyff_switch", self.radius, 1.0, False), lambda: switch(graph.dist, self.radius, 1.0, False)
        )
        r = self.radial(graph.rbf)
        s = self.s(norm)[src]
        plane = traceless = None
        if self.first:
            axial = torch.cat((s, r), -1)
        else:
            c = s.size(-1)
            r0, r1, r2 = r.split((c, 2 * c, c), -1)
            v, t = self.v(state.equi[0])[src], self.t(state.equi[1])[src]
            vu = (v * u).sum(1)
            tu = torch.bmm(b.transpose(1, 2), t)
            utu = (tu * u).sum(1)
            axial = torch.cat((s, r0, vu, math.sqrt(1.5) * utu), -1)
            w = math.sqrt(2.0) * (tu - u * utu[:, None])
            plane = torch.cat((v - u * vu[:, None], w), -1) * r1[:, None]
            traceless = (t - 1.5 * q * utu[:, None] - math.sqrt(2.0) * torch.bmm(b, w)) * r2[:, None]
        for layer in self.layers:
            axial, plane, traceless = layer(axial, plane, traceless)
        s, a, d = axial.chunk(3, -1)
        v, t = u * a[:, None], math.sqrt(1.5) * q * d[:, None]
        if not self.first:
            p, w = plane.chunk(2, -1)
            v, t = v + p, t + math.sqrt(2.0) * torch.bmm(b, w) + traceless
        weight = 0.25 * env[:, None]
        values = aggregate(graph, s * weight, v * weight[:, None], t * weight[:, None])
        return tuple(proj(x) for proj, x in zip(self.exit, values))
