"""HyFF Pro spherical transport and quadrature FFN (Wang, section 2.4)."""

import torch
from torch import nn
from torch.nn import functional as F

from ..mp.block import Block, BlockState
from ..mp.core import FieldEmbed
from ..mp.equivariant.so2.ops import uvSO2MLinear
from ..mp.equivariant.sph.polar import DegreeLinear, grid_product, order_rows, polar_rotation, quadrature
from ..mp.ops import scatter_sum
from .common import coordination, switch


class ProInput(FieldEmbed):
    def __init__(self, spec, lmax, mmax):
        super().__init__(width=spec.hidden)
        self.lmax = lmax
        # Gather only the retained rows in m-major order. HyFF uses the
        # transpose directly, without eSCN inverse truncation rescaling.
        rows, radial = order_rows(lmax, mmax)
        self.register_buffer("rows", rows, persistent=False)
        self.register_buffer("radial", radial, persistent=False)
        even, odd, weights, restore = quadrature(lmax)
        self.register_buffer("even", even, persistent=False)
        self.register_buffer("odd", odd, persistent=False)
        self.register_buffer("weights", weights, persistent=False)
        self.register_buffer("order", restore.argsort(), persistent=False)
        self.register_buffer("restore", restore, persistent=False)

    def forward(self, inputs, ctx):
        s = super().forward(inputs, ctx).scalar
        rotation = polar_rotation(ctx.unit(), self.lmax, self.rows)
        tables = self.even.to(s), self.odd.to(s), self.weights.to(s), self.order, self.restore
        return BlockState(
            s, edge=rotation, aux={"rbf": ctx.rbf, "radial": self.radial, "tables": tables}
        )


class ProBlock(Block):
    def __init__(self, spec, count, index, lmax, mmax, ffn, c3):
        super().__init__()
        h, t, e, r = spec.hidden, spec.tensor, spec.edge, spec.radial
        eps = 0.1 if c3 else 1.0
        self.h, self.t, self.e = h, t, e
        self.lmax = lmax
        self.first = index == 0
        self.c3 = c3
        self.cutoff = spec.cutoffs[index]
        self.avg = max(4.0, 0.25 * self.cutoff**3)
        self.typical = max(4.0, 0.25 * spec.cutoffs[-1] ** 3)
        self.norm = nn.LayerNorm(h)
        self.sender = nn.Linear(h, e)
        self.receiver = nn.Linear(h, e, bias=False)
        self.condition = nn.Linear(h, 2 * r, bias=False)
        self.rbf = nn.Linear(count, r)
        groups = sum(lmax + 1 - m for m in range(mmax + 1))
        # At depth zero only the scalar source and receiver are nonzero.
        filters = 2 if self.first else groups + 1
        self.filter = nn.Sequential(
            nn.SiLU(), nn.Linear(r, r), nn.SiLU(), nn.Linear(r, filters * e, bias=False)
        )
        self.axial = nn.Linear(e if self.first else (lmax + 1) * e, (lmax + 1) * e, bias=False)
        self.bias = nn.Parameter(torch.zeros(e))
        if not self.first:
            self.project = DegreeLinear(lmax, t, 2 * e, eps=eps)
            self.transverse = nn.ModuleList(
                uvSO2MLinear(m, e, e, lmax + 1 - m, lmax + 1 - m, weight_type="w1")
                for m in range(1, mmax + 1)
            )
        self.inv = DegreeLinear(lmax, e, 2 * e)
        self.up = nn.Linear(h + (lmax + 2) * e + 6, 2 * spec.mlp)
        self.down = nn.Linear(spec.mlp, h + (lmax + 1) * t)
        self.agg = DegreeLinear(lmax, e, t, scale=len(spec.cutoffs) ** -0.5)
        self.grid_in = DegreeLinear(lmax, t, 2 * ffn, eps=eps)
        self.grid_scalar = nn.Linear(h, ffn)
        self.grid_out = DegreeLinear(lmax, ffn, t, scale=0.1) if index < len(spec.cutoffs) - 1 else None
        self.to_scalar = nn.Linear(ffn, h, bias=False)
        self.register_buffer(
            "degree", torch.tensor([j for j in range(lmax + 1) for _ in range(2 * j + 1)]), persistent=False
        )

    def transport(self, state, ctx, norm, env):
        src, dst = ctx.sender, ctx.receiver
        n = self.lmax + 1
        left, right = self.condition(norm).chunk(2, -1)
        rad = self.filter(self.rbf(state.aux["rbf"]) + left[src] + right[dst]).unflatten(-1, (-1, self.e))
        scalar = self.sender(norm)[src] + self.receiver(norm)[dst] * rad[:, 0]
        rotation = state.edge
        if self.first:
            axial = scalar * rad[:, 1]
            rotation = rotation[:, :n]
        else:
            left, right = self.project(state.equi).chunk(2, -1)
            local = torch.bmm(rotation, left[src] + right[dst])
            local = torch.cat((local[:, :1] + scalar[:, None], local[:, 1:]), 1)
            local = local * rad[:, 1:].index_select(1, state.aux["radial"])
            axial = local[:, :n].flatten(1)
        out = self.axial(axial).unflatten(-1, (n, self.e))
        parts = [out[:, :1] + self.bias, out[:, 1:]]
        if not self.first:
            offset = n
            for m, layer in enumerate(self.transverse, 1):
                width = 2 * (n - m)
                pair = local[:, offset : offset + width].reshape(len(src), 2, (n - m) * self.e)
                parts.append(layer(pair).reshape(len(src), width, self.e))
                offset += width
        msg = torch.cat(parts, 1) * (env / self.avg)[:, None, None]
        return scatter_sum(torch.bmm(rotation.transpose(1, 2), msg), dst, ctx.num_nodes)

    def forward(self, state, ctx):
        def geometry():
            env = switch(ctx.dist, self.cutoff, 1.0, self.c3)
            degree = scatter_sum(env, ctx.receiver, ctx.num_nodes)
            return env, coordination(degree, self.typical)

        env, coord = ctx.cached(("hyff_pro", self.cutoff), geometry)
        if hasattr(self, "fn"):
            from ..mp.recipe.bind_pro import step

            result = step(self, state, ctx, env, coord)
            if result is not None:
                return result
        norm = self.norm(state.scalar)
        agg = self.transport(state, ctx, norm, env)
        u, v = self.inv(agg).chunk(2, -1)
        uv = u * v
        dots = [uv[:, j * j : (j + 1) ** 2].sum(1) for j in range(self.lmax + 1)]
        inputs = torch.cat((norm, agg[:, 0], *dots, coord, ctx.inputs["electronic_state"]), -1)
        a, b = self.up(inputs).chunk(2, -1)
        update = self.down(F.silu(a) * b)
        s = state.scalar + update[:, : self.h]
        gates = update[:, self.h :].unflatten(-1, (self.lmax + 1, self.t))
        x = self.agg(agg) * (1 + gates.index_select(1, self.degree))
        if not self.first:
            x = x + state.equi
        # Y00=1, so scalar injection commutes with the grid transform.
        product = grid_product(self.grid_in(x), self.grid_scalar(self.norm(s)), state.aux["tables"])
        product = product * torch.rsqrt(1 + product.square().sum(1, keepdim=True) / 16)
        equivariant = x + self.grid_out(product) if self.grid_out is not None else None
        return BlockState(s + self.to_scalar(product[:, 0]), equivariant, state.edge, state.aux)
