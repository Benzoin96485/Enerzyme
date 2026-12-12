"""PENNe virtual-site interactions, supplementary equations S1–S7."""

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from ..mp.nn.mlp import gelu_mlp
from ..mp.block import Block, BlockState
from ..mp.head import FeatureHead
from ..mp.nn.md_kernels import md_edge_limit
from ..mp.ops import safe_norm, scatter_sum


class ChargeFeatureHead(FeatureHead):
    def __init__(self):
        super().__init__(equi_field="atom_vector_feature")
        self.output_fields += ("charge_feature",)

    def forward(self, state, ctx, taps, inputs):
        out = super().forward(state, ctx, taps, inputs)
        out["charge_feature"] = state.aux["charge"]
        return out


class SiteInteraction(Block):
    """Project nodes once, then evaluate only the expert selected by the receiver."""

    def __init__(self, width, channels, num_rbf, dim_interaction, hidden, cutoff,
                 first, prune, routed, chunk_size):
        super().__init__()
        self.channels = channels
        self.first, self.prune, self.routed = first, prune, routed
        self.cutoff, self.chunk_size = cutoff, chunk_size
        self.register_buffer("modes", torch.arange(1, num_rbf + 1), persistent=False)
        self.nodes = nn.Linear(width + 1 + channels, 2 * dim_interaction, bias=False)
        # At t=0 the C+1 radial inputs are identical and all vv differences vanish.
        # A single matrix represents the sum of their projections exactly.
        pair_width = num_rbf if first else (channels + 1) * num_rbf + channels**2
        self.geometry = nn.Linear(pair_width, dim_interaction, bias=False)
        self.experts = nn.ModuleList(
            gelu_mlp([dim_interaction, *hidden, width + 1 + channels]) for _ in range(2)
        )

    def fourier(self, r):
        x = r[..., None] / self.cutoff
        return (x * torch.pi * self.modes).sin() * (1 - x).clamp_min(0).pow(6)

    def _messages(self, i, j, vec, distance, radial, v, left, right, routes):
        # Enerzyme stores r_j + image - r_i. S1 uses its negative.
        rv = v.index_select(0, i) - vec.unsqueeze(-1)
        if not self.first:
            nv = self.fourier(safe_norm(rv, dim=1)).flatten(1)
            other = v.index_select(0, j)
            vv = safe_norm(rv.unsqueeze(-1) - other.unsqueeze(-2), dim=1).flatten(1)
            radial = torch.cat((radial, nv, vv - distance[:, None]), dim=1)
        x = self.geometry(radial) + left.index_select(0, i) + right.index_select(0, j)
        if self.routed:
            hydrogen, heavy = routes
            h = self.experts[0](x.index_select(0, hydrogen))
            z = self.experts[1](x.index_select(0, heavy))
            raw = x.new_empty((len(i), h.shape[1]), dtype=h.dtype)
            raw.index_copy_(0, hydrogen, h)
            raw.index_copy_(0, heavy, z)
        else:
            raw = torch.where(routes[:, None], self.experts[0](x), self.experts[1](x))
        weight = (1 - distance[:, None] / self.cutoff).clamp_min(0).square() * 0.01
        scalar = raw[:, :-self.channels] * weight
        coeff = raw[:, -self.channels:].tanh() * (0.5 * weight)
        messages = torch.cat((scalar, (rv * coeff[:, None]).flatten(1)), 1)
        summed = scatter_sum(messages, i, len(v))
        # Two segment sums implement rho_ji - rho_ij without a reverse-edge map.
        incoming = scatter_sum(scalar[:, -1], j, len(v))
        return summed, incoming

    def forward(self, state, ctx):
        fixed = ctx.inputs.get("_site_edges")
        if fixed is None:
            graph = ctx.within(self.cutoff) if self.prune else ctx
        else:
            indices, groups = fixed[self.cutoff]
            graph = ctx.subset(indices, key=("sites", self.cutoff))
        h, v = state.scalar, state.equi
        core = ctx.inputs["initial_core"]
        q = ctx.inputs["initial_charge"] if self.first else state.aux["charge"]
        virtual = ((q - core) / self.channels)[:, None].expand(-1, self.channels)
        left, right = self.nodes(torch.cat((h, core[:, None], virtual), 1)).chunk(2, 1)
        count = graph.num_edges
        limit = md_edge_limit(count) or self.chunk_size
        size = min(limit, count) if limit and fixed is None else count
        summed = incoming = None
        for start in range(0, max(1, count), max(1, size)):
            part = slice(start, start + size)
            i, j = graph.receiver[part], graph.sender[part]
            r = graph.dist[part]

            def route():
                mask = ctx.inputs["Za"].index_select(0, i) == 1
                if self.routed:
                    return mask.nonzero().flatten(), (~mask).nonzero().flatten()
                return mask

            routes = groups if fixed is not None else graph.cached(("expert", start, size), route)
            if size < count:
                radial = self.fourier(r)
            else:
                radial = graph.cached(("fourier", self.cutoff), lambda: self.fourier(r))
            args = (i, j, graph.vec[part], r, radial, v, left, right, routes)
            if size < count and torch.is_grad_enabled():
                a, b = checkpoint(self._messages, *args, use_reentrant=False, preserve_rng_state=False)
            else:
                a, b = self._messages(*args)
            summed = a if summed is None else summed + a
            incoming = b if incoming is None else incoming + b
        dh, rho, dv = summed.split((h.shape[1], 1, self.channels * 3), 1)
        return BlockState(h + dh, v + dv.view_as(v), aux={"charge": q + (incoming - rho[:, 0])})
