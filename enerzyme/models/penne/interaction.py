"""PENNe virtual-site interactions, supplementary equations S1–S7."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from ..mp.nn.mlp import gelu_mlp
from ..mp.block import Block, BlockState
from ..mp.head import FeatureHead
from ..mp.ops import scatter_sum
from ..mp.ops.sites import site_vectors
from ..mp.ops.geometry import pair_distance
from ..mp.basis.envelope import power_window
from .radial import fourier, tile_size


class ChargeFeatureHead(FeatureHead):
    def __init__(self):
        super().__init__(equi_field="atom_vector_feature")
        self.output_fields += ("charge_feature",)

    def forward(self, state, ctx, taps, inputs):
        out = super().forward(state, ctx, taps, inputs)
        out["charge_feature"] = state.aux["charge"]
        return out


@dataclass(frozen=True)
class ExpertRows:
    """Cache the receiver partition, not the live radial or virtual-site features."""
    cutoff: float | None
    chunk_size: int
    defer = True
    force_input_fields = ("Za",)

    @property
    def force_cache_key(self):
        return "expert_rows", self.cutoff

    @staticmethod
    def partition(mask):
        return mask.nonzero().flatten(), (~mask).nonzero().flatten()

    def prepare(self, ctx):
        graph = ctx.within(self.cutoff) if self.cutoff is not None else ctx
        mask = ctx.inputs["Za"].index_select(0, graph.receiver) == 1
        if not self.chunk_size or ctx.num_edges <= self.chunk_size:
            return {(0, None): self.partition(mask)}
        size = min(graph.num_edges, self.chunk_size)
        return {(start, size): self.partition(mask[start:start + size])
                for start in range(0, max(1, graph.num_edges), max(1, size))}


class SiteInteraction(Block):
    """Project nodes once, then evaluate only the expert selected by the receiver."""

    def __init__(self, width, channels, num_rbf, dim_interaction, hidden, cutoff,
                 first, prune, routed, chunk_size, radial_offset, radial_width, allow_deferred):
        super().__init__()
        self.channels = channels
        self.first, self.prune, self.routed = first, prune, routed
        self.cutoff, self.chunk_size = cutoff, chunk_size
        self.radial_offset, self.radial_width = radial_offset, radial_width
        self.allow_deferred = allow_deferred
        self.register_buffer("modes", torch.arange(1, num_rbf + 1), persistent=False)
        self.nodes = nn.Linear(width + 1 + channels, 2 * dim_interaction, bias=False)
        # At t=0 the C+1 radial inputs are identical and all vv differences vanish.
        # A single matrix represents the sum of their projections exactly.
        pair_width = num_rbf if first else (channels + 1) * num_rbf + channels**2
        self.geometry = nn.Linear(pair_width, dim_interaction, bias=False)
        self.experts = nn.ModuleList(
            gelu_mlp([dim_interaction, *hidden, width + 1 + channels]) for _ in range(2)
        )

    def _messages(self, i, j, vec, distance, radial, v, left, right, routes):
        # Enerzyme stores r_j + image - r_i. S1 uses its negative.
        if radial is None:
            # Deferred on large graphs so checkpointing also covers this expansion.
            radial = fourier(distance, self.cutoff, self.modes)
        if self.first:
            rv = v.index_select(0, i) - vec.unsqueeze(-1)
        else:
            rv, nv = site_vectors(v, vec.unsqueeze(-1), i)
            nv = fourier(nv, self.cutoff, self.modes).flatten(1)
            other = v.index_select(0, j)
            vv = pair_distance(rv, other)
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
        weight = power_window(distance[:, None], self.cutoff, 2) * 0.01
        scalar = raw[:, :-self.channels] * weight
        coeff = raw[:, -self.channels:].tanh() * (0.5 * weight)
        messages = torch.cat((scalar, (rv * coeff[:, None]).flatten(1)), 1)
        summed = scatter_sum(messages, i, len(v))
        # Two segment sums implement rho_ji - rho_ij without a reverse-edge map.
        incoming = scatter_sum(scalar[:, -1], j, len(v))
        return summed, incoming

    def routes(self, ctx, graph, i, start=0, size=None):
        if self.routed:
            prepared = ctx.cache.get(("expert_rows", self.cutoff if self.prune else None))
            if prepared is not None and (start, size) in prepared:
                return prepared[start, size]

        def route():
            mask = ctx.inputs["Za"].index_select(0, i) == 1
            return ExpertRows.partition(mask) if self.routed else mask

        return graph.cached(("expert", start, size), route)

    def forward(self, state, ctx):
        if self.first and ctx.rbf.shape != (ctx.num_edges, self.radial_width):
            if not (self.allow_deferred and ctx.rbf.shape == (ctx.num_edges, 0)
                    and tile_size(ctx.num_edges, self.chunk_size) < ctx.num_edges):
                raise ValueError(f"PENNe requires rbf [E, {self.radial_width}]")
        fixed = ctx.inputs.get("_site_edges")
        if fixed is None:
            graph = ctx.within(self.cutoff) if self.prune else ctx
        else:
            indices, groups = fixed[self.cutoff]
            graph = ctx.subset(indices, key=("sites", self.cutoff))
        h, v = state.scalar, state.equi
        core = ctx.inputs["initial_core"]
        q = ctx.inputs["initial_charge"] if self.first else state.aux["charge"]
        count = graph.num_edges
        # A pruned edge count can be symbolic inside a coordinate VJP.
        # If the parent fits, so does every subset. Avoid specializing a
        # Python loop on the number of neighbors left after the cutoff.
        single = fixed is not None or tile_size(ctx.num_edges, self.chunk_size) == ctx.num_edges
        if hasattr(self, "fn") and single and graph.rbf.shape[1]:
            from ..mp.recipe.bind_penne import execute

            result = execute(self, state, ctx, graph, q, core, groups if fixed is not None else None)
            if result is not None:
                return result
        virtual = ((q - core) / self.channels)[:, None].expand(-1, self.channels)
        left, right = self.nodes(torch.cat((h, core[:, None], virtual), 1)).chunk(2, 1)
        size = count if single else tile_size(count, self.chunk_size)
        nuclear = None
        if graph.rbf.shape[1]:
            nuclear = graph.rbf.narrow(1, self.radial_offset, self.modes.numel())
        elif size == count:
            # Pruned subsets can fit in one tile, and fixed replay has its own
            # edge list. Share that tile across steps with the same cutoff.
            nuclear = graph.cached(("fourier", self.cutoff), lambda: fourier(graph.dist, self.cutoff, self.modes))
        summed = incoming = None
        for start in (0,) if single else range(0, max(1, count), max(1, size)):
            part = slice(None) if single else slice(start, start + size)
            i, j = graph.receiver[part], graph.sender[part]
            r = graph.dist[part]

            routes = groups if fixed is not None else self.routes(ctx, graph, i, start, None if single else size)
            radial = nuclear[part] if nuclear is not None else None
            args = (i, j, graph.vec[part], r, radial, v, left, right, routes)
            # torch.func.vjp disables the saved tensor hooks used by checkpoint.
            if (not single and size < count and torch.is_grad_enabled()
                    and not torch._C._are_functorch_transforms_active()):
                a, b = checkpoint(self._messages, *args, use_reentrant=False, preserve_rng_state=False)
            else:
                a, b = self._messages(*args)
            summed = a if summed is None else summed + a
            incoming = b if incoming is None else incoming + b
        dh, rho, dv = summed.split((h.shape[1], 1, self.channels * 3), 1)
        return BlockState(h + dh, v + dv.view_as(v), aux={"charge": q + (incoming - rho[:, 0])})
