"""Static role partition and packed neighbourhoods for E2Former-V3 (Sec. 3.2–3.4).

Indices in an attention graph are local to its query and key banks. Periodic
images share a key row, but retain separate edges, displacements and cutoffs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..mp.block import BlockState
from ..mp.core import Embed
from ..mp.equivariant.kernels import triton_kernels_available
from ..mp.head import Head
from ..mp.nn.radial_mlp import PairRadialMLP
from ..mp.ops import scatter_sum


def partition_atoms(numbers: Tensor, flash: bool, hoh_o_mask: Tensor | None):
    """Return high/low row indices and the inverse of their concatenation."""
    low = numbers == 1
    if flash:
        if hoh_o_mask is None:
            raise ValueError("Flash requires a fixed hoh_o_mask (all zeros for a system without water)")
        if hoh_o_mask.shape != numbers.shape:
            raise ValueError("hoh_o_mask must have the same shape as Za")
        valid = (hoh_o_mask == 0) | ((hoh_o_mask == 1) & (numbers == 8))
        low = low | hoh_o_mask.bool()
        # Exclude invalid rows from both partitions. Check the lengths that
        # nonzero already returns, avoiding a device assertion or extra sync.
        high_ids = (valid & ~low).nonzero(as_tuple=True)[0]
        low_ids = (valid & low).nonzero(as_tuple=True)[0]
        if high_ids.numel() + low_ids.numel() != numbers.numel():
            raise ValueError("hoh_o_mask must be binary and mark only water oxygens")
    else:
        high_ids = (~low).nonzero(as_tuple=True)[0]
        low_ids = low.nonzero(as_tuple=True)[0]
    order = torch.cat((high_ids, low_ids))
    restore = torch.empty_like(order).scatter_(0, order, torch.arange(order.numel(), device=order.device))
    return high_ids, low_ids, restore


class Neighbors(NamedTuple):
    index: Tensor
    slots: Tensor

    def pad(self, x):
        rows, k = self.index.shape
        return x.new_zeros(rows * k, x.size(1)).index_copy_(0, self.slots, x).view(rows, k, -1)


def padded_neighbors(i, j, rows):
    """Build exact N×K tables once per mask, without truncation or a distance sort."""
    count = i.new_zeros(rows).scatter_add_(0, i, torch.ones_like(i))
    k = int(count.max())
    # Switch to COO on highly skewed graphs.
    if rows * k > 4 * i.numel():
        return None
    order = i.argsort(stable=True)
    starts = (count.cumsum(0) - count).index_select(0, i)
    rank = torch.empty_like(i).scatter_(0, order, torch.arange(i.numel(), device=i.device))
    slots = i * k + rank - starts
    index = j.new_zeros(rows * k).scatter_(0, slots, j)
    return Neighbors(index.view(rows, k), slots)


class RoleGraph(NamedTuple):
    i: Tensor
    j: Tensor
    edges: Tensor
    query_atoms: Tensor
    source_atoms: Tensor
    high_rows: Tensor | None
    low_rows: Tensor | None
    neighbors: Neighbors | None
    rbf: Tensor | None = None
    cutoff: Tensor | None = None
    sh: Tensor | None = None

    def with_geometry(self, ctx):
        return RoleGraph(
            self.i, self.j, self.edges, self.query_atoms, self.source_atoms,
            self.high_rows, self.low_rows, self.neighbors,
            rbf=ctx.rbf.index_select(0, self.edges),
            cutoff=ctx.cutoff_values.index_select(0, self.edges).unsqueeze(-1),
            sh=ctx.spherical_harmonics(2).index_select(0, self.edges),
        )


def role_graph(high_ids, low_ids, i, j, role, union_ratio, use_triton):
    """Restrict target/source roles, optionally remapping the reachable A2H bank."""
    n = high_ids.numel()
    high_rows = low_rows = None
    if role == "H2A":
        edges = (j < n).nonzero(as_tuple=True)[0]
        target = torch.cat((high_ids, low_ids))
        source = high_ids
    else:
        to_high = role == "A2H"
        edges = ((i < n) if to_high else (i >= n)).nonzero(as_tuple=True)[0]
        target = high_ids if to_high else low_ids
        source = torch.cat((high_ids, low_ids))
    receiver = i.index_select(0, edges)
    if role == "A2L":
        receiver = receiver - n
    sender = j.index_select(0, edges)
    if role == "A2H" and union_ratio and edges.numel():
        reached = torch.zeros_like(source, dtype=torch.bool).index_fill_(0, sender, True)
        keep = reached.nonzero(as_tuple=True)[0]
        if keep.numel() <= union_ratio * source.numel():
            # Order within each stream is preserved. Compress BEFORE lifting
            # low-resolution rows to the high width and computing keys/values.
            high_rows = reached[:n].nonzero(as_tuple=True)[0]
            low_rows = reached[n:].nonzero(as_tuple=True)[0]
            source = source.index_select(0, keep)
            sender = (reached.long().cumsum(0) - 1).index_select(0, sender)
    table = None
    if use_triton and edges.numel():
        table = padded_neighbors(receiver, sender, target.numel())
    return RoleGraph(receiver, sender, edges, target, source, high_rows, low_rows, table)


@dataclass(frozen=True)
class BankTopology:
    """Partition atoms and select discrete source rows outside the coordinate VJP."""

    water: bool
    routes: tuple
    source_union_ratio: float = 0
    defer: bool = False
    force_cache_key = "atom_banks"

    @property
    def force_input_fields(self):
        return ("Za", "hoh_o_mask") if self.water else ("Za",)

    def build(self, inputs, receiver, sender, triton=False):
        high, low, restore = partition_atoms(inputs["Za"], self.water, inputs.get("hoh_o_mask"))
        i, j = restore.index_select(0, receiver), restore.index_select(0, sender)
        graphs = {
            route: role_graph(high, low, i, j, route, self.source_union_ratio,
                              triton and (self.water or route != "A2L"))
            for route in self.routes
        }
        return high, low, restore, graphs

    def prepare(self, ctx):
        return ctx.cached(self.force_cache_key, lambda: self.build(ctx.inputs, ctx.receiver, ctx.sender))


class DegreeMessages(nn.Module):
    """Eq. 6, using the same all-source graph as the corresponding attention."""

    def __init__(self, node_width, num_rbf, hidden, width):
        super().__init__()
        self.width = width
        self.radial = nn.ModuleList(PairRadialMLP(num_rbf, node_width, hidden, width) for _ in range(3))

    def forward(self, nodes, graph):
        target = nodes.index_select(0, graph.query_atoms)
        n = target.size(0)
        if not n:
            return nodes.new_empty((0, 9, self.width))
        source = nodes.index_select(0, graph.source_atoms)
        z = scatter_sum(graph.cutoff, graph.i, n).clamp_min(1e-8)
        weight = graph.cutoff / z.index_select(0, graph.i)
        result = []
        for degree, radial in enumerate(self.radial):
            channels = radial(graph.rbf, target, source, graph.i, graph.j) * weight
            sh = graph.sh[:, degree**2:(degree + 1)**2]
            messages = sh.unsqueeze(-1) * channels.unsqueeze(1)
            result.append(scatter_sum(messages, graph.i, n))
        return torch.cat(result, dim=1)


class RoleEmbed(Embed):
    input_fields = ("atom_embedding",)

    def __init__(self, node_width, num_rbf, hidden, widths, flash, union_ratio, use_triton):
        super().__init__()
        self.flash = flash
        self.union_ratio = union_ratio
        self.use_triton = use_triton
        self.high = DegreeMessages(node_width, num_rbf, hidden, widths[0])
        self.low = DegreeMessages(node_width, num_rbf, hidden, widths[1])

    def topology_request(self):
        # Defer the eager choice of padded kernels to the live embedding.
        routes = ("A2H", "A2L") if self.flash else ("A2H", "A2L", "H2A")
        return BankTopology(self.flash, routes, self.union_ratio, defer=True)

    def topology(self, inputs, receiver, sender):
        nodes = inputs["atom_embedding"]
        triton = (self.use_triton and nodes.is_cuda and nodes.dtype == torch.float32
                  and not torch.compiler.is_compiling() and triton_kernels_available())
        _, _, restore, graphs = self.topology_request().build(inputs, receiver, sender, triton)
        return graphs, restore

    def forward(self, inputs, ctx):
        topology = inputs.get("_role_topology")
        if topology is not None:
            indices, restore = topology
        elif "atom_banks" in ctx.cache:
            _, _, restore, indices = ctx.cache["atom_banks"]
        else:
            indices, restore = self.topology(inputs, ctx.receiver, ctx.sender)
        graphs = {role: index.with_geometry(ctx) for role, index in indices.items()}
        nodes = inputs["atom_embedding"]
        high = self.high(nodes, graphs["A2H"])
        low = self.low(nodes, graphs["A2L"])
        if not self.flash:
            del graphs["A2L"]
        return BlockState(equi=(high, low), edge=graphs, aux={"restore": restore})


class RoleFeatures(Head):
    """Expose compact spherical states and the ordinary all-atom scalar latent."""

    output_fields = ("atom_feature", "high_atom_feature", "low_atom_feature", "atom_restore_index",
                     "high_sphere_feature", "low_sphere_feature")

    def forward(self, state, ctx, taps, inputs):
        high, low = state.equi
        restore = state.aux["restore"]
        # Only pad the public scalar view. Never expand the persistent low
        # spherical state or evaluate a high-width readout on solvent atoms.
        scalar = torch.cat((high[:, 0], F.pad(low[:, 0], (0, high.size(-1) - low.size(-1)))))
        return dict(atom_feature=scalar.index_select(0, restore), atom_restore_index=restore,
                    high_atom_feature=high[:, 0], low_atom_feature=low[:, 0],
                    high_sphere_feature=high, low_sphere_feature=low)
