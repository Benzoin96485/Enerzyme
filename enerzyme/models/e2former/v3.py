"""E2Former-V3 (Peng et al., arXiv:2611.27111), Eqs. 7–16.

The schedules and attention equations follow the paper. See IQuestLab/UBio-MolFM
(MIT), e2former_mixed_resolution.py, for the corresponding two-bank execution.
"""

from __future__ import annotations

import torch
from torch import nn

from ..mp.block import Block
from ..mp.equivariant import get_normalization_layer
from ..mp.equivariant.sph.linear import SO3Linear
from ..mp.nn.radial_mlp import PairRadialMLP
from ..mp.ops.attention import attention_weights, sparse_head_dot, sparse_weighted_sum
from ..equiformer_v3.interaction import FeedForwardNetwork
from .so3_ops import SO3Linear2Scalar


DEFAULT_BUILD_PARAMS = dict(dim_embedding=256, num_rbf=256, max_Za=118,
                            cutoff_sr=6.0, cutoff_fn="polynomial_p5")
FLASH_BUILD_PARAMS = dict(DEFAULT_BUILD_PARAMS, cutoff_sr=5.0)
DEFAULT_LAYER_PARAMS = [
    {"name": "RangeSeparation"},
    {"name": "GaussianRBF", "params": {"flavor": "SchNet", "apply_cutoff_fn": False}},
    {"name": "RandomAtomEmbedding"},
    {"name": "ChargeSpinEmbedding", "params": {"attribute": "charge"}},
    {"name": "ChargeSpinEmbedding", "params": {"attribute": "spin"}},
    {"name": "GatherAtomEmbedding"},
    {"name": "Core"},
    {"name": "RoleReadout", "params": {"output_fields": ["Ea"]}},
    {"name": "EnergyReduce"},
    {"name": "Force"},
]


class RoleAttention(nn.Module):
    """Zero-order E2Attention between independent query and source banks."""

    def __init__(self, width, heads, head_dim, node_width, num_rbf, hidden, flash):
        super().__init__()
        if heads < 1 or width % heads or head_dim < 1 or heads * head_dim < 2:
            raise ValueError("heads must divide stream width and heads * head_dim must be >= 2")
        self.heads = heads
        self.head_dim = head_dim
        self.flash = flash
        self.scale = head_dim ** -0.5
        size = heads * head_dim
        self.query = SO3Linear2Scalar(width, size, 2, hidden_features=size // 2)
        self.key = SO3Linear2Scalar(width, size, 2, hidden_features=size // 2)
        self.value = SO3Linear(width, width, 2)
        self.out = SO3Linear(width, width, 2, bias=False)
        self.radial = PairRadialMLP(num_rbf, node_width, hidden, (2 if flash else 1) * heads)
        if not flash:
            # D_l W_dot is a single learned linear functional per degree.
            self.dot = SO3Linear(width, 1, 2, bias=False)
            self.direction = nn.Linear(3, heads, bias=False)

    def _weights(self, q, k, target, edge, graph):
        if self.flash:
            gate, eta = edge.chunk(2, dim=-1)
        else:
            dots = self.dot(target).squeeze(-1).index_select(0, graph.i) * graph.sh
            directional = torch.stack([part.sum(-1) for part in dots.split((1, 3, 5), -1)], -1)
            gate = self.direction(directional) * edge

        logits = sparse_head_dot(
            q, k, graph.i, graph.j, self.heads, gate=gate, scale=self.scale,
            table=graph.neighbors, optimize=graph.neighbors is not None,
        )
        if self.flash:
            return attention_weights(logits, graph.i, q.size(0), normalization="softplus",
                                     eta=eta, cutoff=graph.cutoff)
        # A null weight implements the additive 1e-3 *before* max subtraction.
        return attention_weights(logits, graph.i, q.size(0), cutoff=graph.cutoff, null_mass=1e-3)

    def forward(self, target, source, nodes, graph):
        n = target.size(0)
        q = self.query(target)
        k = self.key(source)
        edge = self.radial(graph.rbf, nodes.index_select(0, graph.query_atoms),
                           nodes.index_select(0, graph.source_atoms), graph.i, graph.j)
        alpha = self._weights(q, k, target, edge, graph)
        # One weight per head, shared across all magnetic components.
        result = sparse_weighted_sum(
            alpha, self.value(source), graph.i, graph.j, n,
            table=graph.neighbors, optimize=graph.neighbors is not None,
        )
        return self.out(result)


class RoleBlock(Block):
    """Write only the scheduled rows, keeping both streams alive across blocks."""

    def __init__(self, role, flash, widths, heads, head_dim, node_width, num_rbf, hidden, grid):
        super().__init__()
        self.role = role
        width = widths[1] if role == "A2L" else widths[0]
        if flash:
            other = widths[0] if role == "A2L" else widths[1]
            self.cross = SO3Linear(other, width, 2, bias=False)
        else:
            self.cross = nn.Identity()
        self.norm = get_normalization_layer("rms_norm_sh", lmax=2, num_channels=width)
        self.attention = RoleAttention(width, heads, head_dim, node_width, num_rbf, hidden, flash)
        self.ffn_norm = get_normalization_layer("rms_norm_sh", lmax=2, num_channels=width)
        self.ffn = FeedForwardNetwork(width, width, width, 2, 2, [grid, grid],
                                      activation="sep_s2", use_grid_mlp=True)

    def _banks(self, high, low, graph, target):
        if self.role == "H2A":
            query = self.norm(target)
            return query, query[:high.size(0)]
        if self.role == "A2L":
            query = self.norm(low)
            return query, torch.cat((self.norm(self.cross(high)), query))
        query = self.norm(high)
        same = query
        if graph.high_rows is not None:
            same = query.index_select(0, graph.high_rows)
            low = low.index_select(0, graph.low_rows)
        return query, torch.cat((same, self.norm(self.cross(low))))

    def forward(self, state, ctx):
        high, low = state.equi
        graph = state.edge[self.role]
        if not graph.query_atoms.numel():
            return state
        if self.role == "H2A":
            target = torch.cat((high, low))
        else:
            target = high if self.role == "A2H" else low
        if graph.i.numel():
            q, kv = self._banks(high, low, graph, target)
            target = target + self.attention(q, kv, ctx.inputs["atom_embedding"], graph)
        target = target + self.ffn(self.ffn_norm(target))
        if self.role == "H2A":
            streams = target.split((high.size(0), low.size(0)))
        elif self.role == "A2H":
            streams = target, low
        else:
            streams = high, target
        return state._replace(equi=streams)
