"""Atomic moments, hyper moments, and one CAMP message-passing layer.

Tensors are stored as ``(channels, atoms or edges, 3, ..., 3)``. A channel mix
is a matrix on the leading axis. A path mix is a per-channel weighted sum of
that leading path axis. Neighbor sums divide by ``sqrt(avg_num_neighbors)``.
"""

from __future__ import annotations

import math
from typing import Dict

import torch
from torch import Tensor, nn

from .rules import atomic_paths, hyper_moment_rules
from ..mp.ops import scatter_sum
from ..mp.basis.cartesian import cartesian_dyads
from ..mp.equivariant.body_order import PathMix, contract_feature_dyad, contract_moments
from ..mp.core import Embed
from ..mp.graph import GraphContext
from ..mp.block import Block, BlockState


class ChannelMix(nn.Module):
    """Linear map on the channel axis of ``(C, ...)``."""

    def __init__(self, n_channels: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(n_channels, n_channels))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def forward(self, features: Tensor) -> Tensor:
        return torch.tensordot(self.weight, features, dims=1)


def channel_mixes(width: int, max_rank: int) -> nn.ModuleDict:
    return nn.ModuleDict({str(rank): ChannelMix(width) for rank in range(max_rank + 1)})


class AtomicMoment(nn.Module):
    """Eqs. (5) and (6): neighbor sum of ``R(r) h_j ⊙ D(r_hat)``, then path mix."""

    def __init__(
        self,
        n_channels: int,
        max_v: int,
        max_feature_rank: int,
        avg_num_neighbors: float,
    ) -> None:
        super().__init__()
        self.n_channels = int(n_channels)
        self.max_v = int(max_v)
        self.max_feature_rank = int(max_feature_rank)
        self.norm = float(avg_num_neighbors) ** 0.5
        self.paths = {
            rank: atomic_paths(self.max_v, self.max_feature_rank, rank)
            for rank in range(self.max_v + 1)
        }
        self.path_mix = nn.ModuleDict(
            {
                str(rank): PathMix(len(paths), self.n_channels)
                for rank, paths in self.paths.items()
                if len(paths) > 1
            }
        )
        self.channel_mix = channel_mixes(self.n_channels, self.max_v)

    def forward(
        self,
        gates: Tensor,
        dyads: Dict[int, Tensor],
        receivers: Tensor,
        senders: Tensor,
        features: Dict[int, Tensor],
        n_atoms: int,
    ) -> Dict[int, Tensor]:
        weights = gates.split(self.n_channels, dim=-1)
        path = 0
        # All output ranks read the same sender features for an input rank.
        edge_features = {
            rank: features[rank].index_select(1, senders)
            for rank in range(min(self.max_feature_rank, self.max_v) + 1)
        }
        moments: Dict[int, Tensor] = {}
        for rank, paths in self.paths.items():
            pieces = []
            for feature_rank, dyad_rank in paths:
                weight = weights[path].transpose(0, 1)
                path += 1
                contracted = contract_feature_dyad(
                    edge_features[feature_rank], dyads[dyad_rank], feature_rank, dyad_rank
                )
                view = weight.reshape(weight.shape + (1,) * rank)
                pieces.append(scatter_sum(view * contracted, receivers, n_atoms, dim=1))
            combined = pieces[0] if len(pieces) == 1 else self.path_mix[str(rank)](torch.stack(pieces))
            if self.norm != 1.0:
                combined = combined / self.norm
            moments[rank] = self.channel_mix[str(rank)](combined)
        return moments


class HyperMoment(nn.Module):
    """Eqs. (7) and (8): self-contraction of atomic moments, then a path mix."""

    def __init__(self, n_channels: int, max_v: int, max_out_rank: int) -> None:
        super().__init__()
        if max_out_rank > max_v:
            raise ValueError(f"max_out_rank {max_out_rank} exceeds max_v {max_v}")
        self.max_v = int(max_v)
        self.max_out_rank = int(max_out_rank)
        self.rules = {
            rank: hyper_moment_rules(self.max_v, rank)
            for rank in range(self.max_out_rank + 1)
        }
        self.path_mix = nn.ModuleDict(
            {
                str(rank): PathMix(len(rules), n_channels)
                for rank, rules in self.rules.items()
                if len(rules) > 1
            }
        )

    def forward(self, moments: Dict[int, Tensor]) -> Dict[int, Tensor]:
        output: Dict[int, Tensor] = {}
        for rank, rules in self.rules.items():
            pieces = [contract_moments(moments, rule) for rule in rules]
            output[rank] = (
                pieces[0] if len(pieces) == 1 else self.path_mix[str(rank)](torch.stack(pieces))
            )
        return output


class CAMPEmbed(Embed):
    """Share ordered tensor powers of the unit displacement across all steps."""

    input_fields = ("atom_embedding",)

    def __init__(self, width: int, max_rank: int, num_rbf: int) -> None:
        super().__init__()
        self.dim_embedding = width
        self.max_rank = max_rank
        self.num_rbf = num_rbf

    def forward(self, inputs, ctx: GraphContext) -> BlockState:
        atom_embedding = inputs["atom_embedding"]
        if atom_embedding.ndim != 2 or atom_embedding.shape[-1] != self.dim_embedding:
            raise ValueError(
                f"atom_embedding must be [N, {self.dim_embedding}], got {tuple(atom_embedding.shape)}"
            )
        n_atoms = atom_embedding.shape[0]
        if inputs.get("Za") is not None and inputs["Za"].shape[0] != n_atoms:
            raise ValueError("Za and atom_embedding must share the atom count")
        receivers, senders = ctx.receiver, ctx.sender
        n_edges = receivers.shape[0]
        if ctx.rbf.shape != (n_edges, self.num_rbf):
            raise ValueError(f"CAMP needs rbf [E, {self.num_rbf}], got {tuple(ctx.rbf.shape)}")
        if senders.shape != receivers.shape or ctx.vec.shape != (n_edges, 3):
            raise ValueError("CAMP needs a vector, sender and receiver for each edge")
        valid = (receivers >= 0) & (receivers < n_atoms) & (senders >= 0) & (senders < n_atoms)
        if torch.compiler.is_compiling() or receivers.is_cuda:
            torch._assert_async(valid.all(), "neighbor indices exceed the atom count")
        elif not valid.all():
            raise ValueError("neighbor indices exceed the atom count")
        dyads = cartesian_dyads(ctx.vec, self.max_rank)
        features = {0: atom_embedding.transpose(0, 1).contiguous()}
        return BlockState(scalar=atom_embedding, equi=features, edge=dyads)


class CAMPLayer(Block):
    """One message-passing step: channel mix, atomic moment, hyper moment, residual.

    The first layer receives scalars only and has no residual. The last layer
    emits scalars only. Intermediate layers keep ranks ``0 .. max_v``.
    """

    def __init__(
        self,
        n_channels: int,
        max_v: int,
        pre_mix: nn.ModuleDict,
        radial_offset: int,
        radial_width: int,
        max_out_rank: int,
        residual: bool,
        avg_num_neighbors: float,
    ) -> None:
        super().__init__()
        self.pre_mix = pre_mix
        self.max_in_rank = len(pre_mix) - 1
        self.max_out_rank = int(max_out_rank)
        self.radial_offset = radial_offset
        self.radial_width = radial_width
        self.residual = bool(residual)
        self.atomic = AtomicMoment(n_channels, max_v, self.max_in_rank, avg_num_neighbors)
        self.hyper = HyperMoment(n_channels, max_v, self.max_out_rank)
        self.post_mix = channel_mixes(n_channels, self.max_out_rank)
        self.residual_mix = channel_mixes(n_channels, min(self.max_in_rank, self.max_out_rank)) if residual else None

    def forward(self, state: BlockState, ctx: GraphContext) -> BlockState:
        if hasattr(self, "fn"):
            from ..mp.recipe.bind_camp import execute

            result = execute(self, state, ctx)
            if result is not None:
                return result
        mixed = {rank: self.pre_mix[str(rank)](value) for rank, value in state.equi.items()}
        gates = ctx.rbf.narrow(1, self.radial_offset, self.radial_width)
        moments = self.atomic(gates, state.edge, ctx.receiver, ctx.sender, mixed, ctx.num_nodes)
        updated = {
            rank: self.post_mix[str(rank)](value)
            for rank, value in self.hyper(moments).items()
        }
        if self.residual:
            limit = min(self.max_in_rank, self.max_out_rank)
            for rank in range(limit + 1):
                updated[rank] = updated[rank] + self.residual_mix[str(rank)](mixed[rank])
        return BlockState(scalar=updated[0].transpose(0, 1), equi=updated, edge=state.edge)
