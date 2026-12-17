"""Three-body index for M3GNet.

Enerzyme stores ``idx_i`` as the receiver and ``idx_j`` as the sender, with
``vij = R[sender] - R[receiver]``. A triplet is two such edges that share the
receiver. The angle is at that atom. Distinct periodic images of one neighbor
stay in the triplet list: they are different bonds even when ``idx_j`` matches.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch import Tensor

from ..mp.basis.triplet import bond_angle as bond_angle
from ..mp.graph import receiver_pairs


class ThreeBodyPairs(NamedTuple):
    """``idx_ij`` receives the update. ``idx_ik`` supplies neighbor ``k``."""

    idx_ij: Tensor
    idx_ik: Tensor


def receiver_triplets(
    idx_i: Tensor,
    dist: Tensor,
    num_nodes: int,
    threebody_cutoff: float,
) -> ThreeBodyPairs:
    """Ordered pairs of edges inside ``threebody_cutoff`` that share a receiver.

    Bonds with ``dist > threebody_cutoff`` are left out, matching matgl's
    line-graph prune. The returned indices address the original edge list.
    """
    if idx_i.numel() and dist.shape[0] != idx_i.shape[0]:
        raise ValueError(
            f"dist rows {dist.shape[0]} != edge rows {idx_i.shape[0]}"
        )
    kept = torch.where(dist <= float(threebody_cutoff))[0]
    pairs = receiver_pairs(idx_i, num_nodes, kept)
    return ThreeBodyPairs(pairs.first, pairs.second)
