"""Directed edge triplets ``(k, j, i)`` for DimeNet message passing."""

from __future__ import annotations

from typing import Tuple

from torch import Tensor

from ..mp.basis.triplet import triplet_angles as triplet_angles
from ..mp.graph import path_pairs


def directed_triplets(
    idx_i: Tensor,
    idx_j: Tensor,
    num_nodes: int,
) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Build ``k → j → i`` triplets on a directed neighbor graph.

    Enerzyme edges use ``idx_i`` = receiver, ``idx_j`` = sender (message ``j→i``).
    For each edge ``j→i``, collect incoming edges ``k→j`` with ``k ≠ i``.

    Returns:
        idx_kj: edge indices of ``k→j``
        idx_ji: edge indices of ``j→i``
        triplet_i, triplet_j, triplet_k: atom indices of each triplet
    """
    pairs = path_pairs(idx_i, idx_j, num_nodes, order="outgoing")
    idx_kj, idx_ji = pairs.first, pairs.second
    triplet_i = idx_i[idx_ji]
    triplet_j = idx_j[idx_ji]
    triplet_k = idx_j[idx_kj]
    mask = triplet_k != triplet_i
    return (
        idx_kj[mask],
        idx_ji[mask],
        triplet_i[mask],
        triplet_j[mask],
        triplet_k[mask],
    )
