"""Compatibility imports for the shared padded neighborhood builder."""

from ..mp.nonlocal_.neighbors import (
    _topk_slots as _topk_slots,
    build_topk_neighborhood,
    center_positions_by_batch,
    convert_neighbor_list,
    map_neighbor_list,
    packed_neighbors,
    pad_neighbor_list,
    select_closest_neighbors,
)

__all__ = [
    "build_topk_neighborhood",
    "center_positions_by_batch",
    "convert_neighbor_list",
    "map_neighbor_list",
    "packed_neighbors",
    "pad_neighbor_list",
    "select_closest_neighbors",
]
