"""Compatibility imports for shared padded atom–fragment neighborhoods."""

from ..mp.nonlocal_.fragment_neighbors import (
    FragmentNeighbors,
    FragmentTopology,
    _num_clusters_for_graph as _num_clusters_for_graph,
    build_atom_fragment_topk,
    build_kmeans_fragments,
    centers_from_ids,
    flatten_cluster_ids,
    num_clusters_for_graph,
    pool_fragment_irreps,
    resolve_fragments,
    select_fragment_neighbors,
)

__all__ = [
    "FragmentNeighbors",
    "FragmentTopology",
    "build_atom_fragment_topk",
    "build_kmeans_fragments",
    "centers_from_ids",
    "flatten_cluster_ids",
    "num_clusters_for_graph",
    "pool_fragment_irreps",
    "resolve_fragments",
    "select_fragment_neighbors",
]
