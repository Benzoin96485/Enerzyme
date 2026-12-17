"""ViSNet-LSRM compatibility imports for the shared atom–fragment graph."""

from ..mp.nonlocal_ import FragmentLR as FragmentBipartiteBlock
from ..mp.nonlocal_.fragment_graph import (
    FragmentTopology,
    batch_index,
    bipartite_radius_edges,
    fragment_geometry,
    normalize_center,
    normalize_fragment_mode,
    resolve_long_range_fragments,
    select_fragment_topology,
)

__all__ = [
    "FragmentBipartiteBlock",
    "FragmentTopology",
    "batch_index",
    "bipartite_radius_edges",
    "fragment_geometry",
    "normalize_center",
    "normalize_fragment_mode",
    "resolve_long_range_fragments",
    "select_fragment_topology",
]
