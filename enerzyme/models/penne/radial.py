"""Windowed sine modes shared by nuclear and virtual-site separations."""

from ..mp.basis.envelope import windowed_sine as fourier
from ..mp.nn.md_kernels import md_edge_limit


__all__ = ["fourier", "tile_size"]


def tile_size(count, chunk_size):
    limit = md_edge_limit(count) or chunk_size
    return min(limit, count) if limit else count
