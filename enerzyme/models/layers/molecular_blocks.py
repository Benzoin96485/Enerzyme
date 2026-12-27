"""Workspace limits, isolated pair tiles and periodic image selection."""
import math

import torch
from torch.utils.checkpoint import checkpoint

from ..mp.ops import scatter_sum


def molecular_block_rows(positions: torch.Tensor, *, bytes_per_pair: int = 64) -> int:
    """Choose the number of receiver rows from the cost of one pair's temporaries."""
    atoms = len(positions)
    if atoms == 0:
        return 1
    if positions.is_cuda:
        # Small systems fit in one tile. Avoid a device memory query in this
        # common MD path. Larger tiles use at most an eighth of free memory.
        if atoms * atoms * bytes_per_pair <= (4 << 20):
            return atoms
        free, _ = torch.cuda.mem_get_info(positions.device)
        pairs = min(1 << 22, min(256 << 20, free // 8) // bytes_per_pair)
    else:
        # Keep CPU tiles cache-friendly while bounding memory on shared hosts.
        pairs = min(1 << 18, (16 << 20) // bytes_per_pair)
    return max(1, min(atoms, pairs // atoms))


def sparse_pair_tiles(function, distances, receivers, senders, node_fields, limit):
    """Sum per-atom contributions on the supplied image-qualified sparse edges."""
    output = node_fields[0].new_zeros(len(node_fields[0]))
    for tile in zip(distances.split(limit), receivers.split(limit), senders.split(limit)):
        if torch.is_grad_enabled():
            value = checkpoint(function, *tile, *node_fields, use_reentrant=False, preserve_rng_state=False)
        else:
            value = function(*tile, *node_fields)
        output = output + value
    return output


def intramolecular_pairs(batch_seg: torch.Tensor):
    """List i < j with equal graph labels, lexicographically, using O(N + pairs) space.

    Stable grouping keeps each molecule's atom indices in their original order.
    For each original row i, its valid partners are precisely the suffix after
    its position in that group. Generate only these suffixes, even if atoms
    are interleaved or the labels have gaps.
    """
    labels = batch_seg.contiguous()
    grouped, order = labels.sort(stable=True)
    rank = torch.empty_like(order)
    rank.scatter_(0, order, torch.arange(labels.numel(), device=order.device))
    end = torch.searchsorted(grouped, labels, right=True)
    counts = end - rank - 1
    left = torch.repeat_interleave(counts)
    # The last output index of a row plus this offset equals end[i] - 1.
    offsets = end - counts.cumsum(0)
    right = offsets.index_select(0, left)
    right.add_(torch.arange(left.numel(), device=order.device))
    return left, order.index_select(0, right)


def unique_pair_tiles(n, limit, device):
    """One copy of each unordered pair, keeping index memory bounded."""
    if n * (n - 1) // 2 <= limit:
        yield torch.triu_indices(n, n, 1, device=device)
        return
    block = math.isqrt(limit)
    for start in range(0, n, block):
        for other in range(start, n, block):
            a, b = min(block, n - start), min(block, n - other)
            i, j = torch.triu_indices(a, b, 1 if start == other else -a, device=device)
            yield i + start, j + other


def prepare_molecules(Ra, batch_seg, cell, pbc, N):
    """Freeze only isolated molecule membership, never coordinates or a lattice."""
    if cell is not None or pbc is not None:
        return None
    return tuple(ids for ids, _ in molecular_systems(Ra, batch_seg, cell, pbc, N))


def molecular_systems(Ra, batch_seg, cell, pbc, N, prepared=None):
    """Yield global atom indices and an optional cell for each independent system."""
    if prepared is not None:
        for ids in prepared:
            yield ids, None
        return
    size = len(N) if isinstance(N, (tuple, list)) or getattr(N, "ndim", 0) else None
    if size is None:
        size = int(batch_seg.max()) + 1 if batch_seg is not None and len(Ra) else 1
    if size > 1 and batch_seg is None:
        raise ValueError("Multiple structures require batch_seg")
    cells = None if cell is None else cell.reshape(-1, 3, 3).to(Ra)
    # A functorch-wrapped tensor can lack direct storage for tolist().
    # Transfer the discrete flags together before reading each system.
    flags = None if pbc is None else pbc.reshape(-1, 3).bool().cpu()
    if (cells is not None and len(cells) != size) or (flags is not None and len(flags) != size):
        raise ValueError("Expected one cell and one set of pbc flags per structure")
    for g in range(size):
        periodic = cells is not None if flags is None else bool(flags[g].any())
        if periodic and (cells is None or (flags is not None and not bool(flags[g].all()))):
            raise ValueError("Periodic virtual sites require a cell and full 3D periodicity")
        ids = torch.arange(len(Ra), device=Ra.device) if size == 1 else (batch_seg == g).nonzero().flatten()
        yield ids, cells[g] if periodic else None


def periodic_pairs(ids, n, i, j, vec, cutoff):
    """Select one of each pair of opposite images, including self images.

    Requires a bidirectional list. Use the first nonzero coordinate of the
    displacement to break ties for images of one host.
    """
    local = ids.new_full((n,), -1)
    local[ids] = torch.arange(len(ids), device=ids.device)
    r2 = vec.square().sum(-1)
    x, y, z = vec.unbind(-1)
    positive = (x > 0) | ((x == 0) & ((y > 0) | ((y == 0) & (z > 0))))
    first = (i < j) | ((i == j) & positive)
    mask = first & (local[i] >= 0) & (local[j] >= 0) & (r2 < cutoff**2)
    edges = mask.nonzero().flatten()
    return local[i[edges]], local[j[edges]], -vec.index_select(0, edges)


def split_pair_energy(values, i, j, n):
    return 0.5 * (scatter_sum(values, i, n) + scatter_sum(values, j, n))
