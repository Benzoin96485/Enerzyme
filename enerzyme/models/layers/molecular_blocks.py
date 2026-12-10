"""Workspace limits for row-blocked, nonperiodic molecular pair operators."""
import torch
from torch.utils.checkpoint import checkpoint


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
