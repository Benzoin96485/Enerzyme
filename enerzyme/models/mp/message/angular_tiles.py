"""Bound angular edge workspaces when a whole receiver cannot be processed locally."""

import torch

from ..backend_precision import full_precision_matmul
from ..nn.md_kernels import md_cuda_enabled, md_edge_limit, md_inference_kernels, plain_md_tree


_WORKSPACE_BYTES = 128 << 20
_MIN_MESSAGE_BYTES = 512 << 20


def angular_tile_size(layer, vector, receiver, classes, projected_width=0):
    """Choose a bound for one [edges, components, width] intermediate in frozen MD."""
    if (torch.compiler.is_compiling() or not md_cuda_enabled(vector)
            or (vector.dtype == torch.float32 and not full_precision_matmul())):
        return 0
    width = max(projected_width, vector.shape[-1])
    row_bytes = vector.shape[1] * width * vector.element_size()
    limit = md_edge_limit(receiver.numel())
    capacity = torch.cuda.get_device_properties(vector.device).total_memory
    if not limit and row_bytes * receiver.numel() < min(_MIN_MESSAGE_BYTES, capacity // 64):
        return 0
    if not plain_md_tree(layer, vector, classes) or any(p.requires_grad for p in layer.parameters()):
        return 0
    size = max(1, _WORKSPACE_BYTES // row_bytes)
    return min(size, limit) if limit else size


def _native_tile(function, *args):
    # Backward may run outside the calculator context, or on another thread.
    # Use identical operators for checkpoint forward and recomputation.
    with md_inference_kernels(False):
        return function(*args)


def angular_tiles(function, size, nodes, edges):
    """Accumulate partial node sums and concatenate optional ordered edge outputs.

    Each call sees all node features and a contiguous slice of each edge field.
    It may reduce onto either endpoint. Nonlinear operations on completed sums
    (normalization, residuals and updates reading both new endpoints) belong
    outside this loop. Split each input once to avoid full edge-sized gradients
    from separately slicing the input for each checkpoint.
    """
    from torch.utils.checkpoint import checkpoint

    totals = None
    outputs = []
    for fields in zip(*(x.split(size) for x in edges), strict=True):
        sums, output = checkpoint(_native_tile, function, *nodes, *fields,
                                  use_reentrant=False, preserve_rng_state=False)
        totals = sums if totals is None else tuple(a + b for a, b in zip(totals, sums, strict=True))
        if output is not None:
            outputs.append(output)
    return totals, torch.cat(outputs) if outputs else None
