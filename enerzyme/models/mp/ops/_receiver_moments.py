"""Optional eager schedule for weighted angular sums over receiver rows."""

import math

import torch

from ..backend_precision import full_precision_matmul
from ..nn.guards import needs_device_check


_BYTES = object()


def _bounded(x, limit):
    lo, hi = torch.aminmax(x.detach())
    return (lo >= -limit) & (hi <= limit)


def _pack(x, n, k, dest):
    return x.new_zeros(n * k, x.size(1)).index_copy_(0, dest, x).view(n, k, -1)


def receiver_moments(basis, weights, receiver, num_nodes, widths, channels, *,
                     individual=True, features=None, budget, cache=None, rule=None):
    """Return flat irrep-major receiver moments, or None to retain the original sum.

    Gates are [edge, channel, irrep] flattened, or shared across irreps.
    A scalar sender feature may multiply each channel before reduction.
    The caller owns the optional cache for exactly one forward.
    """
    if (torch.compiler.is_compiling() or torch.jit.is_tracing() or torch._C._are_functorch_transforms_active()
            or torch.are_deterministic_algorithms_enabled()):
        return
    n = num_nodes
    tensors = (basis, weights) if features is None else (basis, weights, features)
    if (any(type(t) not in (torch.Tensor, torch.nn.Parameter) or t.layout != torch.strided or t.is_nested
            for t in (*tensors, receiver))
            or basis.device.type not in ("cpu", "cuda")
            or (basis.is_cuda and torch.cuda.current_device() != basis.device.index)
            or needs_device_check(basis)
            or torch.is_autocast_enabled(basis.device.type)
            or basis.dtype not in (torch.float32, torch.float64)
            or (basis.dtype == torch.float32 and not full_precision_matmul())
            or any(t.device != basis.device or t.dtype != basis.dtype for t in tensors)
            or receiver.device != basis.device or receiver.ndim != 1 or receiver.dtype != torch.long
            or type(n) is not int or not 0 < n <= 3 * len(receiver)
            or type(channels) is not int or channels <= 0 or type(individual) is not bool
            or type(widths) not in (tuple, list) or not widths
            or any(type(w) is not int or w <= 0 for w in widths)):
        return
    e, m, bands = len(receiver), sum(widths), len(widths) if individual else 1
    columns = channels * bands
    if (basis.shape != (e, m) or weights.shape != (e, columns)
            or (features is not None and (not individual or features.shape != (e, channels)))):
        return

    tracked = torch.is_grad_enabled() and any(t.requires_grad for t in tensors)
    if tracked and any(t.is_inference() for t in (*tensors, receiver)):
        return  # Do not make an inference tensor silently usable by autograd.
    # Share only the receiver slots and the basis, never the dynamic gates.
    # An inference tensor has no version counter to validate the entry.
    key = entry = None
    used = 0
    if cache is not None:
        used = cache.get(_BYTES, 0)
        if not (basis.is_inference() or receiver.is_inference() or torch.is_inference_mode_enabled()):
            key = (_BYTES, receiver, receiver._version, n, basis, basis._version, basis.requires_grad,
                   torch.is_grad_enabled())
            entry = cache.get(key)

    from ..fusion_cost import backend_workspace

    # Check the planning buffers before allocating even the receiver counts.
    size = used + (8 * (10 * e + 5 * n) if entry is None else 0)
    if budget is not None and size > budget:
        if rule:
            backend_workspace(rule, size)
        return
    # The unused off-diagonal blocks have zero cotangents. Avoid 0 * Inf
    # leaking into unrelated pullbacks, and bound reordered partial sums.
    limit = math.sqrt(torch.finfo(basis.dtype).max / (2 * e))
    valid = _bounded(weights, limit if features is None else math.sqrt(limit))
    if features is not None:
        valid = valid & _bounded(features, math.sqrt(limit))
    if entry is None:
        bounded = receiver.clamp(0, n - 1)
        counts = receiver.new_zeros(n).scatter_add_(0, bounded, torch.ones_like(receiver))
        valid = valid & _bounded(basis, limit) & (bounded == receiver).all()
        # One host read for the bounds, longest receiver row and ordering.
        k, unsorted, ok = torch.stack((counts.max(), (receiver[1:] < receiver[:-1]).any(), valid)).tolist()
        if not ok or n * k > 3 * e:
            return
    else:
        if not valid:
            return
        k, dest, y = entry

    # Padded banks, optional gate product, full BMM including cross terms,
    # flattened slices and concatenation. Reserve space for two adjoints.
    elements = n * k * (columns + (m if entry is None else 0)) + n * m * (columns + 2 * channels)
    if features is not None:
        elements += e * columns
    size += elements * basis.element_size() * (3 if tracked else 1)
    if rule:
        backend_workspace(rule, size)
    if budget is not None and size > budget:
        return

    if entry is None:
        ranks = torch.arange(e, device=receiver.device)
        if unsorted:
            ranks = torch.empty_like(ranks).scatter_(0, receiver.argsort(stable=True), ranks)
        padding = k - counts
        dest = ranks + (padding.cumsum(0) - padding).index_select(0, receiver)
        y = _pack(basis, n, k, dest)
        if key is not None:
            cache[key] = k, dest, y
    if cache is not None:
        cache[_BYTES] = size
    if features is not None:
        weights = (weights.unflatten(1, (channels, bands)) * features.unsqueeze(-1)).flatten(1)
    gates = _pack(weights, n, k, dest)
    # Compute all gate × basis blocks together. Keep only matching blocks
    # for individual weights, or all components of the single shared gate.
    z = torch.bmm(gates.transpose(1, 2), y).unflatten(1, (channels, bands))
    parts = z.unbind(2)
    result = []
    start = 0
    for j, width in enumerate(widths):
        result.append(parts[j if individual else 0][:, :, start:start + width].flatten(1))
        start += width
    return torch.cat(result, 1)
