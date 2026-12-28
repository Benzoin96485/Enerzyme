"""Index scatter / segment reductions shared by every Core.

``scatter_sum`` is the single summation primitive. On CPU the native
``index_add_`` and ``torch_scatter.scatter_sum`` accumulate in the same order and
agree bitwise, so the backend is picked per call for speed only: the
``torch_scatter`` kernel is faster for small reductions, ``index_add_`` for large
ones. CUDA uses a strided index view with native ``scatter_add_`` to avoid
materializing expanded indices during force backpropagation.
"""

from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor

from ..nn.guards import has_hooks, statically_known_true

try:
    import torch_scatter as _torch_scatter
except ImportError:  # pragma: no cover - optional dependency
    _torch_scatter = None

TORCH_SCATTER_MAX_NUMEL = 4 * 2**20


def validate_accumulation_precision(precision: str) -> str:
    """Local reduction precision, independent of the model parameter dtype."""
    if precision not in ("native", "float64"):
        raise ValueError("accumulation_precision must be 'native' or 'float64'")
    return precision


def one_hot(indices: Tensor, width: int, dtype: torch.dtype) -> Tensor:
    """Fixed width indicators, including empty inputs, in the requested dtype.

    Keep this operation inside the coordinate VJP. Some one_hot frontends
    read a tensor scalar even with an explicit class count, breaking the
    graph and disconnecting the energy from the transformed positions.
    """
    rows = indices.new_zeros((*indices.shape, width), dtype=dtype)
    return rows.scatter_(-1, indices.unsqueeze(-1), 1)


def batch_size_from_counts(counts) -> Optional[int]:
    """Number of structures described by the batch's per-structure atom counts."""
    if isinstance(counts, (tuple, list)) or getattr(counts, "ndim", 0) > 0:
        return len(counts)
    # A scalar can describe the total atom count across a prebatched input.
    return None


def structure_sum(values: Tensor, segment: Optional[Tensor], size: Optional[int]) -> Tensor:
    """Add atomic terms per structure, preserving empty and unobserved rows.

    A single structure has only one legal destination. A parallel sum
    avoids an atomic chain at that destination. Check the supplied
    partition even when the atom count alone would fit the shortcut.
    """
    if segment is None and size is None:
        size = 1 if len(values) else 0
    if (segment is not None and size is not None and len(values) and not torch.compiler.is_compiling()
            and torch._C._functorch.is_batchedtensor(segment)):
        # vmap cannot batch a device assertion or an in-place write
        # into an unbatched zero tensor. Retain index checking.
        return values.new_zeros((size, *values.shape[1:])).index_add(0, segment.long(), values)
    if (size == 1 and len(values) and values.is_floating_point()
            and (segment is None or (segment.shape == values.shape[:1] and segment.device == values.device
                 and segment.dtype in (torch.long, torch.int32)))):
        if segment is not None:
            torch._assert_async((segment == 0).all(), "A single structure requires batch_seg == 0.")
        return values.sum(0, keepdim=True)
    if segment is None:
        segment = values.new_zeros((len(values),), dtype=torch.long)
    return scatter_sum(values, segment, size)


def _dim_size(index: Tensor, dim_size: Optional[int]) -> int:
    if dim_size is not None:
        return int(dim_size)
    if torch.compiler.is_compiling():
        # AOTAutograd saves the output size itself for the compiled backward.
        if statically_known_true(index.numel() == 0):
            return 0
        if not statically_known_true(index.numel() > 0):
            # A mask can select any number of entries, including none.
            index = index.long()
            index = torch.cat((index.reshape(-1), index.new_full((1,), -1)))
        size = int((index.max().long() + 1).item())
        # A masked index can have a data-dependent size of zero. Tell
        # Dynamo it is a size before allocating the optional spare row.
        torch._check_is_size(size)
        return size
    return int(index.max().item()) + 1 if index.numel() else 0


def _use_torch_scatter(src: Tensor) -> bool:
    if _torch_scatter is None or torch.compiler.is_compiling():
        return False
    return src.numel() <= TORCH_SCATTER_MAX_NUMEL


def affine_scatter_sum(layer, src: Tensor, index: Tensor, dim_size: int) -> Tensor:
    """Sum a biased edge map with exactly one bias contribution per edge.

    CPU Inductor can miscompile the expanded affine followed by index_add_
    during force training. Reduce the inputs and row counts together there.
    The original module call remains observable in eager mode and with hooks.
    """
    if (torch.compiler.is_compiling() and src.device.type == "cpu"
            and src.dtype in (torch.float32, torch.float64) and not torch.is_autocast_enabled("cpu")
            and type(layer) is torch.nn.Linear and layer.bias is not None
            and not has_hooks(layer) and "forward" not in layer.__dict__
            and not statically_known_true(index.numel() == 0)):
        features = torch.cat((src, torch.ones_like(src[:, :1])), dim=-1)
        pooled = scatter_sum(features, index, dim_size)
        weight = torch.cat((layer.weight, layer.bias[:, None]), dim=-1)
        return torch.nn.functional.linear(pooled, weight)
    return scatter_sum(layer(src), index, dim_size)


def _with_axis(shape, dim, size):
    # With dynamic dimensions Dynamo 2.5 can lift dim into a SymInt and
    # cannot assign to shape[dim]. Keep the common leading axis cheap.
    if dim == 0:
        return (size, *shape[1:])
    return tuple(size if axis == dim else length for axis, length in enumerate(shape))


def scatter_sum(src: Tensor, index: Tensor, dim_size: Optional[int] = None, dim: int = 0) -> Tensor:
    """Sum slices of ``src`` along ``dim`` into ``dim_size`` rows given by 1-D ``index``."""
    dim = dim + src.dim() if dim < 0 else dim
    size = _dim_size(index, dim_size)
    if torch.compiler.is_compiling() and statically_known_true(index.numel() == 0):
        # Match eager's independent zero: an unused parameter must keep grad=None.
        return src.new_zeros((*src.shape[:dim], size, *src.shape[dim + 1:]))
    if index.dtype != torch.long:
        index = index.long()
    if src.device.type != "cuda" and _use_torch_scatter(src) and index.numel():
        return _torch_scatter.scatter_sum(src, index, dim=dim, dim_size=size)
    # When the destination axis is a singleton, CPU Inductor can collapse
    # the atomic-add index to a constant, including for vector-valued rows.
    pad = torch.compiler.is_compiling() and src.device.type == "cpu" and (
        src.ndim == 1 or statically_known_true(size == 1)
    )
    if pad and dim_size is not None:
        # A supplied out-of-bounds index must not fall in the spare row.
        index = index + (index == size)
    rows = size + 1 if pad else size
    out = src.new_zeros(_with_axis(src.shape, dim, rows))
    if torch.compiler.is_compiling() or index.numel():
        # CPU Inductor can miscompile index_add_ across a nonleading axis in
        # channel-first messages. The expanded index keeps the destination
        # of each vector lane explicit without allocating a full index tensor.
        compiled_nonleading = dim != 0 and src.device.type == "cpu" and torch.compiler.is_compiling()
        if src.device.type == "cuda" or compiled_nonleading:
            out.scatter_add_(dim, _broadcast_index(index, src, dim), src)
        else:
            out.index_add_(dim, index, src)
    return out.narrow(dim, 0, size).contiguous() if pad else out


def component_sum(message: Tensor, index: Tensor, n: int) -> Tensor:
    """Sum per-row component arrays without losing their original layout."""
    # CPU Inductor can give wrong coordinate VJPs for three-axis index_add_
    # and corrupt the residual when its output also feeds a concatenation.
    # Keep the components of each edge in one row until after the reduction.
    if torch.compiler.is_compiling() and message.device.type == "cpu":
        return scatter_sum(message.flatten(1), index, n).unflatten(1, message.shape[1:])
    return scatter_sum(message, index, n)


def scatter_count(index: Tensor, dim_size: Optional[int] = None, dtype: torch.dtype = torch.float32) -> Tensor:
    size = _dim_size(index, dim_size)
    ones = torch.ones(index.shape[0], dtype=dtype, device=index.device)
    return scatter_sum(ones, index, size)


def scatter_mean(src: Tensor, index: Tensor, dim_size: Optional[int] = None, dim: int = 0) -> Tensor:
    """Mean over each segment; empty segments give zero."""
    dim = dim + src.dim() if dim < 0 else dim
    size = _dim_size(index, dim_size)
    total = scatter_sum(src, index, size, dim)
    count = scatter_count(index, size, src.dtype).clamp_min(1)
    view = _with_axis((1,) * src.ndim, dim, size)
    return total / count.view(view)


def _broadcast_index(index: Tensor, src: Tensor, dim: int) -> Tensor:
    view = _with_axis((1,) * src.ndim, dim, -1)
    return index.long().view(view).expand_as(src)


def scatter_reduce(
    src: Tensor,
    index: Tensor,
    dim_size: Optional[int] = None,
    dim: int = 0,
    reduce: str = "amax",
    fill: Optional[float] = None,
    include_self: bool = False,
) -> Tensor:
    """``amax`` / ``amin`` / ``prod`` / ``mean`` reductions via ``scatter_reduce``.

    Empty segments take ``fill`` (zero by default) when ``include_self`` is false.
    """
    dim = dim + src.dim() if dim < 0 else dim
    size = _dim_size(index, dim_size)
    shape = _with_axis(src.shape, dim, size)
    empty = 0.0 if fill is None else fill
    if not index.numel():
        return src.new_full(shape, empty)
    expanded = _broadcast_index(index, src, dim)
    if not include_self and reduce in ("amax", "amin") and src.requires_grad and torch.is_grad_enabled():
        # pytorch/pytorch#209400 counts an excluded destination in the backward
        # tie divisor. Keep the initial value distinct from every finite winner.
        neutral = -torch.inf if reduce == "amax" else torch.inf
        values = src.new_full(shape, neutral).scatter_reduce(dim, expanded, src, reduce=reduce, include_self=False)
        occupied = index.new_zeros(size, dtype=torch.bool).index_fill_(0, index.long(), True)
        view = _with_axis((1,) * src.ndim, dim, size)
        return torch.where(occupied.view(view), values, empty)
    return src.new_full(shape, empty).scatter_reduce(dim, expanded, src, reduce=reduce, include_self=include_self)


def scatter_max(src: Tensor, index: Tensor, dim_size: Optional[int] = None, dim: int = 0) -> Tensor:
    return scatter_reduce(src, index, dim_size, dim, reduce="amax")


def scatter_min(src: Tensor, index: Tensor, dim_size: Optional[int] = None, dim: int = 0) -> Tensor:
    return scatter_reduce(src, index, dim_size, dim, reduce="amin")


def segment_sum_csr(src: Tensor, ptr: Tensor) -> Tensor:
    """Sum contiguous segments described by ``ptr`` (length ``num_segments + 1``)."""
    lengths = ptr[1:] - ptr[:-1]
    return torch.segment_reduce(src, "sum", lengths=lengths, axis=0, unsafe=True)


def gather(src: Tensor, index: Tensor) -> Tensor:
    """Row gather; ``gather`` beats fancy indexing on accelerators."""
    if src.device.type == "cpu":
        return src[index]
    flat = src.reshape(src.shape[0], -1)
    out = flat.gather(0, index.view(-1, 1).expand(-1, flat.shape[1]))
    return out.view((index.shape[0],) + tuple(src.shape[1:]))


_LEGACY_TRANSPOSE_STORE = torch.__version__ < (2, 6)


def gather_sender(src: Tensor, index: Tensor) -> Tensor:
    """Gather sender features while keeping the two endpoint gradients independent."""
    if torch.compiler.is_compiling() and src.device.type == "cpu":
        # Inductor can fuse a row-wise receiver reduction with the sender
        # reduction, reading its zero buffer before the indexed writes.
        if _LEGACY_TRANSPOSE_STORE and src.ndim > 2:
            # Keep channels contiguous. Older C++ tiled transpose stores
            # cannot emit the atomic additions in index_select's backward.
            return src.transpose(0, 1).contiguous().index_select(1, index).transpose(0, 1)
        columns = src.movedim(0, -1).contiguous()
        return columns.index_select(-1, index).movedim(-1, 0)
    return src.index_select(0, index)
