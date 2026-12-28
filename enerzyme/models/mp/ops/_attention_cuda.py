"""CUDA contractions for multi-head attention on unpadded COO edge lists."""

import torch
import triton
import triton.language as tl

from .attention import _coo
from .triton_support import LAUNCH_ERRORS, requires_tensor_path, resolve_neg, toolchain_unavailable


@triton.jit
def _rows(index, edges, valid, count):
    if index is None:
        return edges, valid
    else:
        rows = tl.load(index + edges, valid, 0)
        ok = (rows >= 0) & (rows < count)
        return rows, valid & ok


@triton.jit(debug=True)
def _weighted(weights, values, receiver, sender, out, n_edges, n_sources, n_targets,
              weight_stride, value_stride, C: tl.constexpr, D: tl.constexpr, ROW: tl.constexpr,
              BLOCK_E: tl.constexpr, BLOCK_X: tl.constexpr):
    edges = tl.program_id(0).to(tl.int64) * BLOCK_E + tl.arange(0, BLOCK_E)
    cols = tl.program_id(1) * BLOCK_X + tl.arange(0, BLOCK_X)
    src, src_ok = _rows(sender, edges, edges < n_edges, n_sources)
    dst, dst_ok = _rows(receiver, edges, edges < n_edges, n_targets)
    tl.device_assert((edges >= n_edges) | (src_ok & dst_ok), "Attention edge endpoint outside its node bank")
    mask = (src_ok & dst_ok)[:, None] & (cols[None, :] < ROW)
    head = cols % C // D
    w = tl.load(weights + edges[:, None] * weight_stride + head[None, :], mask, 0)
    v = tl.load(values + src[:, None] * value_stride + cols[None, :], mask, 0)
    ptr = out + dst[:, None] * ROW + cols[None, :]
    if receiver is None:
        tl.store(ptr, w * v, mask)
    else:
        tl.atomic_add(ptr, w * v, mask, sem="relaxed")


@triton.jit(debug=True)
def _dot(left, right, receiver, sender, out, n_edges, n_left, n_right,
         left_stride, right_stride, H: tl.constexpr, C: tl.constexpr,
         D: tl.constexpr, WIDTH: tl.constexpr, BLOCK_ROWS: tl.constexpr, BLOCK_X: tl.constexpr):
    pairs = tl.program_id(0).to(tl.int64) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    # A complete group shares both endpoints across heads. Keep the original
    # reduction lanes, including tiles that straddle an edge.
    if BLOCK_ROWS % H == 0:
        edges = tl.program_id(0).to(tl.int64) * (BLOCK_ROWS // H) + tl.arange(0, BLOCK_ROWS // H)
    else:
        edges = pairs // H
    cols = tl.arange(0, BLOCK_X)
    i, i_ok = _rows(receiver, edges, edges < n_edges, n_left)
    j, j_ok = _rows(sender, edges, edges < n_edges, n_right)
    valid = i_ok & j_ok
    tl.device_assert((edges >= n_edges) | valid, "Attention edge endpoint outside its node bank")
    if BLOCK_ROWS % H == 0:
        i = tl.reshape(tl.broadcast_to(i[:, None], (BLOCK_ROWS // H, H)), (BLOCK_ROWS,))
        j = tl.reshape(tl.broadcast_to(j[:, None], (BLOCK_ROWS // H, H)), (BLOCK_ROWS,))
        valid = tl.reshape(tl.broadcast_to(valid[:, None], (BLOCK_ROWS // H, H)), (BLOCK_ROWS,))
    # The pullback with respect to weights sums over channels and components.
    offsets = (pairs % H)[:, None] * D + (cols // D * C + cols % D)[None, :]
    mask = valid[:, None] & (cols[None, :] < WIDTH)
    x = tl.load(left + i[:, None] * left_stride + offsets, mask, 0)
    y = tl.load(right + j[:, None] * right_stride + offsets, mask, 0)
    tl.store(out + pairs, tl.sum(x * y, axis=1), pairs // H < n_edges)


def _batched_coo(first, second, receiver, sender, size, *, dot):
    # Implicit zeros and batched VJPs lack raw storage. Avoid flatten under vmap.
    # The fused forward already checked for nonempty feature rows.
    right = second if sender is None else second.index_select(0, sender)
    heads = size if dot else first.shape[1]
    shape = (right.shape[0], -1, heads, right.shape[-1] // heads)
    if dot:
        left = first if receiver is None else first.index_select(0, receiver)
        return (left * right).reshape(shape).sum((1, -1))
    messages = (right.reshape(shape) * first.reshape(len(first), 1, heads, 1)).reshape_as(right)
    if receiver is None:
        return messages
    return messages.new_zeros((size, *messages.shape[1:])).index_add(0, receiver, messages)


class _SparseContraction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, first, second, receiver, sender, size, dot):
        ctx.save_for_backward(first, second, receiver, sender)
        first, second, receiver, sender = resolve_neg(first, second, receiver, sender)
        ctx.dot = dot
        edges = receiver.numel() if receiver is not None else sender.numel()
        channels = second.shape[-1]
        row = second.numel() // second.shape[0]
        with torch.cuda.device(first.device):
            if dot:
                heads = size
                out = first.new_empty((edges, heads))
                tile = triton.next_power_of_2(row // heads)
                rows = max(1, min(32, 1024 // tile))
                _dot[(triton.cdiv(edges * heads, rows),)](
                    first, second, receiver, sender, out, edges, first.shape[0], second.shape[0],
                    first.stride(0), second.stride(0), heads, channels, channels // heads,
                    row // heads, rows, tile, enable_fp_fusion=False,
                )
            else:
                heads = first.shape[1]
                shape = (size, *second.shape[1:])
                out = second.new_empty(shape) if receiver is None else second.new_zeros(shape)
                cols = min(128, triton.next_power_of_2(row))
                grid = (triton.cdiv(edges, 8), triton.cdiv(row, cols))
                _weighted[grid](
                    first, second, receiver, sender, out, edges, second.shape[0], size,
                    first.stride(0), second.stride(0), channels, channels // heads, row, 8, cols,
                    enable_fp_fusion=False,
                )
        return out

    @staticmethod
    def backward(ctx, grad):
        first, second, receiver, sender = ctx.saved_tensors
        coo = _batched_coo if requires_tensor_path(grad, first, second, receiver, sender) else _coo
        grad = grad.contiguous()
        dx = dy = None
        # dQ and dK are weighted sums on opposite graphs. The derivative with
        # respect to weights is the same head dot used in the scoring step.
        # Calling the differentiable operations also records mixed derivatives.
        if ctx.needs_input_grad[0]:
            size = first.shape[0] if ctx.dot else first.shape[1]
            dx = coo(grad, second, receiver, sender, size, dot=not ctx.dot)
        if ctx.needs_input_grad[1]:
            weights, values = (grad, first) if ctx.dot else (first, grad)
            dy = coo(weights, values, sender, receiver, second.shape[0], dot=False)
        return dx, dy, None, None, None, None


_failed = set()


def _packed(x):
    return x.is_contiguous() or (x.stride(-1) == 1 and (
        x.ndim == 2 or (x.ndim == 3 and x.stride(1) == x.shape[2])
    ))


def fused(first, second, receiver, sender, size, dot):
    if (first.dtype not in (torch.float32, torch.float64) or first.dtype != second.dtype
            or first.device != second.device or torch.version.cuda is None or torch.is_autocast_enabled()
            or torch.are_deterministic_algorithms_enabled() or requires_tensor_path(first, second, receiver, sender)
            or getattr(torch.autograd.forward_ad, "_current_level", 0) >= 0):
        return None
    if first.ndim < 2 or second.ndim < 2 or not first.numel() or not second.numel() or size <= 0:
        return None
    index = receiver if receiver is not None else sender
    if index is None or not _packed(first) or not _packed(second):
        return None
    edges = index.numel()
    if any(idx is not None and (idx.shape != (edges,) or idx.dtype != torch.long
                                or idx.device != first.device or not idx.is_contiguous())
           for idx in (receiver, sender)):
        return None
    if sender is None and second.shape[0] != edges:
        return None
    if dot:
        if first.shape[1:] != second.shape[1:] or (receiver is None and first.shape[0] != edges):
            return None
    elif first.ndim != 2 or first.shape[0] != edges or (receiver is None and size != edges):
        return None
    heads = size if dot else first.shape[1]
    row = second.numel() // second.shape[0]
    if (not heads or second.shape[-1] % heads or edges * row < 65536 or row // heads > 2048
            or row > 128 * 65535):
        return None
    key = (first.device, first.dtype, dot, row, heads, second.shape[-1])
    if key in _failed:
        return None
    try:
        return _SparseContraction.apply(first, second, receiver, sender, size, dot)
    except LAUNCH_ERRORS as error:
        if not toolchain_unavailable(error):
            raise
        _failed.add(key)
        return None
