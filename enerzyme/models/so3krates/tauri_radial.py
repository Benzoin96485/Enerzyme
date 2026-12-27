"""Frozen Tauri radial-filter values and coordinate VJP without edge-sized coefficient arrays."""
import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from ..mp.ops.triton_support import resolve_neg


@triton.jit
def _hermite(R, C, OTHER, OUT, N, SPACING: tl.constexpr, K: tl.constexpr, D: tl.constexpr,
             S0: tl.constexpr, S1: tl.constexpr, BACKWARD: tl.constexpr, ROWS: tl.constexpr):
    # Two width-256 filters can span over 2**31 elements. Gradients
    # may have a larger leading stride than the contiguous output.
    rows = (tl.program_id(0) * ROWS + tl.arange(0, ROWS)).to(tl.int64)
    channels = tl.arange(0, D)
    valid = rows < N
    u = tl.load(R + rows, valid, 0.0) / SPACING
    idx = tl.maximum(0, tl.minimum(u.to(tl.int32), K - 1))
    t = (u - idx)[:, None]
    base = C + (idx[:, None] * 4 * D + channels[None, :])
    c1 = tl.load(base + D)
    c2 = tl.load(base + 2 * D)
    c3 = tl.load(base + 3 * D)
    if BACKWARD:
        grad = tl.load(OTHER + rows[:, None] * S0 + channels[None, :].to(tl.int64) * S1, valid[:, None], 0.)
        derivative = (c1 + t * (2 * c2 + t * (3 * c3))) / SPACING
        tl.store(OUT + rows, tl.sum(grad * derivative, axis=1), valid)
    else:
        value = tl.load(base) + t * (c1 + t * (c2 + t * c3))
        tl.store(OUT + rows[:, None] * D + channels[None, :], value, valid[:, None])


class RadialFilters(torch.autograd.Function):
    @staticmethod
    def forward(ctx, radius, table, spacing):
        radius, table = resolve_neg(radius, table, contiguous=True)
        n = radius.numel()
        grid, _, channels = table.shape
        out = radius.new_empty((n, channels))
        if n:
            _hermite[(triton.cdiv(n, 16),)](radius, table, out, out, n, spacing, grid, channels,
                                            0, 0, False, 16)
        ctx.save_for_backward(radius, table)
        ctx.spacing = spacing
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        radius, table = resolve_neg(*ctx.saved_tensors, contiguous=True)
        n = radius.numel()
        out = torch.empty_like(radius)
        grid, _, channels = table.shape
        if n:
            grad = grad.resolve_neg()
            _hermite[(triton.cdiv(n, 16),)](radius, table, grad, out, n, ctx.spacing, grid, channels,
                                            grad.stride(0), grad.stride(1), True, 16)
        return out, None, None
