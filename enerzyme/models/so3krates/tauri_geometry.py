"""Expand one short-range geometry per pair into the two directed Tauri messages."""
import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from ..mp.ops.triton_support import resolve_neg


@triton.jit
def _directions(PAIR_R, PAIR_C, PAIR_Y, EDGE_R, EDGE_C, EDGE_Y, EDGES, N,
                COPIES: tl.constexpr, BACKWARD: tl.constexpr, ROWS: tl.constexpr):
    p = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    c = tl.arange(0, 32 * COPIES)
    live = p < N
    mask = live[:, None] & (c[None, :] < 24 * COPIES)
    e = tl.load(EDGES + 2 * p, live, 0)
    rev = tl.load(EDGES + 2 * p + 1, live, 0)
    # Y_lm(-r) = (-1)^l Y_lm(r). Slots span degrees 1 through 4.
    sign = tl.where((c < 3 * COPIES) | ((c >= 8 * COPIES) & (c < 15 * COPIES)), -1., 1.)
    if BACKWARD:
        dr = tl.load(EDGE_R + e, live, 0.) + tl.load(EDGE_R + rev, live, 0.)
        dc = tl.load(EDGE_C + e, live, 0.) + tl.load(EDGE_C + rev, live, 0.)
        dy = tl.load(EDGE_Y + e[:, None] * (24 * COPIES) + c[None, :], mask, 0.)
        dy += sign[None, :] * tl.load(EDGE_Y + rev[:, None] * (24 * COPIES) + c[None, :], mask, 0.)
        tl.store(PAIR_R + p, dr, live)
        tl.store(PAIR_C + p, dc, live)
        tl.store(PAIR_Y + p[:, None] * (24 * COPIES) + c[None, :], dy, mask)
    else:
        r, cutoff = tl.load(PAIR_R + p, live, 0.), tl.load(PAIR_C + p, live, 0.)
        y = tl.load(PAIR_Y + p[:, None] * (24 * COPIES) + c[None, :], mask, 0.)
        tl.store(EDGE_R + e, r, live)
        tl.store(EDGE_R + rev, r, live)
        tl.store(EDGE_C + e, cutoff, live)
        tl.store(EDGE_C + rev, cutoff, live)
        tl.store(EDGE_Y + e[:, None] * (24 * COPIES) + c[None, :], y, mask)
        tl.store(EDGE_Y + rev[:, None] * (24 * COPIES) + c[None, :], y * sign[None, :], mask)


class DirectedGeometry(torch.autograd.Function):
    @staticmethod
    def forward(ctx, radius, cutoff, harmonics, edges):
        n = len(edges)
        width = harmonics.shape[-1]
        if (width not in (24, 48) or harmonics.shape != (n, width) or radius.shape != (n,)
                or cutoff.shape != (n,) or edges.shape != (n, 2) or 2 * n * width > 2**31):
            raise ValueError("Invalid paired geometry or unsupported harmonic layout")
        radius, cutoff, harmonics, edges = resolve_neg(radius, cutoff, harmonics, edges, contiguous=True)
        r, c, y = radius.new_empty(2 * n), cutoff.new_empty(2 * n), harmonics.new_empty((2 * n, width))
        if n:
            _directions[(triton.cdiv(n, 16),)](
                radius, cutoff, harmonics, r, c, y, edges, n, width // 24, False, 16)
        ctx.save_for_backward(edges)
        return r, c, y

    @staticmethod
    @once_differentiable
    def backward(ctx, dr, dc, dy):
        (edges,) = ctx.saved_tensors
        edges = edges.resolve_neg().contiguous()
        n = len(edges)
        r, c, y = dr.new_empty(n), dc.new_empty(n), dy.new_empty((n, dy.size(1)))
        if n:
            dr, dc, dy = resolve_neg(dr, dc, dy, contiguous=True)
            _directions[(triton.cdiv(n, 16),)](r, c, y, dr, dc, dy, edges, n, dy.size(1) // 24, True, 16)
        return r, c, y, None
