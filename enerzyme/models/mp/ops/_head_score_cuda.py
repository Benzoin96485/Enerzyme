"""CUDA smooth leaky activation, head contraction and both pullbacks."""

import torch
import triton
import triton.language as tl

from ._smooth_cuda import derivatives, smooth, supported
from .triton_support import LAUNCH_ERRORS, requires_tensor_path, resolve_neg, row_input, toolchain_unavailable


@triton.jit
def _score(
    X, W, G, A, B, Y, DX, DW, N, SX, SH, ALPHA: tl.constexpr, MODE: tl.constexpr,
    H: tl.constexpr, D: tl.constexpr, ROWS: tl.constexpr, COLS: tl.constexpr,
):
    # Process consecutive edges of one head together. In both pullbacks,
    # aggregate the head-weight gradient within the tile before writing it out.
    tile = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1)
    e = tile * ROWS + tl.arange(0, ROWS)
    c = tl.arange(0, COLS)
    mask = (e[:, None] < N) & (c[None, :] < D)
    pos = (e * H + h)[:, None] * D + c[None, :]
    x = tl.load(X + e[:, None] * SX + h * SH + c[None, :], mask, 0.)
    w = tl.load(W + h * D + c, c < D, 0.)[None, :]
    y, first, second = smooth(x, ALPHA)
    if MODE == 0:
        tl.store(Y + e * H + h, tl.sum(y * w, axis=1), e < N)
    else:
        g = tl.load(G + e * H + h, e < N, 0.)[:, None]
        if MODE == 1:
            dx = (g * w) * first
            dw = g * y
        else:
            # Differentiate <A, dX> + <B, dW> with respect to X, W and G.
            a = tl.load(A + pos, mask, 0.)
            if B is not None:
                b = tl.load(B + h * D + c, c < D, 0.)[None, :]
            else:
                b = 0.
            dx = g * (a * w * second + b * first)
            dw = g * a * first
            dg = tl.sum(a * w * first + b * y, axis=1)
            tl.store(Y + e * H + h, dg, e < N)
        tl.store(DX + pos, dx, mask)
        if DW is not None:
            tl.store(DW + (tile * H + h) * D + c, tl.sum(dw, axis=0), c < D)


_failed = set()


def _launch(mode, x, w, slope, g=None, a=None, b=None):
    if requires_tensor_path(x, w, g, a, b):
        return None
    n, heads, dim = x.shape
    key = x.device, x.dtype, heads, dim, slope
    if key in _failed:
        return None
    cols = triton.next_power_of_2(dim)
    rows = min(64, 1024 // cols)
    tiles = triton.cdiv(n, rows)
    y = x.new_empty(n, heads) if mode != 1 else None
    dx = x.new_empty(x.shape) if mode else None
    dw = w.new_empty(tiles, heads, dim) if mode and w.requires_grad else None
    x = row_input(x)
    w, g, a, b = resolve_neg(w, g, a, b, contiguous=True)
    try:
        with torch.cuda.device(x.device):
            _score[(tiles, heads)](
                x, w, g, a, b, y, dx, dw, n, x.stride(0), x.stride(1), slope, mode,
                heads, dim, rows, cols, num_warps=4, enable_fp_fusion=False,
            )
    except LAUNCH_ERRORS as error:
        if not toolchain_unavailable(error):
            raise
        _failed.add(key)
        return None
    return y, dx, None if dw is None else dw.sum(0)


class _Pullback(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, slope, g):
        ctx.save_for_backward(x, w, g)
        ctx.slope = slope
        result = _launch(1, x, w, slope, g)
        if result is not None:
            return result[1:]
        y, first, _ = derivatives(x, slope)
        g = g.unsqueeze(-1)
        return g * w * first, (g * y).sum(0) if w.requires_grad else None

    @staticmethod
    def backward(ctx, a, b):
        x, w, g = ctx.saved_tensors
        if not torch.is_grad_enabled():
            result = _launch(2, x, w, ctx.slope, g, a, b)
            if result is not None:
                dg, dx, dw = result
                return dx, dw, None, dg
        # Keep a differentiable native path when computing higher derivatives.
        y, first, second = derivatives(x, ctx.slope)
        g = g.unsqueeze(-1)
        if b is None:
            b = 0
        dx = g * (a * w * second + b * first)
        dw = (g * a * first).sum(0) if w.requires_grad else None
        dg = (a * w * first + b * y).sum(-1)
        return dx, dw, None, dg


class _HeadScore(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, slope):
        ctx.save_for_backward(x, w)
        ctx.slope = slope
        result = _launch(0, x, w, slope)
        return result[0] if result is not None else None

    @staticmethod
    def backward(ctx, grad):
        return (*_Pullback.apply(*ctx.saved_tensors, ctx.slope, grad), None)


def fused_score(x, w, slope):
    if (x.ndim != 3 or w.shape != x.shape[1:] or not 1 <= x.shape[2] <= 128
            or x.shape[1] > 65535 or not w.is_contiguous() or type(slope) is not float or not supported(x, w)):
        return None
    return _HeadScore.apply(x, w, slope)
