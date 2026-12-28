"""Fuse scalar SwiGLU, channel gating and the l=0 residual of a grid product."""

import torch
import triton
import triton.language as tl

from ...ops._smooth_cuda import derivatives, sigmoid, smooth, supported
from ...ops.triton_support import LAUNCH_ERRORS, requires_tensor_path, resolve_neg, row_input, toolchain_unavailable


@triton.jit
def _merge(
    X, S, G, U, V, Y, DX, DS, SX, SK, SS,
    MODE: tl.constexpr, K: tl.constexpr, C: tl.constexpr, D: tl.constexpr, BLOCK: tl.constexpr,
):
    # One tile contains all coefficients of a group of channels. Only the
    # scalar coefficient receives a residual, every coefficient is gated.
    e = tl.program_id(0).to(tl.int64)
    k = tl.arange(0, D)[:, None]
    c = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = (k < K) & (c[None, :] < C)
    pos = (e * K + k) * C + c[None, :]
    off = e * (3 * C) + c
    x = tl.load(X + e * SX + k * SK + c[None, :], mask, 0.)
    a = tl.load(S + e * SS + c, c < C, 0.)
    b = tl.load(S + e * SS + C + c, c < C, 0.)
    s = sigmoid(tl.load(S + e * SS + 2 * C + c, c < C, 0.))
    f, df, ddf = smooth(a, 0.)
    if MODE == 0:
        y = x * s[None, :] + tl.where(k == 0, (f * b)[None, :], 0.)
        tl.store(Y + pos, y, mask)
    else:
        g = tl.load(G + pos, mask, 0.)
        g0 = tl.load(G + e * K * C + c, c < C, 0.)
        ds = s * (1. - s)
        if MODE == 1:
            dx = g * s[None, :]
            da = (g0 * b) * df
            db = g0 * f
            dc = tl.sum(g * x, axis=0) * ds
        else:
            u = tl.load(U + pos, mask, 0.)
            va = tl.load(V + off, c < C, 0.)
            vb = tl.load(V + off + C, c < C, 0.)
            vc = tl.load(V + off + 2 * C, c < C, 0.)
            dx = g * (vc * ds)[None, :]
            da = g0 * (va * b * ddf + vb * df)
            db = g0 * va * df
            dc = (tl.sum(g * u, axis=0) + tl.sum(g * x, axis=0) * vc * (1. - 2. * s)) * ds
            dg = u * s[None, :] + x * (vc * ds)[None, :]
            dg += tl.where(k == 0, (va * b * df + vb * f)[None, :], 0.)
            tl.store(Y + pos, dg, mask)
        tl.store(DX + pos, dx, mask)
        tl.store(DS + off, da, c < C)
        tl.store(DS + off + C, db, c < C)
        tl.store(DS + off + 2 * C, dc, c < C)


_failed = set()


def _launch(mode, x, scalars, g=None, u=None, v=None):
    if requires_tensor_path(x, scalars, g, u, v):
        return None
    n, k, c = x.shape
    key = x.device, x.dtype, k, c
    if key in _failed:
        return None
    y = x.new_empty(x.shape) if mode != 1 else None
    dx = x.new_empty(x.shape) if mode else None
    ds = scalars.new_empty(scalars.shape) if mode else None
    x, scalars = row_input(x), row_input(scalars)
    g, u, v = resolve_neg(g, u, v, contiguous=True)
    block = min(64, triton.next_power_of_2(c))
    try:
        with torch.cuda.device(x.device):
            _merge[(n, triton.cdiv(c, block))](
                x, scalars, g, u, v, y, dx, ds, x.stride(0), x.stride(1), scalars.stride(0),
                mode, k, c, triton.next_power_of_2(k), block, num_warps=2, enable_fp_fusion=False,
            )
    except LAUNCH_ERRORS as error:
        if not toolchain_unavailable(error):
            raise
        _failed.add(key)
        return None
    return y, dx, ds


class _Pullback(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, scalars, g):
        ctx.save_for_backward(x, scalars, g)
        result = _launch(1, x, scalars, g)
        if result is not None:
            return result[1:]
        a, b, c = scalars.chunk(3, dim=-1)
        f, df, _ = derivatives(a)
        s = c.sigmoid()
        g0 = g[:, :1]
        dc = (g * x).sum(1, keepdim=True) * s * (1 - s)
        return g * s, torch.cat((g0 * b * df, g0 * f, dc), dim=-1)

    @staticmethod
    def backward(ctx, u, v):
        x, scalars, g = ctx.saved_tensors
        if not torch.is_grad_enabled():
            result = _launch(2, x, scalars, g, u, v)
            if result is not None:
                dg, dx, ds = result
                return dx, ds, dg
        a, b, c = scalars.chunk(3, dim=-1)
        va, vb, vc = v.chunk(3, dim=-1)
        f, df, ddf = derivatives(a)
        s = c.sigmoid()
        ds = s * (1 - s)
        da = g[:, :1] * (va * b * ddf + vb * df)
        db = g[:, :1] * va * df
        dc = (g * (u + x * vc * (1 - 2 * s))).sum(1, keepdim=True) * ds
        dg = u * s + x * vc * ds
        dg = torch.cat((dg[:, :1] + va * b * df + vb * f, dg[:, 1:]), dim=1)
        return g * vc * ds, torch.cat((da, db, dc), dim=-1), dg


class _GateMerge(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, scalars):
        ctx.save_for_backward(x, scalars)
        result = _launch(0, x, scalars)
        return result[0] if result is not None else None

    @staticmethod
    def backward(ctx, grad):
        return _Pullback.apply(*ctx.saved_tensors, grad)


def fused_merge(x, scalars):
    if (x.ndim != 3 or scalars.shape != (x.shape[0], 1, 3 * x.shape[-1]) or x.shape[1] > 16
            or x.shape[-1] > 1024 or not supported(x, scalars)):
        return None
    return _GateMerge.apply(x, scalars)
