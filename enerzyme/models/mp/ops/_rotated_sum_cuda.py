"""One CTA per edge for dense inverse rotation and weighted scatter."""

import torch
import triton
import triton.language as tl

from .rotated_sum import _gated_rotation_vjp
from ..backend_precision import full_precision_matmul
from .triton_support import LAUNCH_ERRORS, requires_tensor_path, resolve_neg, row_input, toolchain_unavailable


@triton.jit(debug=True)
def _rotate(W, X, A, Receiver, Y, n, sw, sx, sk, sa, sr, st,
            R: tl.constexpr, K: tl.constexpr, C: tl.constexpr, D: tl.constexpr):
    # Padded lanes compute stride products before the masked loads.
    e = tl.program_id(0).to(tl.int64)
    sk, sr, st = tl.cast(sk, tl.int64), tl.cast(sr, tl.int64), tl.cast(st, tl.int64)
    i = tl.load(Receiver + e).to(tl.int64)
    ok = (i >= 0) & (i < n)
    tl.device_assert(ok, "Receiver outside node bank")
    r = tl.arange(0, 16)
    c = tl.arange(0, C)
    w = tl.load(W + e * sw + c // D)
    result = tl.zeros((16, C), tl.float32)
    for j in tl.static_range(K):
        a = tl.load(A + e * sa + r * sr + j * st, r < R, 0.)
        x = tl.load(X + e * sx + j * sk + c)
        result += a[:, None] * (x * w)[None, :]
    tl.atomic_add(Y + i * R * C + r[:, None] * C + c[None, :], result,
                  ok & (r[:, None] < R), sem="relaxed")


@triton.jit(debug=True)
def _pullback(W, X, A, Receiver, G, PW, PX, PA, DW, DX, DA, DG, n, sw, sx, sk, sa, sr, st,
              R: tl.constexpr, K: tl.constexpr, C: tl.constexpr, D: tl.constexpr,
              TK: tl.constexpr, SECOND: tl.constexpr):
    e = tl.program_id(0).to(tl.int64)
    sk, sr, st = tl.cast(sk, tl.int64), tl.cast(sr, tl.int64), tl.cast(st, tl.int64)
    i = tl.load(Receiver + e).to(tl.int64)
    ok = (i >= 0) & (i < n)
    tl.device_assert(ok, "Receiver outside node bank")
    k = tl.arange(0, TK)
    c = tl.arange(0, C)
    w = tl.load(W + e * sw + c // D)
    x = tl.load(X + e * sx + k[:, None] * sk + c[None, :], k[:, None] < K, 0.)
    # Mask the products themselves. A padded zero times Inf is NaN.
    u = tl.where(k[:, None] < K, x * w[None, :], 0.)
    t = tl.zeros((TK, C), tl.float32)
    xoff = (e * K + k[:, None]) * C + c[None, :]
    if SECOND:
        pw = tl.load(PW + e * (C // D) + c // D)
        px = tl.load(PX + xoff, k[:, None] < K, 0.)
        du = tl.where(k[:, None] < K, px * w[None, :] + x * pw[None, :], 0.)
        dt = tl.zeros((TK, C), tl.float32)
    # U=X*w and T=A^T G. A simultaneous perturbation of (w,X,A) gives
    # dU, dT and dY, including the derivative w.r.t. the upstream gradient.
    for r in tl.static_range(R):
        goff = (i * R + r) * C + c
        aoff = (e * R + r) * K + k
        g = tl.load(G + goff, ok, 0.)
        a = tl.load(A + e * sa + r * sr + k * st, k < K, 0.)
        t += a[:, None] * g[None, :]
        if SECOND:
            pa = tl.load(PA + aoff, k < K, 0.)
            dt += pa[:, None] * g[None, :]
            dg = tl.sum(pa[:, None] * u + a[:, None] * du, axis=0)
            tl.atomic_add(DG + goff, dg, ok, sem="relaxed")
            da = tl.sum(du * g[None, :], axis=1)
        else:
            da = tl.sum(u * g[None, :], axis=1)
        tl.store(DA + aoff, da, k < K)
    if SECOND:
        dx = t * pw[None, :] + dt * w[None, :]
        products = t * px + dt * x
    else:
        dx = t * w[None, :]
        products = t * x
    channels = tl.sum(tl.where(k[:, None] < K, products, 0.), axis=0)
    tl.store(DX + xoff, dx, k[:, None] < K)
    dw = tl.sum(tl.reshape(channels, (C // D, D)), axis=1)
    tl.store(DW + e * (C // D) + tl.arange(0, C // D), dw)


def _sizes(w, x, a):
    return (w.stride(0), x.stride(0), x.stride(1), *a.stride(),
            a.shape[1], x.shape[1], x.shape[2], x.shape[2] // w.shape[1])


def _vjp(w, x, a, i, g, probes=None):
    w, x, a = row_input(w), row_input(x), a.resolve_neg()
    i, g = resolve_neg(i, g, contiguous=True)
    outputs = [v.new_empty(v.shape) for v in (w, x, a)]
    dg = None
    if probes is None:
        inputs = (None, None, None)
    else:
        inputs = resolve_neg(*probes, contiguous=True)
        dg = torch.zeros_like(g)
    with torch.cuda.device(x.device):
        # A single warp keeps the reductions across components and channels local.
        _pullback[(x.shape[0],)](
            w, x, a, i, g, *inputs, *outputs, dg, g.shape[0], *_sizes(w, x, a),
            triton.next_power_of_2(x.shape[1]), probes is not None, num_warps=1,
        )
    return (*outputs, dg)


def _tensor_vjp(w, x, a, i, g, probes=None):
    e, k, c = x.shape
    heads = w.shape[1]

    def expand(t):
        return t[:, :, None].expand(e, heads, c // heads).reshape(e, 1, c)

    if probes is not None:
        pw, px, pa = probes
        probes = (px, None if pw is None else expand(pw), pa)
    dg, dx, dw, da = _gated_rotation_vjp(x, expand(w), a, g.index_select(0, i), probes)
    if dw is not None:
        dw = dw.reshape(e, k, heads, c // heads).sum((1, 3))
    if dg is not None:
        dg = torch.zeros_like(g).index_add(0, i, dg)
    return dw, dx, da, dg


class _Pullback(torch.autograd.Function):
    @staticmethod
    def forward(ctx, w, x, a, i, g):
        ctx.save_for_backward(w, x, a, i, g)
        ctx.set_materialize_grads(False)
        result = _vjp(w, x, a, i, g)[:3]
        if not g.requires_grad and sum(ctx.needs_input_grad[:3]) == 1:
            ctx.mark_non_differentiable(*result)
        return result

    @staticmethod
    def backward(ctx, pw, px, pa):
        probes = (pw, px, pa)
        fields = ctx.saved_tensors
        if (torch.is_grad_enabled() or any(p is None for p in probes)
                or requires_tensor_path(*fields, *probes, atomic=True)):
            dw, dx, da, dg = _tensor_vjp(*fields, probes)
        else:
            dw, dx, da, dg = _vjp(*fields, probes)
        return dw, dx, da, None, dg


class _RotatedSum(torch.autograd.Function):
    @staticmethod
    def forward(ctx, w, x, a, i, n):
        ctx.save_for_backward(w, x, a, i)
        w, x, a, i = resolve_neg(w, x, a, i)
        y = x.new_zeros((n, a.shape[1], x.shape[2]))
        with torch.cuda.device(x.device):
            _rotate[(x.shape[0],)](w, x, a, i, y, n, *_sizes(w, x, a))
        return y

    @staticmethod
    def backward(ctx, grad):
        fields = ctx.saved_tensors
        if requires_tensor_path(*fields, grad):
            return (*_tensor_vjp(*fields, grad)[:3], None, None)
        return (*_Pullback.apply(*fields, grad), None, None)


_failed = set()


def fused(w, x, a, i, n):
    if (w.dtype != torch.float32 or x.dtype != w.dtype or a.dtype != w.dtype
            or torch.version.cuda is None or torch.is_autocast_enabled() or not full_precision_matmul()
            or torch.are_deterministic_algorithms_enabled() or requires_tensor_path(w, x, a, i)
            or getattr(torch.autograd.forward_ad, "_current_level", 0) >= 0):
        return None
    if (not 0 < x.shape[0] < 2**31 or n <= 0 or not i.is_contiguous() or x.stride(-1) != 1 or w.stride(-1) != 1
            or x.shape[2] != 64 or w.shape[1] != 4 or a.shape[1] != 9 or x.shape[1] not in (3, 7, 9)):
        return None
    key = (x.device, x.shape[1])
    if key in _failed:
        return None
    try:
        return _RotatedSum.apply(w, x, a, i, n)
    except LAUNCH_ERRORS as error:
        if not toolchain_unavailable(error):
            raise
        _failed.add(key)
        return None
