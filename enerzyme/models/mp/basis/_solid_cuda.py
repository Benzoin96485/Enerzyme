"""Experimental solid harmonics in e3nn component order. Independent of normalization."""

import torch
import triton
import triton.language as tl

from ..nn.guards import recompute_vjp
from ..nn.md_kernels import channel_kernel_enabled
from ..ops.triton_support import LAUNCH_ERRORS, requires_tensor_path, toolchain_unavailable


@triton.jit
def _solid(
    X, Y, Z, Out, G, DX, DY, DZ, n, sx, sy, sz, L: tl.constexpr, BLOCK: tl.constexpr
):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = i < n
    x = tl.load(X + i * sx, mask, 0.0)
    y = tl.load(Y + i * sy, mask, 0.0)
    z = tl.load(Z + i * sz, mask, 0.0)
    row = i * ((L + 1) * (L + 1))
    r2 = x * x + y * y + z * z
    zero = tl.full((BLOCK,), 0.0, tl.float32)
    one = tl.full((BLOCK,), 1.0, tl.float32)
    cr, ci = one, zero
    dx, dy, dz, dr = zero, zero, zero, zero
    for m in tl.static_range(0, L + 1):
        # Scaled real and imaginary parts of (z + ix)^m.
        px, pi = cr, ci
        if m > 0:
            k = tl.sqrt(3.0 if m == 1 else (2 * m + 1.0) / (2 * m))
            if m == 1:
                cr, ci = k * z, k * x
            else:
                cr, ci = k * (z * px - x * pi), k * (z * pi + x * px)
        q, prev = one, zero
        dq, dp, rq, rp = zero, zero, zero, zero
        dc, ds = zero, zero
        for j in tl.static_range(0, L + 1 - m):
            ell = j + m
            mid = row + ell * (ell + 1)
            if j > 0:
                # Associated Legendre recurrence homogeneous in y and r^2.
                a = tl.sqrt((4.0 * ell * ell - 1.0) / (ell * ell - m * m))
                if j == 1:
                    q, prev = a * y, q
                    if G is not None:
                        dq, dp = a * one, dq
                else:
                    b = tl.sqrt(
                        ((2.0 * ell + 1.0) * ((ell - 1) * (ell - 1) - m * m))
                        / ((2.0 * ell - 3.0) * (ell * ell - m * m))
                    )
                    if G is not None:
                        dq, dp = a * (q + y * dq) - b * r2 * dp, dq
                        rq, rp = a * y * rq - b * (prev + r2 * rp), rq
                    q, prev = a * y * q - b * r2 * prev, q
            if G is None:
                tl.store(Out + mid + m, cr * q, mask)
                if m > 0:
                    tl.store(Out + mid - m, ci * q, mask)
            elif j > 0 or m > 0:
                g = tl.load(G + mid + m, mask, 0.0)
                d = g * cr
                if m > 0:
                    h = tl.load(G + mid - m, mask, 0.0)
                    d += h * ci
                    dc += g * q
                    ds += h * q
                if j > 0:
                    dy += d * dq
                if j > 1:
                    dr += d * rq
        if G is not None and m > 0:
            dx += (m * k) * (px * ds - pi * dc)
            dz += (m * k) * (px * dc + pi * ds)
    if G is not None:
        tl.store(DX + i, dx + 2.0 * x * dr, mask)
        tl.store(DY + i, dy + 2.0 * y * dr, mask)
        tl.store(DZ + i, dz + 2.0 * z * dr, mask)


def _launch(lmax, x, y, z, g=None):
    n = len(x)
    value = x.new_empty(n, (lmax + 1) ** 2) if g is None else None
    grad = (None,) * 3 if g is None else tuple(x.new_empty(n) for _ in range(3))
    block = 128
    if n:
        _solid[(triton.cdiv(n, block),)](
            x,
            y,
            z,
            value,
            g,
            *grad,
            n,
            x.stride(0),
            y.stride(0),
            z.stride(0),
            lmax,
            block,
        )
    return value if g is None else grad


def _record(counts, key, x):
    counts[key] += 1
    if x.is_cuda and torch.cuda.is_current_stream_capturing():
        label = "captured" if key == "forward" else "captured_vjp"
        counts[label] = counts.get(label, 0) + 1


def _unavailable(error, counts):
    if torch.cuda.is_current_stream_capturing() or not toolchain_unavailable(error):
        raise error
    counts["unavailable"] = True


class _Solid(torch.autograd.Function):
    @staticmethod
    def forward(ctx, lmax, x, y, z, counts):
        ctx.lmax, ctx.counts = lmax, counts
        ctx.save_for_backward(x, y, z)
        result = _launch(lmax, x, y, z)
        _record(counts, "forward", x)
        return result

    @staticmethod
    def backward(ctx, grad):
        x, y, z = ctx.saved_tensors
        higher = torch.is_grad_enabled()
        if (not higher and channel_kernel_enabled(grad, False, planned=True)
                and not requires_tensor_path(x, y, z, grad)):
            try:
                dx = _launch(ctx.lmax, x, y, z, grad.resolve_neg().contiguous())
            except LAUNCH_ERRORS as ex:
                _unavailable(ex, ctx.counts)
            else:
                _record(ctx.counts, "vjp", x)
                return None, *dx, None
        # The outer normalization still belongs to PyTorch. Rebuild just the
        # polynomial with independent coordinate edges for mixed derivatives.
        from e3nn.o3._spherical_harmonics import _spherical_harmonics

        def harmonics(*pts):
            return (_spherical_harmonics(ctx.lmax, *pts),)

        dx = recompute_vjp(harmonics, (x, y, z), (grad,))
        ctx.counts["higher"] += int(higher)
        return None, *dx, None


def fused(lmax, directions, counts):
    if requires_tensor_path(directions):
        return None
    try:
        return _Solid.apply(lmax, *directions.unbind(-1), counts)
    except LAUNCH_ERRORS as ex:
        _unavailable(ex, counts)
