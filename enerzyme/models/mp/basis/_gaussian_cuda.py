"""CUDA Gaussian expansion and two pullbacks for fixed or learned shapes."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from ..ops.triton_support import LAUNCH_ERRORS, toolchain_unavailable


@triton.jit
def _gaussian(
    Z, CENTER, COEFF, WINDOW, G, A, B, MU_TANGENT, COEFF_TANGENT, OUTPUT, DZ, DW, PARTIAL,
    N, C: tl.constexpr, SCALAR: tl.constexpr, MODE: tl.constexpr,
    ROWS: tl.constexpr, COLS: tl.constexpr,
):
    # A whole basis row fits in a tile. Its derivatives reduce over channels
    # without scatter, atomics or storing the edge-by-channel residual.
    rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    cols = tl.arange(0, COLS)
    mask = (rows[:, None] < N) & (cols[None, :] < C)
    offset = rows[:, None] * C + cols[None, :]
    z = tl.load(Z + rows, rows < N, 0.)
    mu = tl.load(CENTER + cols, cols < C, 0.)
    if SCALAR:
        coeff = tl.load(COEFF)
    else:
        coeff = tl.load(COEFF + cols, cols < C, 0.)[None, :]
    delta = z[:, None] - mu[None, :]
    value = libdevice.exp(coeff * (delta * delta))
    if WINDOW is not None:
        weight = tl.load(WINDOW + rows, rows < N, 0.)[:, None]
    else:
        weight = 1.
    if MODE == 0:
        tl.store(OUTPUT + offset, weight * value, mask)
    else:
        g = tl.load(G + offset, mask, 0.)
        if MODE == 1:
            dz = ((g * weight) * value * coeff) * (2. * delta)
            if PARTIAL is not None:
                dq = (g * weight) * value * (delta * delta)
            if WINDOW is not None:
                dw = g * value
        else:
            # d/d(z,w,g) of a * sum(g w phi') + b * sum(g phi)
            a = tl.load(A + rows, rows < N, 0.)[:, None]
            if WINDOW is not None:
                b = tl.load(B + rows, rows < N, 0.)[:, None]
            else:
                b = 0.
            slope = (2. * delta) * coeff
            if PARTIAL is not None:
                # Differentiate the directional derivative of w exp(q (z - mu)^2).
                d = a - tl.load(MU_TANGENT + cols, cols < C, 0.)[None, :]
                if SCALAR:
                    t = tl.load(COEFF_TANGENT)
                else:
                    t = tl.load(COEFF_TANGENT + cols, cols < C, 0.)[None, :]
                exponent = slope * d + delta * delta * t
                scale = weight * exponent + b
                dz = (g * value) * (slope * scale + weight * 2. * (coeff * d + delta * t))
                dq = (g * value) * (delta * delta * scale + weight * 2. * delta * d)
                if WINDOW is not None:
                    dw = (g * value) * exponent
                tl.store(OUTPUT + offset, value * scale, mask)
            else:
                first = value * slope
                second = first * slope + value * (2. * coeff)
                dz = g * (a * weight * second + b * first)
                if WINDOW is not None:
                    dw = (a * g) * first
                tl.store(OUTPUT + offset, a * weight * first + b * value, mask)
        if PARTIAL is not None:
            # d/dmu = -d/dz per entry. Keep one partial row per tile, then
            # sum the small [tiles, 2, channels] buffer without atomic updates.
            start = tl.program_id(0).to(tl.int64) * 2 * C + cols
            tl.store(PARTIAL + start, -tl.sum(dz, axis=0), cols < C)
            tl.store(PARTIAL + start + C, tl.sum(dq, axis=0), cols < C)
        tl.store(DZ + rows, tl.sum(dz, axis=1), rows < N)
        if WINDOW is not None:
            tl.store(DW + rows, tl.sum(dw, axis=1), rows < N)


_failed = set()


def _launch(mode, z, center, coeff, window, g=None, a=None, b=None, mu_tangent=None, coeff_tangent=None):
    n, channels = z.numel(), center.numel()
    learned = center.requires_grad or coeff.requires_grad
    key = z.device, z.dtype, channels, coeff.numel(), window is not None, learned
    if key in _failed:
        return None
    out = z.new_empty((n, channels)) if mode != 1 else None
    dz = torch.empty_like(z) if mode else None
    dw = torch.empty_like(window) if mode and window is not None else None
    tile = triton.next_power_of_2(channels)
    rows = min(32, (1024 if learned else 512) // tile)
    tiles = triton.cdiv(n, rows)
    partial = z.new_empty((tiles, 2, channels)) if mode and learned else None
    try:
        with torch.cuda.device(z.device):
            _gaussian[(tiles,)](
                z, center, coeff, window, g, a, b, mu_tangent, coeff_tangent,
                out, dz, dw, partial, n, channels,
                coeff.numel() == 1, mode, rows, tile, num_warps=4, enable_fp_fusion=False,
            )
    except LAUNCH_ERRORS as error:
        if not toolchain_unavailable(error):
            raise
        _failed.add(key)
        return None
    dc = dq = None
    if partial is not None:
        dc, dq = partial.sum(dim=0).unbind()
        dq = dq.sum_to_size(coeff.shape)
    return out, dz, dc, dq, dw


class _Pullback(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z, center, coeff, window, g):
        ctx.save_for_backward(z, center, coeff, window, g)
        result = _launch(1, z, center, coeff, window, g)
        if result is not None:
            return result[1:]
        delta = z - center
        value = torch.exp(coeff * delta.square())
        weighted = g if window is None else g * window
        dz = weighted * value * coeff * (2 * delta)
        dw = None if window is None else (g * value).sum(1, keepdim=True)
        dc = dq = None
        if center.requires_grad or coeff.requires_grad:
            dc = -dz.sum(0)
            dq = (weighted * value * delta.square()).sum_to_size(coeff.shape)
        return dz.sum(1, keepdim=True), dc, dq, dw

    @staticmethod
    def backward(ctx, a, mu_tangent, coeff_tangent, b):
        z, center, coeff, window, g = ctx.saved_tensors
        if not torch.is_grad_enabled():
            result = _launch(2, z, center, coeff, window, g, a.contiguous(),
                             None if b is None else b.contiguous(),
                             None if mu_tangent is None else mu_tangent.contiguous(),
                             None if coeff_tangent is None else coeff_tangent.contiguous())
            if result is not None:
                dg, dz, dc, dq, dw = result
                return dz, dc, dq, dw, dg
        # Native operations also cover higher derivatives and missing toolchains.
        delta = z - center
        value = torch.exp(coeff * delta.square())
        slope = 2 * delta * coeff
        weight = 1 if window is None else window
        if b is None:
            b = 0
        if mu_tangent is not None:
            d = a - mu_tangent
            exponent = slope * d + delta.square() * coeff_tangent
            scale = weight * exponent + b
            dz = g * value * (slope * scale + weight * 2 * (coeff * d + delta * coeff_tangent))
            dq = g * value * (delta.square() * scale + weight * 2 * delta * d)
            dw = None if window is None else (g * value * exponent).sum(1, keepdim=True)
            return dz.sum(1, keepdim=True), -dz.sum(0), dq.sum_to_size(coeff.shape), dw, value * scale
        first = value * slope
        second = first * slope + value * (2 * coeff)
        dz = (g * (a * weight * second + b * first)).sum(1, keepdim=True)
        dw = None if window is None else (a * g * first).sum(1, keepdim=True)
        return dz, None, None, dw, a * weight * first + b * value


class _Expansion(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z, center, coeff, window):
        ctx.save_for_backward(z, center, coeff, window)
        result = _launch(0, z, center, coeff, window)
        return result[0] if result is not None else None

    @staticmethod
    def backward(ctx, grad):
        z, center, coeff, window = ctx.saved_tensors
        return _Pullback.apply(z, center, coeff, window, grad.contiguous())


def fused_gaussian(z, center, coeff, window, *, learned_shapes=False):
    """One coordinate and optional differentiable scalar window per edge."""
    if (
        z.dtype not in (torch.float32, torch.float64)
        or not z.is_cuda or torch.version.cuda is None or not z.is_contiguous()
        or z.ndim != 2 or z.shape[1] != 1 or not z.numel()
        or center.ndim != 1 or not 1 <= center.numel() <= 256
        or coeff.ndim > 1 or coeff.numel() not in (1, center.numel())
        or any(t.device != z.device or t.dtype != z.dtype or not t.is_contiguous()
               or (t.requires_grad and not learned_shapes)
               for t in (center, coeff))
        or (window is not None and (window.shape != z.shape or window.device != z.device
                                    or window.dtype != z.dtype or not window.is_contiguous()))
        or torch.is_autocast_enabled() or torch._C._are_functorch_transforms_active()
        or getattr(torch.autograd.forward_ad, "_current_level", 0) >= 0
    ):
        return None
    return _Expansion.apply(z, center, coeff, window)
