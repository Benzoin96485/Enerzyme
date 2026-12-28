"""Bilinear angular lift and its pullback over independent edge rows."""

import math

import torch
import triton
import triton.language as tl

from .triton_support import LAUNCH_ERRORS, requires_tensor_path, toolchain_unavailable


@triton.jit(do_not_specialize=["edges"])
def _lift(B, W, Y, DB, DW, edges, sb, sw, sy, sb2, sw2,
          C: tl.constexpr, L: tl.constexpr, R: tl.constexpr, VJP: tl.constexpr):
    # Use wide offsets also for large, strided views into upstream tensors.
    e = tl.program_id(0).to(tl.int64) * R + tl.arange(0, R)
    u = tl.arange(0, C)
    ok = e < edges
    for degree in tl.static_range(0, L):
        gate = u[None, :] * L + degree
        w = tl.load(W + sw * e[:, None] + gate, ok[:, None], 0.)
        if VJP:
            dw = tl.full((R, C), 0., tl.float32)
        elif DW is not None:
            w2 = tl.load(DW + sw2 * e[:, None] + gate, ok[:, None], 0.)
        for m in tl.static_range(0, 2 * degree + 1):
            b = tl.load(B + sb * e + degree * degree + m, ok, 0.)
            col = degree * degree * C + u[None, :] * (2 * degree + 1) + m
            ptr = Y + sy * e[:, None] + col
            if VJP:
                g = tl.load(ptr, ok[:, None], 0.)
                dw += g * b[:, None]
                db = tl.sum(w * g, axis=1)
                tl.store(DB + e * (L * L) + degree * degree + m, db, ok)
            else:
                value = w * b[:, None]
                if DB is not None:
                    b2 = tl.load(DB + sb2 * e + degree * degree + m, ok, 0.)
                    value += w2 * b2[:, None]
                tl.store(ptr, value, ok[:, None])
        if VJP:
            tl.store(DW + e[:, None] * (C * L) + gate, dw, ok[:, None])


def _rows(t):
    # Saved-tensor hooks and higher derivatives need not preserve strides.
    t = t.resolve_neg()
    return t if t.stride(1) == 1 else t.contiguous()


def _run(basis, weights, grad=None, plus=None):
    n = len(basis)
    levels = math.isqrt(basis.shape[1])
    channels = weights.shape[1] // levels
    rows = max(1, 128 // channels)
    with torch.cuda.device_of(basis):
        b, w = _rows(basis), _rows(weights)
        if grad is None:
            y = b.new_empty(n, channels * levels**2)
            db, dw = (None, None) if plus is None else map(_rows, plus)
        else:
            y = _rows(grad)
            db, dw = b.new_empty(b.shape), w.new_empty(w.shape)
        _lift[(triton.cdiv(n, rows),)](
            b, w, y, db, dw, n, b.stride(0), w.stride(0), y.stride(0),
            0 if plus is None else db.stride(0), 0 if plus is None else dw.stride(0), channels, levels, rows,
            grad is not None, num_warps=channels * rows // 32, enable_fp_fusion=False,
        )
        return y if grad is None else (db, dw)


class Lift(torch.autograd.Function):
    @staticmethod
    def forward(ctx, basis, weights, audit):
        ctx.audit = audit
        ctx.save_for_backward(basis, weights)
        return _run(basis, weights)

    @staticmethod
    def backward(ctx, grad):
        return (*_derivative(ctx.audit, *ctx.saved_tensors, grad), None)


class _Pullback(torch.autograd.Function):
    @staticmethod
    def forward(ctx, basis, weights, grad, audit):
        ctx.audit = audit
        ctx.save_for_backward(basis, weights, grad)
        ctx.set_materialize_grads(False)
        return _run(basis, weights, grad)

    @staticmethod
    def backward(ctx, p, q):
        basis, weights, grad = ctx.saved_tensors
        # The two mixed partials are another pullback. There is no
        # dependence of dB on B, or of dW on W. Preserve absent paths.
        db = dw = dg = None
        if (q is not None and ctx.needs_input_grad[0]) or (p is not None and ctx.needs_input_grad[1]):
            db, dw = _derivative(ctx.audit, basis if p is None else p, weights if q is None else q, grad)
        if ctx.needs_input_grad[2]:
            if p is not None and q is not None:
                dg = _tangent(ctx.audit, basis, weights, p, q)
            elif p is not None:
                dg = _derivative(ctx.audit, p, weights)
            elif q is not None:
                dg = _derivative(ctx.audit, basis, q)
        return db if q is not None else None, dw if p is not None else None, dg, None


def _tangent(audit, basis, weights, p, q):
    # L(p, W) + L(B, q) in one write. Leave both operations visible to
    # autograd for a higher derivative and to vmap for a batched VJP.
    if (not torch.is_grad_enabled() and not requires_tensor_path(basis, weights, p, q)
            and basis.dtype == weights.dtype == p.dtype == q.dtype == torch.float32):
        try:
            return _run(p, weights, None, (basis, q))
        except LAUNCH_ERRORS as exc:
            if not toolchain_unavailable(exc):
                raise
            audit.decline()
    return _derivative(audit, p, weights) + _derivative(audit, basis, q)


def _derivative(audit, basis, weights, grad=None):
    # The primal may already have been returned when compilation of
    # the reverse kernel fails. Retain a differentiable tensor path.
    try:
        if not requires_tensor_path(basis, weights, grad):
            if grad is None:
                return Lift.apply(basis, weights, audit)
            return _Pullback.apply(basis, weights, grad, audit)
    except LAUNCH_ERRORS as exc:
        if not toolchain_unavailable(exc):
            raise
    audit.decline()
    levels = math.isqrt(basis.shape[1])
    channels = weights.shape[1] // levels
    sizes = [2 * degree + 1 for degree in range(levels)]
    pieces = basis.split(sizes, -1)
    # Legacy vmap (is_grads_batched) supports reshape but not unflatten.
    gates = weights.reshape(len(weights), channels, levels).unbind(-1)
    if grad is None:
        return torch.cat([(w.unsqueeze(-1) * b.unsqueeze(1)).reshape(len(b), -1)
                          for b, w in zip(pieces, gates)], -1)
    parts = grad.split([size * channels for size in sizes], -1)
    blocks = [g.reshape(len(g), channels, size) for g, size in zip(parts, sizes)]
    db = torch.cat([(g * w.unsqueeze(-1)).sum(1) for g, w in zip(blocks, gates)], -1)
    dw = torch.stack([(g * b.unsqueeze(1)).sum(-1) for g, b in zip(blocks, pieces)], -1)
    return db, dw.reshape(len(dw), -1)
