"""Fused four-term screening, directed Coulomb sum and its two pullbacks.

For each edge let p be the sum of the two powered atomic numbers, r(p,s)
the inverse screening length, q = d*r and phi(q) the four-term screen.
The energy is k*env*u*phi, with u the reciprocal clamped distance.
ORDER=1 differentiates this product. ORDER=2 differentiates its pullback
along the input cotangents (variables prefixed v), also returning the VJP
with respect to the upstream node gradient.
"""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from ..mp.basis.envelope import polynomial_envelope
from ..mp.ops.triton_support import LAUNCH_ERRORS, toolchain_unavailable
from ._zbl import _native


@triton.jit
def _screened_pair(Z, P, D, E, RECEIVER, SENDER, S, C, B, G, Y, DP, DD, DE, PARTIAL,
                   PP, PD, PE, PS, PC, PB, n, edges, kehalf, fixed_scale, exponent,
                   COVALENT: tl.constexpr, ORDER: tl.constexpr, BLOCK: tl.constexpr):
    group = tl.program_id(0)
    edge = group.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    valid = edge < edges
    i = tl.load(RECEIVER + edge, valid, 0)
    j = tl.load(SENDER + edge, valid, 0)
    # The native sender lookup uses advanced indexing, including negative j.
    j = tl.where(j < 0, j + n, j)
    ok = (i >= 0) & (i < n) & (j >= 0) & (j < n)
    tl.device_assert(~valid | ok, "ZBL endpoint outside atom table")
    valid = valid & ok
    z1 = tl.load(Z + i, valid, 0.)
    z2 = tl.load(Z + j, valid, 0.)
    p = tl.load(P + i, valid, 1.) + tl.load(P + j, valid, 1.)
    d = tl.load(D + edge, valid, 1.)
    if COVALENT:
        # E stores a node radius here. Keep powers and additions in the same
        # order as polynomial_envelope, including the strict upper cutoff.
        radius = tl.maximum(tl.load(E + i, valid, 1.) + tl.load(E + j, valid, 1.), 1e-6)
        x = tl.div_rn(d, radius)
        inside = x < 1.
        x = tl.where(inside, x, 0.)
        a0 = -(exponent + 1.) * (exponent + 2.) * 0.5
        a1 = exponent * (exponent + 2.)
        a2 = -exponent * (exponent + 1.) * 0.5
        xp = libdevice.pow(x, exponent)
        xp1 = libdevice.pow(x, exponent + 1.)
        xp2 = libdevice.pow(x, exponent + 2.)
        env = tl.where(inside, 1. + a0 * xp + a1 * xp1 + a2 * xp2, 0.)
        if ORDER > 0:
            xm = libdevice.pow(x, exponent - 1.)
            de = (a2 * (exponent + 2.) * xp1 + a1 * (exponent + 1.) * xp + a0 * exponent * xm) / radius
            de = tl.where(inside, de, 0.)
        if ORDER == 2:
            xm2 = libdevice.pow(x, exponent - 2.)
            dde = (a2 * (exponent + 2.) * (exponent + 1.) * xp
                   + a1 * (exponent + 1.) * exponent * xm + a0 * exponent * (exponent - 1.) * xm2)
            dde = tl.where(inside, dde / (radius * radius), 0.)
    else:
        env = tl.load(E + edge, valid, 0.)
    if S is None:
        s = fixed_scale
    else:
        s = tl.load(S)
    if COVALENT:
        length = s / p
        safe = tl.maximum(length, 1e-8)
        rate = 1.0 / safe
        q = d / safe
        floor = 1e-8
    else:
        rate = s * p
        q = d * rate
        floor = 1e-6
    k = kehalf * z1 * z2
    u = 1.0 / tl.maximum(d, floor)
    value = k * u * env
    if ORDER > 0:
        grad = tl.load(G + i, valid, 0.)
        du = tl.where(d >= floor, -u * u, 0.)
        if S is not None:
            # Partial derivatives of the inverse screening length r(p,s).
            if COVALENT:
                rp = tl.where(length >= 1e-8, 1. / s, 0.)
                rs = -rate * rp
            else:
                rp = s
                rs = p
    if ORDER == 2:
        # Differentiate the first pullback along all incoming cotangents.
        vd = tl.load(PD + edge, valid, 0.)
        if COVALENT:
            ve = de * vd
        else:
            ve = tl.load(PE + edge, valid, 0.)
        if S is not None:
            vp = tl.load(PP + i, valid, 0.) + tl.load(PP + j, valid, 0.)
            vs = tl.load(PS)
            vr = rp * vp + rs * vs
            if COVALENT:
                vrp = -rp * rp * vs
                vrs = -vr * rp - rate * vrp
            else:
                vrp = vs
                vrs = vp
        else:
            vr = 0.
        vq = vd * rate + vr * d
        vu = du * vd
        vdu = -2. * u * vu
        vv = k * (vu * env + u * ve)
    phi = 0.
    dq = 0.
    vphi = 0.
    vdq = 0.
    for m in tl.static_range(4):
        c = tl.load(C + m)
        b = tl.load(B + m)
        ex = tl.exp(-b * q)
        term = c * ex
        phi += term
        if ORDER > 0:
            dq -= b * term
        if ORDER == 2:
            if S is not None:
                vc = tl.load(PC + m)
                vb = tl.load(PB + m)
            else:
                vc = 0.
                vb = 0.
            vex = -ex * (vb * q + b * vq)
            vt = vc * ex + c * vex
            vphi += vt
            vdq -= vb * term + b * vt
        if ORDER > 0 and S is not None:
            if ORDER == 1:
                gc = value * ex
                gb = -value * q * term
            else:
                gc = vv * ex + value * vex
                gb = -(vv * q + value * vq) * term - value * q * vt
            tl.store(PARTIAL + group * 9 + 1 + m, tl.sum(grad * gc, axis=0))
            tl.store(PARTIAL + group * 9 + 5 + m, tl.sum(grad * gb, axis=0))
    if ORDER == 0:
        tl.atomic_add(Y + i, value * phi, valid, sem="relaxed")
    else:
        gq = value * dq
        if ORDER == 1:
            gd = k * env * du * phi + gq * rate
            ge = k * u * phi
            if S is not None:
                gp = gq * d * rp
                gs = gq * d * rs
        else:
            tl.atomic_add(Y + i, vv * phi + value * vphi, valid, sem="relaxed")
            vgq = vv * dq + value * vdq
            gd = (k * ((ve * du + env * vdu) * phi + env * du * vphi)
                  + vgq * rate + gq * vr)
            ge = k * (vu * phi + u * vphi)
            if S is not None:
                gp = (vgq * d + gq * vd) * rp + gq * d * vrp
                gs = (vgq * d + gq * vd) * rs + gq * d * vrs
        if COVALENT:
            gd += ge * de
            if ORDER == 2:
                gd += k * u * phi * dde * vd
        else:
            tl.store(DE + edge, grad * ge, valid)
        tl.store(DD + edge, grad * gd, valid)
        if S is not None:
            tl.atomic_add(DP + i, grad * gp, valid, sem="relaxed")
            tl.atomic_add(DP + j, grad * gp, valid, sem="relaxed")
            tl.store(PARTIAL + group * 9, tl.sum(grad * gs, axis=0))


def _evaluate(inputs, settings, order, probes=None):
    z, p, d, env, i, j, s, c, b, grad = inputs
    half, fixed_scale, exponent = settings
    covalent = exponent is not None
    block = 256
    groups = triton.cdiv(d.numel(), block)
    y = torch.zeros_like(z) if order != 1 else None
    dp = dd = de = partial = ds = dc = db = None
    if order:
        dd = torch.empty_like(d)
        if not covalent:
            de = torch.empty_like(env)
        if s is not None:
            dp = torch.zeros_like(p)
            partial = z.new_empty((groups, 9))
    if probes is None:
        probes = (None,) * 6
    else:
        probes = tuple(t.contiguous() if t is not None else None for t in probes)
    with torch.cuda.device(z.device):
        _screened_pair[(groups,)](
            *inputs, y, dp, dd, de, partial, *probes, z.numel(), d.numel(),
            half, fixed_scale, float(exponent or 0), covalent, order, block, debug=True, enable_fp_fusion=False,
        )
    if partial is not None:
        # Avoid contended global atomics on the nine shared scalar parameters.
        sums = partial.sum(dim=0)
        ds, dc, db = sums[:1].view_as(s), sums[1:5], sums[5:]
    return y, (dp, dd, de, ds, dc, db)


def _higher_derivatives(inputs, settings, probes):
    """Replay only the local expression when a derivative beyond two is requested."""
    half, fixed_scale, exponent = settings
    # Independent copies separate D from an external cutoff that depends on D,
    # while clone keeps both connected to the original computation graph.
    fields = list(inputs)
    slots = [k for k, probe in zip((1, 2, 3, 6, 7, 8), probes) if probe is not None]
    for k in (*slots, 9):
        fields[k] = fields[k].clone().requires_grad_(True)
    z, p, d, env, i, j, scale, c, b, grad = fields
    if exponent is not None:
        env = polynomial_envelope(d, (env[i] + env[j]).clamp_min(1e-6), exponent)
    y = _native(z, p, d, env, i, j, fixed_scale if scale is None else scale, c, b, half, exponent is not None)
    leaves = [fields[k] for k in slots]
    first = torch.autograd.grad(y, leaves, grad, create_graph=True)
    active = [probe for probe in probes if probe is not None]
    second = torch.autograd.grad(first, [*leaves, grad], active, create_graph=True, allow_unused=True)
    result = [None] * len(inputs)
    for k, value in zip((*slots, 9), second):
        result[k] = value
    return (None, *result)


class _Pullback(torch.autograd.Function):
    @staticmethod
    def forward(ctx, settings, *inputs):
        ctx.save_for_backward(*inputs)
        ctx.settings = settings
        return _evaluate(inputs, settings, 1)[1]

    @staticmethod
    def backward(ctx, *probes):
        if torch.is_grad_enabled():
            return _higher_derivatives(ctx.saved_tensors, ctx.settings, probes)
        dg, (dp, dd, de, ds, dc, db) = _evaluate(ctx.saved_tensors, ctx.settings, 2, probes)
        return None, None, dp, dd, de, None, None, ds, dc, db, dg


class _ZBL(torch.autograd.Function):
    @staticmethod
    def forward(ctx, settings, *inputs):
        ctx.save_for_backward(*inputs)
        ctx.settings = settings
        return _evaluate((*inputs, None), settings, 0)[0]

    @staticmethod
    def backward(ctx, grad):
        dp, dd, de, ds, dc, db = _Pullback.apply(ctx.settings, *ctx.saved_tensors, grad.contiguous())
        return None, None, dp, dd, de, None, None, ds, dc, db


_failed = set()


def fused(z, p, d, env, i, j, scale, c, b, kehalf, exponent):
    covalent = exponent is not None
    if (torch.version.cuda is None or torch.is_autocast_enabled()
            or not isinstance(env, torch.Tensor) or not isinstance(kehalf, (float, int))
            or torch.are_deterministic_algorithms_enabled() or torch._C._are_functorch_transforms_active()
            or getattr(torch.autograd.forward_ad, "_current_level", 0) >= 0):
        return None
    fixed = not isinstance(scale, torch.Tensor)
    floating = (z, p, d, env, c, b) if fixed else (z, p, d, env, c, b, scale)
    if (z.requires_grad or z.ndim != 1 or p.shape != z.shape or not z.numel()
            or d.ndim != 1 or not d.numel() or env.shape != (z.shape if covalent else d.shape)
            or (covalent and (env.requires_grad or exponent not in (5, 6)))
            or c.shape != (4,) or b.shape != (4,)
            or (fixed and (p.requires_grad or c.requires_grad or b.requires_grad))
            or (not fixed and scale.numel() != 1)
            or any(t.dtype != torch.float32 for t in floating)
            or any(t.shape != d.shape or t.dtype not in (torch.int32, torch.int64) for t in (i, j))
            or any(t.device != d.device or not t.is_contiguous() for t in (*floating, i, j))):
        return None
    key = (z.device, covalent, fixed)
    if key in _failed:
        return None
    settings = (kehalf, scale if fixed else 0., exponent)
    try:
        return _ZBL.apply(settings, z, p, d, env, i, j, None if fixed else scale, c, b)
    except LAUNCH_ERRORS as error:
        if not toolchain_unavailable(error):
            raise
        _failed.add(key)
        return None
