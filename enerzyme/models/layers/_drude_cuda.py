"""Isolated QMPFF interactions without a tensor of site pairs.

One program owns a receiving site. The reverse interaction is evaluated by
the other program, so each has the same per-host half energy and no atomic
accumulation. ORDER=-1 evaluates the SCF field, 0 the energy, 1 its VJP,
and 2 the directional derivative of that VJP.
"""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from ..mp.nn.guards import recompute_grad
from ..mp.ops.triton_support import LAUNCH_ERRORS, requires_tensor_path, resolve_neg, toolchain_unavailable
from .u_series import _FIELD, _POTENTIAL


@triton.jit
def _series(x, COEFS: tl.constexpr, DERIVATIVE: tl.constexpr):
    # The existing u-series and its derivative share all Gaussian evaluations.
    # Index the Python tuple at compile time. Older Triton cannot
    # subscript the constexpr wrapper, or infer f64 from these literals.
    v = tl.full((), COEFS.value[8], x.dtype) + x * 0.
    dv = x * 0.
    for k in tl.static_range(8):
        if DERIVATIVE:
            dv = v + x * dv
        v = tl.full((), COEFS.value[7 - k], x.dtype) + x * v
    for k in tl.static_range(4):
        weight = tl.full((), COEFS.value[9 + 2 * k], x.dtype)
        exponent = tl.full((), COEFS.value[10 + 2 * k], x.dtype)
        term = weight * libdevice.exp(exponent * x)
        v += term
        if DERIVATIVE:
            dv += exponent * term
    return v, dv


@triton.jit
def _soft(r2, dot, split, POT: tl.constexpr, FIELD: tl.constexpr, ORDER: tl.constexpr):
    x = libdevice.div_rn(r2, split * split)
    inv = 1. / libdevice.sqrt(tl.maximum(x, 1.))
    y = tl.minimum(x, 1.)
    phi = r2 * 0.
    a = r2 * 0.
    va = r2 * 0.
    if ORDER >= 0:
        value, _ = _series(y, POT, False)
        phi = libdevice.div_rn(tl.where(x < 1., value, inv), split)
    if ORDER != 0:
        value, deriv = _series(y, FIELD, ORDER == 2)
        far = inv * inv * inv
        a = -libdevice.div_rn(tl.where(x < 1., value, far), split * split * split)
        if ORDER == 2:
            deriv = tl.where(x < 1., deriv, -1.5 * far * inv * inv)
            va = -2. * dot * deriv / (split * split * split * split * split)
    return phi, a, va


@triton.jit
def _hard(r2, wi, wj, core_i, core_j, dot, vi, vj, ORDER: tl.constexpr):
    # Point-point, point-diffuse and diffuse-diffuse widths. ah denotes
    # d(width)/d(wi). The direction vi,vj perturbs the two host widths.
    mixed = libdevice.sqrt(0.5 * (wi * wi + wj * wj))
    width = tl.where(core_i, tl.where(core_j, 0., wj), tl.where(core_j, wi, mixed))
    # tl.maximum otherwise converts a Python float literal to FP32 before
    # promotion, perturbing the floor for coincident sites in a double solve.
    floor = tl.full((), .01, tl.float64)
    r = libdevice.sqrt(tl.maximum(r2, floor))
    w = tl.maximum(width, floor)
    x = libdevice.div_rn(r, w)
    poly = 1. + x * (11. / 16. + x * (3. / 16. + x / 48.))
    ex = libdevice.exp(-x)
    f = tl.where(width > 0., 1. - poly * ex, 1.)
    phi = libdevice.div_rn(f, r)
    a = r2 * 0.
    b = r2 * 0.
    va = r2 * 0.
    vb = r2 * 0.
    vwidth = r2 * 0.
    if ORDER != 0:
        dp = 11. / 16. + x * (3. / 8. + x / 16.)
        df = tl.where(width > 0., (poly - dp) * ex, 0.)
        r_inv3 = 1. / (r * r * r)
        a = tl.where(r2 >= floor, (x * df - f) * r_inv3, 0.)
        mask = width >= floor
        invmix = 0.5 / tl.maximum(mixed, tl.full((), 1.e-20, mixed.dtype))
        ah = tl.where(core_i, 0., tl.where(core_j, 1., wi * invmix))
        dw = tl.where(mask, -df / (w * w), 0.)
        b = dw * ah
        if ORDER == 2:
            bh = tl.where(core_j, 0., tl.where(core_i, 1., wj * invmix))
            vw = tl.where(mask, ah * vi + bh * vj, 0.)
            vah = tl.where(core_i | core_j, 0., invmix * (vi - 2. * ah * vw))
            vr = tl.where(r2 >= floor, dot / r, 0.)
            vx = (vr - x * vw) / w
            ddf = tl.where(width > 0., (2. * dp - poly - (3. / 8. + x / 8.)) * ex, 0.)
            va = tl.where(r2 >= floor, x * ddf * vx * r_inv3 - 3. * a * vr / r, 0.)
            vdw = tl.where(mask, -ddf * vx / (w * w) - 2. * dw * vw / w, 0.)
            vb = vdw * ah + dw * vah
            vwidth = dw * vw
    return phi, a, b, va, vb, vwidth


@triton.jit
def _pairs(P, X, Q, W, G, VX, VQ, VW, OUT, DX, DQ, DW, size, SPLIT: tl.constexpr,
           S: tl.constexpr, POT: tl.constexpr, FIELD: tl.constexpr,
           ORDER: tl.constexpr, BLOCK: tl.constexpr):
    site = tl.program_id(0)
    split = tl.full((), SPLIT, tl.float64)
    if ORDER == -1:
        # Skip the core receiver. Every site remains a source.
        left = site + site // (S - 1) + 1
    else:
        left = site
    i = left // S
    xi = tl.load(X + left * 3)
    yi = tl.load(X + left * 3 + 1)
    zi = tl.load(X + left * 3 + 2)
    qi = tl.load(Q + left)
    zero = tl.zeros((BLOCK,), X.dtype.element_ty)
    sx, sy, sz, sq, sw, se = zero, zero, zero, zero, zero, zero
    for begin in range(0, size, BLOCK):
        right = begin + tl.arange(0, BLOCK)
        j = right // S
        ok = (right < size) & (i != j)
        xj = tl.load(X + right * 3, ok, 0.)
        yj = tl.load(X + right * 3 + 1, ok, 0.)
        zj = tl.load(X + right * 3 + 2, ok, 0.)
        qj = tl.load(Q + right, ok, 0.)
        if ORDER == -1:
            x, y, z = xi - xj, yi - yj, zi - zj
        else:
            # Keep the host subtraction separate from the moving offsets.
            # Match the original i<j order in both directions.
            hx = tl.load(P + i * 3) - tl.load(P + j * 3, ok, 0.)
            hy = tl.load(P + i * 3 + 1) - tl.load(P + j * 3 + 1, ok, 0.)
            hz = tl.load(P + i * 3 + 2) - tl.load(P + j * 3 + 2, ok, 0.)
            x = tl.where(i < j, hx + xi - xj, hx - xj + xi)
            y = tl.where(i < j, hy + yi - yj, hy - yj + yi)
            z = tl.where(i < j, hz + zi - zj, hz - zj + zi)
        r2 = x * x + y * y + z * z
        dot = zero
        vi, vj = 0., zero
        if ORDER == 2:
            vx = tl.load(VX + left * 3) - tl.load(VX + right * 3, ok, 0.)
            vy = tl.load(VX + left * 3 + 1) - tl.load(VX + right * 3 + 1, ok, 0.)
            vz = tl.load(VX + left * 3 + 2) - tl.load(VX + right * 3 + 2, ok, 0.)
            vqi = tl.load(VQ + left)
            vqj = tl.load(VQ + right, ok, 0.)
            dot = x * vx + y * vy + z * vz
            if W is not None:
                vi = tl.load(VW + i)
                vj = tl.load(VW + j, ok, 0.)
        if W is None:
            phi, a, va = _soft(r2, dot, split, POT, FIELD, ORDER)
        else:
            wi = tl.load(W + i)
            wj = tl.load(W + j, ok, 0.)
            phi, a, b, va, vb, vwidth = _hard(r2, wi, wj, left % S == 0, right % S == 0, dot, vi, vj, ORDER)
        if ORDER == -1:
            sx -= qj * a * x
            sy -= qj * a * y
            sz -= qj * a * z
        elif ORDER == 0:
            se += qi * qj * phi
        else:
            if G is None:
                g = 1.
            else:
                g = 0.5 * (tl.load(G + i) + tl.load(G + j, ok, 0.))
            qq = qi * qj
            if ORDER == 1:
                weight = g * qq * a
                sx += weight * x
                sy += weight * y
                sz += weight * z
                sq += g * qj * phi
                if W is not None:
                    sw += g * qq * b
            else:
                vqq = vqi * qj + qi * vqj
                vphi = a * dot
                if W is not None:
                    vphi += vwidth
                    sw += g * (vqq * b + qq * vb)
                base = g * qq * a
                variation = g * (vqq * a + qq * va)
                sx += variation * x + base * vx
                sy += variation * y + base * vy
                sz += variation * z + base * vz
                sq += g * (vqj * phi + qj * vphi)
                if OUT is not None:
                    se += vqq * phi + qq * vphi
    if OUT is not None:
        tl.store(OUT + left, 0.5 * tl.sum(se, axis=0))
    if ORDER != 0:
        tl.store(DX + site * 3, tl.sum(sx, axis=0))
        tl.store(DX + site * 3 + 1, tl.sum(sy, axis=0))
        tl.store(DX + site * 3 + 2, tl.sum(sz, axis=0))
    if ORDER > 0:
        tl.store(DQ + left, tl.sum(sq, axis=0))
        if W is not None:
            tl.store(DW + left, tl.sum(sw, axis=0))


def _coefficients(series):
    factors, tail = series
    return tuple(tail) + tuple(v for pair in factors for v in pair)


_POT = _coefficients(_POTENTIAL)
_FLD = _coefficients(_FIELD)


def _evaluate(p, x, q, w, split, order, g=None, vx=None, vq=None, vw=None):
    n, sites = q.shape
    # The five site contributions nearly cancel for neutral atoms. Promote
    # the O(N) inputs before subtracting and round once per output.
    dtype = q.dtype
    inputs = resolve_neg(p, x, q, w, g, vx, vq, vw, contiguous=True)
    p, x, q, w, g, vx, vq, vw = (t.double() if t is not None else None for t in inputs)
    field = order == -1
    size = n * (sites - int(field))
    out = torch.empty_like(q) if order == 0 or (order == 2 and g is not None) else None
    dx = x.new_empty((n, sites - int(field), 3)) if order else None
    dq = torch.empty_like(q) if order > 0 else None
    dw = torch.empty_like(q) if order > 0 and w is not None else None
    with torch.cuda.device(x.device):
        _pairs[(size,)](p, x, q, w, g, vx, vq, vw, out, dx, dq, dw, q.numel(), float(split),
                        sites, _POT, _FLD, order, 128, enable_fp_fusion=False)
    result = (None if out is None else out.sum(1)), dx, dq, (None if dw is None else dw.sum(1))
    return tuple(t.to(dtype) if t is not None else None for t in result)


class _PairEnergy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, p, x, q, w, layer):
        ctx.save_for_backward(p, x, q, w)
        ctx.layer = layer
        return _evaluate(p, x, q, w, layer.split, 0)[0]

    @staticmethod
    def backward(ctx, grad):
        saved = ctx.saved_tensors
        if requires_tensor_path(*saved, grad):
            return _higher(ctx.layer, *saved, grad)
        dx, dq, dw = _PairGradient.apply(*saved, grad, ctx.layer)
        return dx.sum(1), dx, dq, dw, None


class _PairGradient(torch.autograd.Function):
    @staticmethod
    def forward(ctx, p, x, q, w, grad, layer):
        ctx.save_for_backward(p, x, q, w, grad)
        ctx.layer = layer
        return _evaluate(p, x, q, w, layer.split, 1, grad)[1:]

    @staticmethod
    def backward(ctx, vx, vq, vw):
        p, x, q, w, g = ctx.saved_tensors
        if torch.is_grad_enabled() or requires_tensor_path(p, x, q, w, g, vx, vq, vw):
            return _higher(ctx.layer, p, x, q, w, g, (vx, vq, vw))
        dg, dx, dq, dw = _evaluate(p, x, q, w, ctx.layer.split, 2, g, vx, vq, vw)
        return dx.sum(1), dx, dq, dw, dg, None


def _higher(layer, p, x, q, w, g, probes=None):
    """Replay blocked pairs for tensor-only VJPs and higher derivatives."""
    from .molecular_blocks import unique_pair_tiles

    keep = torch.is_grad_enabled()
    with recompute_grad():
        inputs = [p, x, q] + ([] if w is None else [w])
        if probes is not None:
            inputs.append(g)
        leaves = [v.view_as(v).requires_grad_(True) for v in inputs]
        pos, offsets, charges = leaves[:3]
        width = None if w is None else leaves[3]
        total = p.new_zeros(len(pos))
        for i, j in unique_pair_tiles(len(pos), layer.pair_chunk, pos.device):
            total = total + layer._pair_energy(i, j, pos[i] - pos[j], offsets, charges, width, False)
        if probes is None:
            first = torch.autograd.grad(total, leaves, g, create_graph=keep)
            return *first[:3], None if w is None else first[3], None
        first = torch.autograd.grad(total, leaves[1:-1], leaves[-1], create_graph=True)
        active = [v for v in probes if v is not None]
        second = torch.autograd.grad(first, leaves, active, create_graph=keep, allow_unused=True)
    return *second[:3], None if w is None else second[3], second[-1], None


class _SoftHessian(torch.autograd.Function):
    """Apply the symmetric Hessian of the summed soft potential at fixed sites."""

    @staticmethod
    def forward(ctx, p, x, q, layer, vx, vq):
        ctx.save_for_backward(p, x, q)
        ctx.layer = layer
        return _evaluate(p, x, q, None, layer.split, 2, None, vx, vq)[1:3]

    @staticmethod
    def backward(ctx, gx, gq):
        p, x, q = ctx.saved_tensors
        if requires_tensor_path(p, x, q, gx, gq):
            unit = q.new_ones(len(q))
            hvp = _higher(ctx.layer, p, x, q, None, unit, (gx, gq))[1:3]
        else:
            hvp = _SoftHessian.apply(p, x, q, ctx.layer, gx, gq)
        return None, None, None, None, *hvp


def _linearized(p, x, q, layer):
    # In the zero-centred quadratic spring correction, the value and first
    # derivative vanish. Only the first variation of the soft force survives
    # the second derivative. Freezing the Hessian avoids a third-order tape.
    vx = (p - p.detach())[:, None] + (x - x.detach())
    vq = q - q.detach()
    return _SoftHessian.apply(p.detach(), x.detach(), q.detach(), layer, vx, vq)[0][:, 1:]


_failed = set()


def evaluate(layer, mode, p, v, q, w=None):
    if (torch.version.cuda is None or torch.is_autocast_enabled() or p.dtype not in (torch.float32, torch.float64)
            or torch.are_deterministic_algorithms_enabled() or requires_tensor_path(p, v, q, w)
            or getattr(torch.autograd.forward_ad, "_current_level", 0) >= 0
            or p.ndim != 2 or p.shape[1] != 3 or len(p) < 2
            or v.ndim != 3 or v.shape[0] != len(p)
            or v.shape[1] not in (2, 4) or v.shape[2] != 3 or q.shape != (len(p), v.shape[1] + 1)
            or (w is not None and w.shape != (len(p),))
            or any(t is not None and (t.dtype != p.dtype or t.device != p.device or not t.is_contiguous())
                   for t in (p, q, w)) or v.dtype != p.dtype or v.device != p.device):
        return None
    key = (p.device, mode, v.shape[1], w is not None)
    if key in _failed:
        return None
    try:
        if mode == "field":
            if torch.is_grad_enabled() and any(t.requires_grad for t in (p, v, q)):
                return None
            cores = p.double()[:, None]
            points = torch.cat((cores, cores + v.double()), 1)
            return _evaluate(None, points, q, None, layer.split, -1)[1]
        offsets = torch.cat((torch.zeros_like(p[:, None]), v), 1)
        if mode == "linearized":
            return _linearized(p, offsets, q, layer)
        return _PairEnergy.apply(p, offsets, q, w, layer)
    except LAUNCH_ERRORS as exc:
        if not toolchain_unavailable(exc):
            raise
        _failed.add(key)
        return None
