"""Streaming first derivatives of nonperiodic Tauri electrostatics and TS–QDO.

Each program sums one atom's interactions with a stripe of partners. Pair
symmetry gives derivatives with respect to both endpoints without atomics.
Only the seven reduced quantities per atom/stripe are written to global memory.
"""

import math

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from ..mp.ops.triton_support import resolve_neg


@triton.jit
def _switch(r, on: tl.constexpr, off: tl.constexpr):
    t = tl.maximum(0.0, tl.minimum(1.0, (r - on) / (off - on)))
    a = tl.maximum(1.0 - t, 1.0e-12)
    b = tl.maximum(t, 1.0e-12)
    ea = tl.exp(-1.0 / a)
    eb = tl.exp(-1.0 / b)
    s = ea / (ea + eb)
    ds = (
        -ea
        * eb
        / ((ea + eb) * (ea + eb))
        * (1.0 / (a * a) + 1.0 / (b * b))
        / (off - on)
    )
    return s, ds


@triton.jit
def _pairs(
    P,
    Q,
    A,
    C,
    OUT,
    N,
    RC: tl.constexpr,
    VC: tl.constexpr,
    SLOPE: tl.constexpr,
    STRIPES: tl.constexpr,
    WIDTH: tl.constexpr,
):
    i, stripe = tl.program_id(0), tl.program_id(1)
    px, py, pz = tl.load(P + 3 * i), tl.load(P + 3 * i + 1), tl.load(P + 3 * i + 2)
    qa, aa, ca = tl.load(Q + i), tl.load(A + i), tl.load(C + i)
    energy = tl.full((WIDTH,), 0.0, tl.float64)
    gx = tl.full((WIDTH,), 0.0, tl.float64)
    gy = tl.full((WIDTH,), 0.0, tl.float64)
    gz = tl.full((WIDTH,), 0.0, tl.float64)
    gq = tl.full((WIDTH,), 0.0, tl.float64)
    ga = tl.full((WIDTH,), 0.0, tl.float64)
    gc = tl.full((WIDTH,), 0.0, tl.float64)
    for k in range(tl.cdiv(N, STRIPES * WIDTH)):
        j = (k * STRIPES + stripe) * WIDTH + tl.arange(0, WIDTH)
        live = j < N
        dx = px - tl.load(P + 3 * j, live, 0.0)
        dy = py - tl.load(P + 3 * j + 1, live, 0.0)
        dz = pz - tl.load(P + 3 * j + 2, live, 0.0)
        r2 = dx * dx + dy * dy + dz * dz
        # Decide membership before rounding distances to the charge dtype.
        cutoff2 = tl.full((), RC ** 2, r2.dtype)
        active = live & (i != j) & (r2 < cutoff2)
        r = tl.sqrt(tl.where(active, r2, 1.0)).to(Q.dtype.element_ty)
        qb, ab, cb = (
            tl.load(Q + j, live, 0.0),
            tl.load(A + j, live, 1.0),
            tl.load(C + j, live, 1.0),
        )
        s, ds = _switch(r, 0.45 * RC, RC)
        u = r * 0.25
        erf = tl.erf(u)
        phi = erf / r - VC - (1.0 - s) * SLOPE * (r - RC)
        dphi = (
            (0.28209479177387814 * r * tl.exp(-u * u) - erf) / (r * r)
            + ds * SLOPE * (r - RC)
            - (1.0 - s) * SLOPE
        )
        ke = 14.399645351950548
        coul = ke * qa * qb
        den = aa * aa * cb + ab * ab * ca
        mix = 2.0 * ca * cb * aa * ab / den
        dm_da = (2.0 * ca * cb * ab - mix * 2.0 * aa * cb) / den
        dm_dc = (2.0 * cb * aa * ab - mix * ab * ab) / den
        alpha = 0.5 * (aa + ab)
        root = tl.exp(tl.log(alpha) / 7.0)
        rv = (0.0072973525693 ** (-4.0 / 21.0)) * root
        sg = ((-0.00078893 * rv + 0.04125273) * rv + 0.24428889) * rv - 0.00433008
        ig = 2.0 * sg * sg
        # d(1/gamma) and d(p) with respect to the mixed polarizability.
        dig = (
            4.0
            * sg
            * ((-3.0 * 0.00078893 * rv + 2.0 * 0.04125273) * rv + 0.24428889)
            * rv
            / (7.0 * alpha)
        )
        p = 5.08 * root
        bohr = 0.5291772105638411
        R = r / bohr
        R2, p2 = R * R, p * p
        R6, p6 = R2 * R2 * R2, p2 * p2 * p2
        R8, p8 = R6 * R2, p6 * p2
        R10, p10 = R8 * R2, p8 * p2
        k6, k8, k10 = 1.0 / (R6 + p6), 1.0 / (R8 + p8), 1.0 / (R10 + p10)
        v6, v8, v10 = -mix * k6, -5.0 * ig * mix * k8, -30.625 * ig * ig * mix * k10
        v = v6 + v8 + v10
        dv_dr = -(6.0 * v6 * k6 * R6 + 8.0 * v8 * k8 * R8 + 10.0 * v10 * k10 * R10) / r
        dv_da = (
            -(6.0 * v6 * k6 * p6 + 8.0 * v8 * k8 * p8 + 10.0 * v10 * k10 * p10)
            / (7.0 * alpha)
            - mix * (5.0 * k8 + 61.25 * ig * k10) * dig
        )
        dv_dm = -k6 - 5.0 * ig * k8 - 30.625 * ig * ig * k10
        w, dw = _switch(r, RC - 2.0, RC)
        ha = 27.211386024367243
        dr = (coul * dphi + ha * (dv_dr * w + v * dw)) / r
        energy += tl.where(active, 0.5 * (coul * phi + ha * w * v), 0.0).to(tl.float64)
        gx += tl.where(active, dr * dx, 0.0).to(tl.float64)
        gy += tl.where(active, dr * dy, 0.0).to(tl.float64)
        gz += tl.where(active, dr * dz, 0.0).to(tl.float64)
        gq += tl.where(active, ke * qb * phi, 0.0).to(tl.float64)
        ga += tl.where(active, ha * w * (0.5 * dv_da + dv_dm * dm_da), 0.0).to(
            tl.float64
        )
        gc += tl.where(active, ha * w * dv_dm * dm_dc, 0.0).to(tl.float64)
    out = OUT + (i * STRIPES + stripe) * 7
    tl.store(out, tl.sum(energy, 0))
    tl.store(out + 1, tl.sum(gx, 0))
    tl.store(out + 2, tl.sum(gy, 0))
    tl.store(out + 3, tl.sum(gz, 0))
    tl.store(out + 4, tl.sum(gq, 0))
    tl.store(out + 5, tl.sum(ga, 0))
    tl.store(out + 6, tl.sum(gc, 0))


class TauriMolecularPairs(torch.autograd.Function):
    @staticmethod
    def forward(ctx, pos, q, a, c, rc):
        n = len(pos)
        width = 128
        stripes = min(8, triton.cdiv(n, width))
        work = torch.empty((n, stripes, 7), device=pos.device, dtype=torch.float64)
        vc = math.erf(rc / 4.0) / rc
        slope = (
            rc * 0.5 / math.sqrt(math.pi) * math.exp(-((rc / 4.0) ** 2))
            - math.erf(rc / 4.0)
        ) / rc**2
        _pairs[(n, stripes)](
            *resolve_neg(pos, q, a, c, contiguous=True),
            work,
            n,
            rc,
            vc,
            slope,
            stripes,
            width,
        )
        total = work.sum(1)
        ctx.save_for_backward(
            total[:, 1:4].to(pos),
            total[:, 4].to(q),
            total[:, 5].to(a),
            total[:, 6].to(c),
        )
        return total[:, 0].sum()

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        return *(v * grad for v in ctx.saved_tensors), None
