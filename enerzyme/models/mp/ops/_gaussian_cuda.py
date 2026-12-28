"""Gaussian overlap and pairwise 3x3 solves on a directed graph.

Adapted from KurbanIntelligenceLab/TUCIP 2a088b80 (MIT, see mp/NOTICE).
These kernels compute one force derivative with frozen parameters.
"""

import torch
from torch.autograd.function import once_differentiable
import triton
import triton.language as tl

from ._csr_cuda import reduce_rows
from .triton_support import resolve_neg


@triton.jit
def _inv3x3_tl(s00, s01, s02, s10, s11, s12, s20, s21, s22):
    # Cofactors C of S. A = C^T / max(det(S), 1e-8) is the inverse above the floor.
    c00 = s11 * s22 - s12 * s21
    c01 = s12 * s20 - s10 * s22
    c02 = s10 * s21 - s11 * s20
    c10 = s02 * s21 - s01 * s22
    c11 = s00 * s22 - s02 * s20
    c12 = s01 * s20 - s00 * s21
    c20 = s01 * s12 - s02 * s11
    c21 = s02 * s10 - s00 * s12
    c22 = s00 * s11 - s01 * s10
    det = s00 * c00 + s01 * c01 + s02 * c02
    det_safe = tl.maximum(det, 1e-8)
    inv_d = 1.0 / det_safe
    # A_{ij} = C_{ji} * inv_d
    a00 = c00 * inv_d
    a01 = c10 * inv_d
    a02 = c20 * inv_d
    a10 = c01 * inv_d
    a11 = c11 * inv_d
    a12 = c21 * inv_d
    a20 = c02 * inv_d
    a21 = c12 * inv_d
    a22 = c22 * inv_d
    return det_safe, det < 1e-8, a00, a01, a02, a10, a11, a12, a20, a21, a22


@triton.jit
def _cofactor_jvp_tl(s, u):
    # Row-wise cross product rule for the 3x3 cofactor matrix.
    a, b, c, d, e, f, g, h, i = s
    A, B, C, D, E, F, G, H, last = u
    return (
        E * i + e * last - F * h - f * H,
        F * g + f * G - D * i - d * last,
        D * h + d * H - E * g - e * G,
        C * h + c * H - B * i - b * last,
        A * i + a * last - C * g - c * G,
        B * g + b * G - A * h - a * H,
        B * f + b * F - C * e - c * E,
        C * d + c * D - A * f - a * F,
        A * e + a * E - B * d - b * D,
    )


@triton.jit
def _solve_matrix_grad_tl(s, a, p, q, d, gp, gl, gt, floored):
    # Above the floor: gl A^T + gt I - (A^T gp) p^T.
    # Below: the denominator and log determinant are constant, but the
    # adjugate is still quadratic. Differentiate it without dividing by det.
    dx, dy, dz = d
    gpx, gpy, gpz = gp
    h = _cofactor_jvp_tl(
        s, (dx * gpx, dx * gpy, dx * gpz, dy * gpx, dy * gpy, dy * gpz, dz * gpx, dz * gpy, dz * gpz)
    )
    out = ()
    for i in tl.static_range(3):
        for j in tl.static_range(3):
            diag = gt if i == j else 0.0
            exact = gl * a[3 * j + i] + diag - q[i] * p[j]
            out += (tl.where(floored, h[3 * i + j] * 1e8 + diag, exact),)
    return out


@triton.jit
def _edge_spd_overlap_fwd_kernel(
    Sig_ptr,
    d_ptr,
    u_ptr,
    src_ptr,
    dst_ptr,
    p_ptr,
    ldet_ptr,
    tr_ptr,
    stri_ptr,
    strj_ptr,
    em_ptr,
    iov_ptr,
    cov_ptr,
    E,
    HAS_OVERLAP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < E
    si = tl.load(src_ptr + offs, mask=m, other=0) * 9
    sj = tl.load(dst_ptr + offs, mask=m, other=0) * 9
    vb = offs * 3

    i00 = tl.load(Sig_ptr + si + 0, mask=m, other=1.0).to(tl.float32)
    i01 = tl.load(Sig_ptr + si + 1, mask=m, other=0.0).to(tl.float32)
    i02 = tl.load(Sig_ptr + si + 2, mask=m, other=0.0).to(tl.float32)
    i10 = tl.load(Sig_ptr + si + 3, mask=m, other=0.0).to(tl.float32)
    i11 = tl.load(Sig_ptr + si + 4, mask=m, other=1.0).to(tl.float32)
    i12 = tl.load(Sig_ptr + si + 5, mask=m, other=0.0).to(tl.float32)
    i20 = tl.load(Sig_ptr + si + 6, mask=m, other=0.0).to(tl.float32)
    i21 = tl.load(Sig_ptr + si + 7, mask=m, other=0.0).to(tl.float32)
    i22 = tl.load(Sig_ptr + si + 8, mask=m, other=1.0).to(tl.float32)

    j00 = tl.load(Sig_ptr + sj + 0, mask=m, other=1.0).to(tl.float32)
    j01 = tl.load(Sig_ptr + sj + 1, mask=m, other=0.0).to(tl.float32)
    j02 = tl.load(Sig_ptr + sj + 2, mask=m, other=0.0).to(tl.float32)
    j10 = tl.load(Sig_ptr + sj + 3, mask=m, other=0.0).to(tl.float32)
    j11 = tl.load(Sig_ptr + sj + 4, mask=m, other=1.0).to(tl.float32)
    j12 = tl.load(Sig_ptr + sj + 5, mask=m, other=0.0).to(tl.float32)
    j20 = tl.load(Sig_ptr + sj + 6, mask=m, other=0.0).to(tl.float32)
    j21 = tl.load(Sig_ptr + sj + 7, mask=m, other=0.0).to(tl.float32)
    j22 = tl.load(Sig_ptr + sj + 8, mask=m, other=1.0).to(tl.float32)

    dx = tl.load(d_ptr + vb + 0, mask=m, other=0.0).to(tl.float32)
    dy = tl.load(d_ptr + vb + 1, mask=m, other=0.0).to(tl.float32)
    dz = tl.load(d_ptr + vb + 2, mask=m, other=0.0).to(tl.float32)

    ux = tl.load(u_ptr + vb + 0, mask=m, other=0.0).to(tl.float32)
    uy = tl.load(u_ptr + vb + 1, mask=m, other=0.0).to(tl.float32)
    uz = tl.load(u_ptr + vb + 2, mask=m, other=0.0).to(tl.float32)

    s00 = i00 + j00
    s01 = i01 + j01
    s02 = i02 + j02
    s10 = i10 + j10
    s11 = i11 + j11
    s12 = i12 + j12
    s20 = i20 + j20
    s21 = i21 + j21
    s22 = i22 + j22

    det_s, _, a00, a01, a02, a10, a11, a12, a20, a21, a22 = _inv3x3_tl(
        s00, s01, s02, s10, s11, s12, s20, s21, s22
    )
    px = a00 * dx + a01 * dy + a02 * dz
    py = a10 * dx + a11 * dy + a12 * dz
    pz = a20 * dx + a21 * dy + a22 * dz
    ldet = tl.log(det_s)

    tl.store(p_ptr + vb + 0, px, mask=m)
    tl.store(p_ptr + vb + 1, py, mask=m)
    tl.store(p_ptr + vb + 2, pz, mask=m)
    tl.store(tr_ptr + offs, s00 + s11 + s22, mask=m)

    stri = (
        ux * (i00 * ux + i01 * uy + i02 * uz)
        + uy * (i10 * ux + i11 * uy + i12 * uz)
        + uz * (i20 * ux + i21 * uy + i22 * uz)
    )
    strj = (
        ux * (j00 * ux + j01 * uy + j02 * uz)
        + uy * (j10 * ux + j11 * uy + j12 * uz)
        + uz * (j20 * ux + j21 * uy + j22 * uz)
    )
    tl.store(stri_ptr + offs, stri, mask=m)
    tl.store(strj_ptr + offs, strj, mask=m)

    if HAS_OVERLAP:
        tl.store(ldet_ptr + offs, ldet, mask=m)
        mahal = dx * px + dy * py + dz * pz
        em = tl.exp(-0.5 * mahal)
        iov = em * tl.exp(-0.5 * ldet) * 0.06349363593424097
        cov = 0.1 * (
            i00 * j00
            + i01 * j01
            + i02 * j02
            + i10 * j10
            + i11 * j11
            + i12 * j12
            + i20 * j20
            + i21 * j21
            + i22 * j22
        )
        tl.store(em_ptr + offs, em, mask=m)
        tl.store(iov_ptr + offs, iov, mask=m)
        tl.store(cov_ptr + offs, cov, mask=m)


@triton.jit
def _edge_spd_overlap_bwd1_kernel(
    gp_ptr,
    gldet_ptr,
    gtr_ptr,
    gstri_ptr,
    gstrj_ptr,
    gem_ptr,
    giov_ptr,
    gcov_ptr,
    Sig_ptr,
    d_ptr,
    u_ptr,
    src_ptr,
    dst_ptr,
    dSi_ptr,
    dSj_ptr,
    dd_ptr,
    du_ptr,
    E,
    HAS_OVERLAP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < E
    si = tl.load(src_ptr + offs, mask=m, other=0) * 9
    sj = tl.load(dst_ptr + offs, mask=m, other=0) * 9
    vb = offs * 3
    eb = offs * 9

    i00 = tl.load(Sig_ptr + si + 0, mask=m, other=1.0).to(tl.float32)
    i01 = tl.load(Sig_ptr + si + 1, mask=m, other=0.0).to(tl.float32)
    i02 = tl.load(Sig_ptr + si + 2, mask=m, other=0.0).to(tl.float32)
    i10 = tl.load(Sig_ptr + si + 3, mask=m, other=0.0).to(tl.float32)
    i11 = tl.load(Sig_ptr + si + 4, mask=m, other=1.0).to(tl.float32)
    i12 = tl.load(Sig_ptr + si + 5, mask=m, other=0.0).to(tl.float32)
    i20 = tl.load(Sig_ptr + si + 6, mask=m, other=0.0).to(tl.float32)
    i21 = tl.load(Sig_ptr + si + 7, mask=m, other=0.0).to(tl.float32)
    i22 = tl.load(Sig_ptr + si + 8, mask=m, other=1.0).to(tl.float32)

    j00 = tl.load(Sig_ptr + sj + 0, mask=m, other=1.0).to(tl.float32)
    j01 = tl.load(Sig_ptr + sj + 1, mask=m, other=0.0).to(tl.float32)
    j02 = tl.load(Sig_ptr + sj + 2, mask=m, other=0.0).to(tl.float32)
    j10 = tl.load(Sig_ptr + sj + 3, mask=m, other=0.0).to(tl.float32)
    j11 = tl.load(Sig_ptr + sj + 4, mask=m, other=1.0).to(tl.float32)
    j12 = tl.load(Sig_ptr + sj + 5, mask=m, other=0.0).to(tl.float32)
    j20 = tl.load(Sig_ptr + sj + 6, mask=m, other=0.0).to(tl.float32)
    j21 = tl.load(Sig_ptr + sj + 7, mask=m, other=0.0).to(tl.float32)
    j22 = tl.load(Sig_ptr + sj + 8, mask=m, other=1.0).to(tl.float32)

    dx = tl.load(d_ptr + vb + 0, mask=m, other=0.0).to(tl.float32)
    dy = tl.load(d_ptr + vb + 1, mask=m, other=0.0).to(tl.float32)
    dz = tl.load(d_ptr + vb + 2, mask=m, other=0.0).to(tl.float32)
    ux = tl.load(u_ptr + vb + 0, mask=m, other=0.0).to(tl.float32)
    uy = tl.load(u_ptr + vb + 1, mask=m, other=0.0).to(tl.float32)
    uz = tl.load(u_ptr + vb + 2, mask=m, other=0.0).to(tl.float32)

    gpx = tl.load(gp_ptr + vb + 0, mask=m, other=0.0).to(tl.float32)
    gpy = tl.load(gp_ptr + vb + 1, mask=m, other=0.0).to(tl.float32)
    gpz = tl.load(gp_ptr + vb + 2, mask=m, other=0.0).to(tl.float32)
    gtr = tl.load(gtr_ptr + offs, mask=m, other=0.0).to(tl.float32)
    gstri = tl.load(gstri_ptr + offs, mask=m, other=0.0).to(tl.float32)
    gstrj = tl.load(gstrj_ptr + offs, mask=m, other=0.0).to(tl.float32)

    s00 = i00 + j00
    s01 = i01 + j01
    s02 = i02 + j02
    s10 = i10 + j10
    s11 = i11 + j11
    s12 = i12 + j12
    s20 = i20 + j20
    s21 = i21 + j21
    s22 = i22 + j22

    det_s, floored, a00, a01, a02, a10, a11, a12, a20, a21, a22 = _inv3x3_tl(
        s00, s01, s02, s10, s11, s12, s20, s21, s22
    )
    px = a00 * dx + a01 * dy + a02 * dz
    py = a10 * dx + a11 * dy + a12 * dz
    pz = a20 * dx + a21 * dy + a22 * dz

    if HAS_OVERLAP:
        gldet_in = tl.load(gldet_ptr + offs, mask=m, other=0.0).to(tl.float32)
        gem_in = tl.load(gem_ptr + offs, mask=m, other=0.0).to(tl.float32)
        giov = tl.load(giov_ptr + offs, mask=m, other=0.0).to(tl.float32)
        gcov = 0.1 * tl.load(gcov_ptr + offs, mask=m, other=0.0).to(tl.float32)
        ldet = tl.log(det_s)
        em = tl.exp(-0.5 * (dx * px + dy * py + dz * pz))
        c_det = tl.exp(-0.5 * ldet) * 0.06349363593424097
        iov = em * c_det
        gm = -0.5 * (gem_in + giov * c_det) * em
        gldet = gldet_in - 0.5 * giov * iov
        gpx = gpx + gm * dx
        gpy = gpy + gm * dy
        gpz = gpz + gm * dz
    else:
        gm = 0.0
        gldet = 0.0
        gcov = 0.0

    # q = A^T @ gp
    qx = a00 * gpx + a10 * gpy + a20 * gpz
    qy = a01 * gpx + a11 * gpy + a21 * gpz
    qz = a02 * gpx + a12 * gpy + a22 * gpz

    tl.store(dd_ptr + vb + 0, qx + gm * px, mask=m)
    tl.store(dd_ptr + vb + 1, qy + gm * py, mask=m)
    tl.store(dd_ptr + vb + 2, qz + gm * pz, mask=m)

    gs00, gs01, gs02, gs10, gs11, gs12, gs20, gs21, gs22 = _solve_matrix_grad_tl(
        (s00, s01, s02, s10, s11, s12, s20, s21, s22),
        (a00, a01, a02, a10, a11, a12, a20, a21, a22),
        (px, py, pz),
        (qx, qy, qz),
        (dx, dy, dz),
        (gpx, gpy, gpz),
        gldet,
        gtr,
        floored,
    )

    uu00 = ux * ux
    uu01 = ux * uy
    uu02 = ux * uz
    uu11 = uy * uy
    uu12 = uy * uz
    uu22 = uz * uz

    tl.store(dSi_ptr + eb + 0, gs00 + gstri * uu00 + gcov * j00, mask=m)
    tl.store(dSi_ptr + eb + 1, gs01 + gstri * uu01 + gcov * j01, mask=m)
    tl.store(dSi_ptr + eb + 2, gs02 + gstri * uu02 + gcov * j02, mask=m)
    tl.store(dSi_ptr + eb + 3, gs10 + gstri * uu01 + gcov * j10, mask=m)
    tl.store(dSi_ptr + eb + 4, gs11 + gstri * uu11 + gcov * j11, mask=m)
    tl.store(dSi_ptr + eb + 5, gs12 + gstri * uu12 + gcov * j12, mask=m)
    tl.store(dSi_ptr + eb + 6, gs20 + gstri * uu02 + gcov * j20, mask=m)
    tl.store(dSi_ptr + eb + 7, gs21 + gstri * uu12 + gcov * j21, mask=m)
    tl.store(dSi_ptr + eb + 8, gs22 + gstri * uu22 + gcov * j22, mask=m)

    tl.store(dSj_ptr + eb + 0, gs00 + gstrj * uu00 + gcov * i00, mask=m)
    tl.store(dSj_ptr + eb + 1, gs01 + gstrj * uu01 + gcov * i01, mask=m)
    tl.store(dSj_ptr + eb + 2, gs02 + gstrj * uu02 + gcov * i02, mask=m)
    tl.store(dSj_ptr + eb + 3, gs10 + gstrj * uu01 + gcov * i10, mask=m)
    tl.store(dSj_ptr + eb + 4, gs11 + gstrj * uu11 + gcov * i11, mask=m)
    tl.store(dSj_ptr + eb + 5, gs12 + gstrj * uu12 + gcov * i12, mask=m)
    tl.store(dSj_ptr + eb + 6, gs20 + gstrj * uu02 + gcov * i20, mask=m)
    tl.store(dSj_ptr + eb + 7, gs21 + gstrj * uu12 + gcov * i21, mask=m)
    tl.store(dSj_ptr + eb + 8, gs22 + gstrj * uu22 + gcov * i22, mask=m)

    dux = gstri * ((i00 + i00) * ux + (i01 + i10) * uy + (i02 + i20) * uz) + gstrj * (
        (j00 + j00) * ux + (j01 + j10) * uy + (j02 + j20) * uz
    )
    duy = gstri * ((i10 + i01) * ux + (i11 + i11) * uy + (i12 + i21) * uz) + gstrj * (
        (j10 + j01) * ux + (j11 + j11) * uy + (j12 + j21) * uz
    )
    duz = gstri * ((i20 + i02) * ux + (i21 + i12) * uy + (i22 + i22) * uz) + gstrj * (
        (j20 + j02) * ux + (j21 + j12) * uy + (j22 + j22) * uz
    )
    tl.store(du_ptr + vb + 0, dux, mask=m)
    tl.store(du_ptr + vb + 1, duy, mask=m)
    tl.store(du_ptr + vb + 2, duz, mask=m)


class GaussianPairs(torch.autograd.Function):
    @staticmethod
    def forward(ctx, shape, delta, unit, graph):
        n = len(graph.i)
        if shape.shape != (graph.size, 3, 3) or delta.shape != (n, 3) or unit.shape != delta.shape:
            raise ValueError("expected one 3x3 covariance per node and two 3D fields per edge")
        inputs = resolve_neg(shape, delta, unit, contiguous=True)
        ctx.save_for_backward(*inputs)
        ctx.graph = graph
        outputs = (shape.new_empty((n, 3)), *(shape.new_empty(n) for _ in range(7)))
        if n:
            _edge_spd_overlap_fwd_kernel[triton.cdiv(n, 128),](
                *inputs, graph.i, graph.j, *outputs, n, HAS_OVERLAP=True, BLOCK=128
            )
        return outputs

    @staticmethod
    @once_differentiable
    def backward(ctx, *grads):
        shape, delta, unit = resolve_neg(*ctx.saved_tensors, contiguous=True)
        graph = ctx.graph
        n = len(graph.i)
        left, right = (shape.new_empty((n, 9)) for _ in range(2))
        dd, du = torch.empty_like(delta), torch.empty_like(unit)
        if n:
            _edge_spd_overlap_bwd1_kernel[triton.cdiv(n, 128),](
                *resolve_neg(*grads, contiguous=True),
                shape,
                delta,
                unit,
                graph.i,
                graph.j,
                left,
                right,
                dd,
                du,
                n,
                HAS_OVERLAP=True,
                BLOCK=128,
            )
        ds = reduce_rows(left, graph) + reduce_rows(right, graph, True)
        return ds.view_as(shape), dd, du, None


@triton.jit
def _shells(
    moments,
    sa,
    sb,
    trace,
    r2,
    soft,
    tau2,
    features,
    dm,
    dp,
    dtr,
    dr2,
    ds,
    S: tl.constexpr,
    TILE: tl.constexpr,
    BWD: tl.constexpr,
):
    e = tl.program_id(0)
    c = tl.arange(0, TILE)
    mask = c < S
    src = moments + e * 5 * S + c
    di = tl.load(src, mask, 0.0)
    dj = tl.load(src + S, mask, 0.0)
    dij = tl.load(src + 2 * S, mask, 0.0)
    qi = tl.load(src + 3 * S, mask, 0.0)
    qj = tl.load(src + 4 * S, mask, 0.0)
    width = tl.load(tau2 + c, mask, 1.0)
    axial = 1.0 / (tl.load(sa + e) + tl.load(sb + e) + width)
    iso = 1.0 / (tl.load(trace + e) / 3 + width)
    length = tl.load(soft + e)
    d2 = tl.load(r2 + e)
    z = length * axial
    mono = tl.exp(-0.5 * d2 * axial) * tl.sqrt(axial) * iso
    polar = dij * iso - (di * z) * (dj * z)
    quad = 0.5 * (qi + qj) + qi * qj
    dst = features + e * 3 * S + c
    if BWD:
        ga = tl.load(dst, mask, 0.0)
        gb = tl.load(dst + S, mask, 0.0)
        gc = tl.load(dst + 2 * S, mask, 0.0)
        # Differentiate the log of the common monopole factor.
        common = mono * (ga + polar * gb + quad * gc)
        gp = gb * mono
        gq = gc * mono
        cols = dm + e * 5 * S + c
        tl.store(cols, -gp * dj * z * z, mask)
        tl.store(cols + S, -gp * di * z * z, mask)
        tl.store(cols + 2 * S, gp * iso, mask)
        tl.store(cols + 3 * S, gq * (0.5 + qj), mask)
        tl.store(cols + 4 * S, gq * (0.5 + qi), mask)
        gd = -2 * gp * di * dj * z * axial
        tl.store(ds + e, tl.sum(gd, axis=0))
        tl.store(dp + e, tl.sum(0.5 * common * (d2 * axial - 1) * axial - gd * z, axis=0))
        tl.store(dtr + e, tl.sum(-(common + gp * dij * iso) * iso / 3, axis=0))
        tl.store(dr2 + e, tl.sum(-0.5 * common * axial, axis=0))
    else:
        tl.store(dst, mono, mask)
        tl.store(dst + S, mono * polar, mask)
        tl.store(dst + 2 * S, mono * quad, mask)


class GaussianShells(torch.autograd.Function):
    """Expand three fields per shell for any fixed bank of Gaussian widths."""

    @staticmethod
    def forward(ctx, moments, sa, sb, trace, r2, soft, tau2):
        n = sa.numel()
        s = tau2.numel()
        if (
            not s
            or moments.shape != (n, 5 * s)
            or tau2.requires_grad
            or tau2.ndim != 1
            or any(x.shape != (n,) for x in (sa, sb, trace, r2, soft))
        ):
            raise ValueError("expected five moments per fixed Gaussian shell")
        fields = resolve_neg(moments, sa, sb, trace, r2, soft, tau2, contiguous=True)
        ctx.save_for_backward(*fields)
        ctx.opts = s, triton.next_power_of_2(s)
        out = moments.new_empty((n, 3 * s))
        if n:
            _shells[n,](*fields, out, None, None, None, None, None, *ctx.opts, False, num_warps=1)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        inputs = resolve_neg(*ctx.saved_tensors, contiguous=True)
        x, sa, *_ = inputs
        buffers = (torch.empty_like(x), *(torch.empty_like(sa) for _ in range(4)))
        if sa.numel():
            _shells[sa.numel(),](
                *inputs, grad.contiguous().resolve_neg(), *buffers, *ctx.opts, True, num_warps=1
            )
        dm, dp, dtr, dr2, ds = buffers
        return dm, dp, dp, dtr, dr2, ds, None
