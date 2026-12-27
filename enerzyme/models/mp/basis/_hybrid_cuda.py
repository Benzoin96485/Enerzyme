"""Soft 3D distances and exponential/sinc basis on directed pairs.

Adapted from KurbanIntelligenceLab/TUCIP 2a088b80 (MIT, see mp/NOTICE).
These kernels compute one force derivative with frozen parameters.
"""

import torch
from torch.autograd.function import once_differentiable
import triton
import triton.language as tl


from ..ops._csr_cuda import reduce_rows
from ..ops.triton_support import resolve_neg


@triton.jit
def _c3_cutoff_derivs_tl(x):
    inside = x < 1.0
    xc = tl.where(inside, x, 1.0)
    x2 = xc * xc
    x3 = x2 * xc
    x4 = x2 * x2
    omx = 1.0 - xc
    omx2 = omx * omx
    u_lo = 1.0 - x4 * (35.0 - xc * (84.0 - xc * (70.0 - 20.0 * xc)))
    u_hi = (omx2 * omx2) * (1.0 + xc * (4.0 + xc * (10.0 + 20.0 * xc)))
    u = tl.where(xc < 0.5, u_lo, u_hi)
    du = -140.0 * x3 * (omx2 * omx)
    d2u = -420.0 * x2 * omx2 * (1.0 - 2.0 * xc)
    return tl.where(inside, u, 0.0), tl.where(inside, du, 0.0), tl.where(inside, d2u, 0.0)


@triton.jit
def _safe_sinc_derivs_tl(z):
    PI: tl.constexpr = 3.141592653589793
    pz = PI * z
    s = pz * pz
    near_f = s < 1e-4
    near_d = s < 0.05
    p_safe = tl.where(near_d, 1.0, pz)
    p_safe_f = tl.where(near_f, 1.0, pz)
    sn_f = tl.sin(p_safe_f)
    sn = tl.sin(p_safe)
    cs = tl.cos(p_safe)
    inv_p = 1.0 / p_safe
    inv_p2 = inv_p * inv_p
    f_far = sn_f / p_safe_f
    fp_far = (p_safe * cs - sn) * inv_p2
    fpp_far = ((2.0 - p_safe * p_safe) * sn - 2.0 * p_safe * cs) * (inv_p2 * inv_p)
    s2 = s * s
    s3 = s2 * s
    f_near = 1.0 - s * (1.0 / 6.0) + s2 * (1.0 / 120.0) - s3 * (1.0 / 5040.0)
    fp_near = pz * (-(1.0 / 3.0) + s * (1.0 / 30.0) - s2 * (1.0 / 840.0) + s3 * (1.0 / 45360.0))
    fpp_near = -(1.0 / 3.0) + s * (1.0 / 10.0) - s2 * (1.0 / 168.0) + s3 * (1.0 / 6480.0)
    return (
        tl.where(near_f, f_near, f_far),
        PI * tl.where(near_d, fp_near, fp_far),
        (PI * PI) * tl.where(near_d, fpp_near, fpp_far),
    )


@triton.jit
def _edge_kinematics_rbf_fwd_kernel(
    mu_ptr,
    src_ptr,
    dst_ptr,
    r0_ptr,
    centers_ptr,
    betas_ptr,
    freqs_ptr,
    alpha,
    inv_deff_max,
    r0_const,
    dmu_ptr,
    dsq_ptr,
    dsoft_ptr,
    deff_ptr,
    usoft_ptr,
    unsq_ptr,
    rbf_ptr,
    env_ptr,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    e = tl.program_id(0)
    s = tl.load(src_ptr + e)
    d = tl.load(dst_ptr + e)
    dx = tl.load(mu_ptr + s * 3 + 0).to(tl.float32) - tl.load(mu_ptr + d * 3 + 0).to(tl.float32)
    dy = tl.load(mu_ptr + s * 3 + 1).to(tl.float32) - tl.load(mu_ptr + d * 3 + 1).to(tl.float32)
    dz = tl.load(mu_ptr + s * 3 + 2).to(tl.float32) - tl.load(mu_ptr + d * 3 + 2).to(tl.float32)
    dsq = dx * dx + dy * dy + dz * dz
    r0_e = tl.load(r0_ptr + e).to(tl.float32)
    dsoft = tl.sqrt(dsq + r0_e * r0_e)
    inv_dsoft = 1.0 / dsoft
    deff = dsoft - r0_e
    ux = dx * inv_dsoft
    uy = dy * inv_dsoft
    uz = dz * inv_dsoft
    unsq = ux * ux + uy * uy + uz * uz

    tl.store(dmu_ptr + e * 3 + 0, dx)
    tl.store(dmu_ptr + e * 3 + 1, dy)
    tl.store(dmu_ptr + e * 3 + 2, dz)
    tl.store(dsq_ptr + e, dsq)
    tl.store(dsoft_ptr + e, dsoft)
    tl.store(deff_ptr + e, deff)
    tl.store(usoft_ptr + e * 3 + 0, ux)
    tl.store(usoft_ptr + e * 3 + 1, uy)
    tl.store(usoft_ptr + e * 3 + 2, uz)
    tl.store(unsq_ptr + e, unsq)

    deff_rbf = tl.sqrt(dsq + r0_const * r0_const) - r0_const
    xv = deff_rbf * inv_deff_max
    ev, _, _ = _c3_cutoff_derivs_tl(xv)
    tl.store(env_ptr + e, ev)
    xi = tl.exp(-alpha * deff_rbf)
    offs = tl.arange(0, BLOCK_H)
    mh = offs < H
    c = tl.load(centers_ptr + offs, mask=mh, other=0.0).to(tl.float32)
    b = tl.load(betas_ptr + offs, mask=mh, other=0.0).to(tl.float32)
    f = tl.load(freqs_ptr + offs, mask=mh, other=0.0).to(tl.float32)
    u = xi - c
    phi = tl.exp(-b * (u * u))
    s0, _, _ = _safe_sinc_derivs_tl(xv * f)
    tl.store(rbf_ptr + e * (2 * H) + offs, ev * phi, mask=mh)
    tl.store(rbf_ptr + e * (2 * H) + H + offs, ev * s0, mask=mh)


@triton.jit
def _edge_kinematics_rbf_bwd_kernel(
    gdmu_ptr,
    gdsq_ptr,
    gdsoft_ptr,
    gdeff_ptr,
    gusoft_ptr,
    gunsq_ptr,
    grbf_ptr,
    genv_ptr,
    dmu_ptr,
    dsq_ptr,
    r0_ptr,
    centers_ptr,
    betas_ptr,
    freqs_ptr,
    alpha,
    inv_deff_max,
    r0_const,
    ddmu_out_ptr,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    e = tl.program_id(0)
    dx = tl.load(dmu_ptr + e * 3 + 0).to(tl.float32)
    dy = tl.load(dmu_ptr + e * 3 + 1).to(tl.float32)
    dz = tl.load(dmu_ptr + e * 3 + 2).to(tl.float32)
    dsq = tl.load(dsq_ptr + e).to(tl.float32)
    r0_e = tl.load(r0_ptr + e).to(tl.float32)
    dsoft = tl.sqrt(dsq + r0_e * r0_e)
    inv_dsoft = 1.0 / dsoft
    ux = dx * inv_dsoft
    uy = dy * inv_dsoft
    uz = dz * inv_dsoft

    dsoft_rbf = tl.sqrt(dsq + r0_const * r0_const)
    deff_rbf = dsoft_rbf - r0_const
    xv = deff_rbf * inv_deff_max
    ev, dev_dx, _ = _c3_cutoff_derivs_tl(xv)
    xi = tl.exp(-alpha * deff_rbf)

    offs = tl.arange(0, BLOCK_H)
    mh = offs < H
    c = tl.load(centers_ptr + offs, mask=mh, other=0.0).to(tl.float32)
    b = tl.load(betas_ptr + offs, mask=mh, other=0.0).to(tl.float32)
    f = tl.load(freqs_ptr + offs, mask=mh, other=0.0).to(tl.float32)
    gr0 = tl.load(grbf_ptr + e * (2 * H) + offs, mask=mh, other=0.0).to(tl.float32)
    gr1 = tl.load(grbf_ptr + e * (2 * H) + H + offs, mask=mh, other=0.0).to(tl.float32)

    u = xi - c
    phi = tl.exp(-b * (u * u))
    phi_u = -2.0 * b * u * phi
    s0, s1, _ = _safe_sinc_derivs_tl(xv * f)

    dxi = tl.sum(gr0 * ev * phi_u, axis=0)
    dxv = tl.sum(gr1 * ev * (f * s1), axis=0)
    denv = tl.load(genv_ptr + e).to(tl.float32) + tl.sum(gr0 * phi + gr1 * s0, axis=0)
    ddeff_rbf = dxi * (-alpha * xi) + (dxv + denv * dev_dx) * inv_deff_max
    g_dsq_rbf = ddeff_rbf * (0.5 / dsoft_rbf)

    gunsq = tl.load(gunsq_ptr + e).to(tl.float32)
    gux = tl.load(gusoft_ptr + e * 3 + 0).to(tl.float32) + 2.0 * gunsq * ux
    guy = tl.load(gusoft_ptr + e * 3 + 1).to(tl.float32) + 2.0 * gunsq * uy
    guz = tl.load(gusoft_ptr + e * 3 + 2).to(tl.float32) + 2.0 * gunsq * uz

    d_inv_ds = dx * gux + dy * guy + dz * guz
    gdsoft_tot = (
        tl.load(gdsoft_ptr + e).to(tl.float32)
        + tl.load(gdeff_ptr + e).to(tl.float32)
        - d_inv_ds * (inv_dsoft * inv_dsoft)
    )
    gdsq_tot = tl.load(gdsq_ptr + e).to(tl.float32) + g_dsq_rbf + gdsoft_tot * (0.5 * inv_dsoft)

    c2 = 2.0 * gdsq_tot
    tl.store(ddmu_out_ptr + e * 3 + 0, tl.load(gdmu_ptr + e * 3 + 0).to(tl.float32) + gux * inv_dsoft + c2 * dx)
    tl.store(ddmu_out_ptr + e * 3 + 1, tl.load(gdmu_ptr + e * 3 + 1).to(tl.float32) + guy * inv_dsoft + c2 * dy)
    tl.store(ddmu_out_ptr + e * 3 + 2, tl.load(gdmu_ptr + e * 3 + 2).to(tl.float32) + guz * inv_dsoft + c2 * dz)


class HybridPairs(torch.autograd.Function):
    @staticmethod
    def forward(ctx, mu, graph, radii, basis):
        n = len(graph.i)
        if radii.requires_grad or radii.numel() != n or mu.shape != (graph.size, 3):
            raise ValueError("expected one fixed softening radius per edge and 3D positions")
        alpha, centers, betas, freqs, inv_max, radius = basis
        h = centers.numel()
        mu, radii, centers, betas, freqs = resolve_neg(mu, radii, centers, betas, freqs, contiguous=True)
        args = h, triton.next_power_of_2(h)
        delta = mu.new_empty((n, 3))
        unit = torch.empty_like(delta)
        r2, soft, dist, norm, env = (mu.new_empty(n) for _ in range(5))
        radial = mu.new_empty((n, 2 * h))
        outputs = delta, r2, soft, dist, unit, norm, radial, env
        if n:
            _edge_kinematics_rbf_fwd_kernel[n,](
                mu,
                graph.i,
                graph.j,
                radii,
                centers,
                betas,
                freqs,
                alpha,
                inv_max,
                radius,
                *outputs,
                *args,
                num_warps=1,
            )
        ctx.save_for_backward(delta, r2, radii)
        ctx.graph = graph
        ctx.parameters = centers, betas, freqs, alpha, inv_max, radius
        ctx.args = args
        return outputs

    @staticmethod
    @once_differentiable
    def backward(ctx, *grads):
        delta, r2, radii = ctx.saved_tensors
        g = ctx.graph
        dd = delta.new_empty(delta.shape)
        if r2.numel():
            _edge_kinematics_rbf_bwd_kernel[len(r2),](
                *resolve_neg(*grads, delta, r2, radii, contiguous=True), *ctx.parameters, dd, *ctx.args, num_warps=1
            )
        return reduce_rows(dd, g) - reduce_rows(dd, g, True), None, None, None
