"""Weighted sums of Cartesian vector and quadrupole bases.

Adapted from KurbanIntelligenceLab/TUCIP 2a088b80 (MIT, see mp/NOTICE).
These kernels compute one force derivative with frozen parameters.
"""

import torch
from torch.autograd.function import once_differentiable
import triton
import triton.language as tl

from .cartesian_messages import _frozen_vjp, _harmonic, _quadrupole_sum
from .csr import FrozenCSR
from .sites import SitePairs
from .triton_support import resolve_neg


@triton.jit
def _l1_5basis_fwd_kernel(
    u_ptr,
    p_ptr,
    vn_ptr,
    svn0,
    svn1,
    svn2,
    qju_ptr,
    b_ptr,
    fv_ptr,
    src_row_ptr,
    dst_idx_ptr,
    out_ptr,
    EV: tl.constexpr,
    EQ: tl.constexpr,
    DB: tl.constexpr,
    C_TOT: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid_m = tl.program_id(0)
    k = tl.program_id(1)
    offs = tl.arange(0, BLOCK_C)
    mc = offs < C_TOT

    m0 = offs < EV
    m1 = (offs >= EV) & (offs < 2 * EV)
    m2 = (offs >= 2 * EV) & (offs < 3 * EV)
    m3 = (offs >= 3 * EV) & (offs < (3 * EV + EQ))
    m4 = (offs >= (3 * EV + EQ)) & (offs < 4 * EV)
    m5 = (offs >= 4 * EV) & mc

    c_vn = tl.minimum(tl.maximum(offs - 2 * EV, 0), EV - 1)
    c_q = tl.where(
        m3,
        tl.minimum(tl.maximum(offs - 3 * EV, 0), EQ - 1),
        tl.minimum(tl.maximum(offs - (3 * EV + EQ), 0), EQ - 1),
    )
    c_b = tl.minimum(tl.maximum(offs - 4 * EV, 0), DB - 1)

    start = tl.load(src_row_ptr + pid_m)
    end = tl.load(src_row_ptr + pid_m + 1)
    acc = tl.zeros([BLOCK_C], dtype=tl.float32)

    for e in range(start, end):
        d = tl.load(dst_idx_ptr + e)
        fv = tl.load(fv_ptr + e * C_TOT + offs, mask=mc, other=0.0).to(tl.float32)
        uk = tl.load(u_ptr + e * 3 + k).to(tl.float32)
        pk = tl.load(p_ptr + e * 3 + k).to(tl.float32)
        vn_val = tl.load(vn_ptr + d * svn0 + k * svn1 + c_vn * svn2, mask=m2, other=0.0).to(tl.float32)
        q_val = tl.load(qju_ptr + (e * 3 + k) * EQ + c_q, mask=(m3 | m4), other=0.0).to(tl.float32)
        b_val = tl.load(b_ptr + (e * 3 + k) * DB + c_b, mask=m5, other=0.0).to(tl.float32)
        basis = tl.where(m0, uk, tl.where(m1, pk, tl.where(m2, vn_val, tl.where(m3 | m4, q_val, b_val))))
        acc += basis * fv

    tl.store(out_ptr + (pid_m * 3 + k) * C_TOT + offs, acc, mask=mc)


@triton.jit
def _l1_5basis_bwd_edge_kernel(
    g_ptr,
    u_ptr,
    p_ptr,
    vn_ptr,
    svn0,
    svn1,
    svn2,
    qju_ptr,
    b_ptr,
    fv_ptr,
    src_idx_ptr,
    dst_idx_ptr,
    du_ptr,
    dp_ptr,
    dqj_ptr,
    db_ptr,
    dfv_ptr,
    EV: tl.constexpr,
    EQ: tl.constexpr,
    REM: tl.constexpr,
    DB: tl.constexpr,
    C_TOT: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    e = tl.program_id(0)
    offs = tl.arange(0, BLOCK_C)
    mc = offs < C_TOT
    s = tl.load(src_idx_ptr + e)
    d = tl.load(dst_idx_ptr + e)
    fv = tl.load(fv_ptr + e * C_TOT + offs, mask=mc, other=0.0).to(tl.float32)

    m0 = offs < EV
    m1 = (offs >= EV) & (offs < 2 * EV)
    m2 = (offs >= 2 * EV) & (offs < 3 * EV)
    m3 = (offs >= 3 * EV) & (offs < (3 * EV + EQ))
    m4 = (offs >= (3 * EV + EQ)) & (offs < 4 * EV)
    m5 = (offs >= 4 * EV) & mc

    c_vn = tl.minimum(tl.maximum(offs - 2 * EV, 0), EV - 1)
    c_q = tl.where(
        m3,
        tl.minimum(tl.maximum(offs - 3 * EV, 0), EQ - 1),
        tl.minimum(tl.maximum(offs - (3 * EV + EQ), 0), EQ - 1),
    )
    c_b = tl.minimum(tl.maximum(offs - 4 * EV, 0), DB - 1)

    offs_eq = tl.arange(0, BLOCK_C)
    meq = offs_eq < EQ
    mrem = offs_eq < REM
    mdb = offs_eq < DB

    dfv_acc = tl.zeros([BLOCK_C], dtype=tl.float32)
    for k in tl.static_range(0, 3):
        gv = tl.load(g_ptr + (s * 3 + k) * C_TOT + offs, mask=mc, other=0.0).to(tl.float32)
        gf = gv * fv
        tl.store(du_ptr + e * 3 + k, tl.sum(tl.where(m0, gf, 0.0), axis=0))
        tl.store(dp_ptr + e * 3 + k, tl.sum(tl.where(m1, gf, 0.0), axis=0))

        # qj_u grad: main EQ slice + optional REM tail slice
        gq_main = tl.load(g_ptr + (s * 3 + k) * C_TOT + 3 * EV + offs_eq, mask=meq, other=0.0).to(
            tl.float32
        ) * tl.load(fv_ptr + e * C_TOT + 3 * EV + offs_eq, mask=meq, other=0.0).to(tl.float32)
        if REM > 0:
            gq_tail = tl.load(g_ptr + (s * 3 + k) * C_TOT + 3 * EV + EQ + offs_eq, mask=mrem, other=0.0).to(
                tl.float32
            ) * tl.load(fv_ptr + e * C_TOT + 3 * EV + EQ + offs_eq, mask=mrem, other=0.0).to(tl.float32)
            gq_tot = gq_main + tl.where(mrem, gq_tail, 0.0)
        else:
            gq_tot = gq_main
        tl.store(dqj_ptr + (e * 3 + k) * EQ + offs_eq, gq_tot, mask=meq)

        gb_v = tl.load(g_ptr + (s * 3 + k) * C_TOT + 4 * EV + offs_eq, mask=mdb, other=0.0).to(
            tl.float32
        ) * tl.load(fv_ptr + e * C_TOT + 4 * EV + offs_eq, mask=mdb, other=0.0).to(tl.float32)
        tl.store(db_ptr + (e * 3 + k) * DB + offs_eq, gb_v, mask=mdb)

        uk = tl.load(u_ptr + e * 3 + k).to(tl.float32)
        pk = tl.load(p_ptr + e * 3 + k).to(tl.float32)
        vn_val = tl.load(vn_ptr + d * svn0 + k * svn1 + c_vn * svn2, mask=m2, other=0.0).to(tl.float32)
        q_val = tl.load(qju_ptr + (e * 3 + k) * EQ + c_q, mask=(m3 | m4), other=0.0).to(tl.float32)
        b_val = tl.load(b_ptr + (e * 3 + k) * DB + c_b, mask=m5, other=0.0).to(tl.float32)
        basis = tl.where(m0, uk, tl.where(m1, pk, tl.where(m2, vn_val, tl.where(m3 | m4, q_val, b_val))))
        dfv_acc += gv * basis

    tl.store(dfv_ptr + e * C_TOT + offs, dfv_acc, mask=mc)


@triton.jit
def _l1_5basis_bwd_dvn_kernel(
    g_ptr,
    fv_ptr,
    src_idx_ptr,
    dst_row_ptr,
    dst_perm_ptr,
    dvn_ptr,
    EV: tl.constexpr,
    C_TOT: tl.constexpr,
    BLOCK_EV: tl.constexpr,
):
    j = tl.program_id(0)
    k = tl.program_id(1)
    offs = tl.arange(0, BLOCK_EV)
    m = offs < EV
    start = tl.load(dst_row_ptr + j)
    end = tl.load(dst_row_ptr + j + 1)
    acc = tl.zeros([BLOCK_EV], dtype=tl.float32)
    c_off = 2 * EV + offs
    for p in range(start, end):
        e = tl.load(dst_perm_ptr + p)
        s = tl.load(src_idx_ptr + e)
        gv = tl.load(g_ptr + (s * 3 + k) * C_TOT + c_off, mask=m, other=0.0).to(tl.float32)
        fv = tl.load(fv_ptr + e * C_TOT + c_off, mask=m, other=0.0).to(tl.float32)
        acc += gv * fv
    tl.store(dvn_ptr + (j * 3 + k) * EV + offs, acc, mask=m)


class VectorSum(torch.autograd.Function):
    @staticmethod
    def forward(ctx, u_soft, prec_d, vn_small, qj_u, B_next, fv_scaled, graph: FrozenCSR):
        Ev, Eq, Db = vn_small.shape[-1], qj_u.shape[-1], B_next.shape[-1]
        n = len(graph.i)
        if (
            not 0 < Eq <= Ev <= 2 * Eq
            or Db <= 0
            or vn_small.shape != (graph.size, 3, Ev)
            or qj_u.shape != (n, 3, Eq)
            or B_next.shape != (n, 3, Db)
            or u_soft.shape != (n, 3)
            or prec_d.shape != (n, 3)
            or fv_scaled.shape != (n, 4 * Ev + Db)
        ):
            raise ValueError("incompatible vector basis shapes")
        ctx.save_for_backward(u_soft, prec_d, vn_small, qj_u, B_next, fv_scaled)
        ctx.graph = graph
        ctx.dims = (Ev, Eq, Db)
        M = graph.size
        E = u_soft.size(0)
        C_TOT = 4 * Ev + Db
        if E == 0 or M == 0:
            return torch.zeros((M, 3, C_TOT), device=u_soft.device, dtype=u_soft.dtype)
        out = torch.empty((M, 3, C_TOT), device=u_soft.device, dtype=u_soft.dtype)
        vn_small = vn_small.resolve_neg()
        _l1_5basis_fwd_kernel[(M, 3)](
            u_soft.contiguous().resolve_neg(),
            prec_d.contiguous().resolve_neg(),
            vn_small,
            vn_small.stride(0),
            vn_small.stride(1),
            vn_small.stride(2),
            qj_u.contiguous().resolve_neg(),
            B_next.contiguous().resolve_neg(),
            fv_scaled.contiguous().resolve_neg(),
            graph.offsets,
            graph.j,
            out,
            EV=Ev,
            EQ=Eq,
            DB=Db,
            C_TOT=C_TOT,
            BLOCK_C=triton.next_power_of_2(C_TOT),
        )
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        u_soft, prec_d, vn_small, qj_u, B_next, fv_scaled = resolve_neg(*ctx.saved_tensors)
        graph = ctx.graph
        Ev, Eq, Db = ctx.dims
        M = graph.size
        E = u_soft.size(0)
        C_TOT = 4 * Ev + Db
        if E == 0 or M == 0:
            return (
                torch.zeros_like(u_soft),
                torch.zeros_like(prec_d),
                torch.zeros_like(vn_small),
                torch.zeros_like(qj_u),
                torch.zeros_like(B_next),
                torch.zeros_like(fv_scaled),
                None,
            )
        g_c = grad_out.contiguous().resolve_neg()
        fv_c = fv_scaled.contiguous()
        du = torch.empty_like(u_soft, memory_format=torch.contiguous_format)
        dp = torch.empty_like(prec_d, memory_format=torch.contiguous_format)
        dqj = torch.empty_like(qj_u, memory_format=torch.contiguous_format)
        db = torch.empty_like(B_next, memory_format=torch.contiguous_format)
        dfv = torch.empty_like(fv_c)
        dvn = torch.empty_like(vn_small, memory_format=torch.contiguous_format)
        _l1_5basis_bwd_edge_kernel[(E,)](
            g_c,
            u_soft.contiguous(),
            prec_d.contiguous(),
            vn_small,
            vn_small.stride(0),
            vn_small.stride(1),
            vn_small.stride(2),
            qj_u.contiguous(),
            B_next.contiguous(),
            fv_c,
            graph.i,
            graph.j,
            du,
            dp,
            dqj,
            db,
            dfv,
            EV=Ev,
            EQ=Eq,
            REM=(Ev - Eq),
            DB=Db,
            C_TOT=C_TOT,
            BLOCK_C=triton.next_power_of_2(C_TOT),
        )
        _l1_5basis_bwd_dvn_kernel[(M, 3)](
            g_c,
            fv_c,
            graph.i,
            graph.reverse_offsets,
            graph.reverse_perm,
            dvn,
            EV=Ev,
            C_TOT=C_TOT,
            BLOCK_EV=triton.next_power_of_2(Ev),
        )
        return du, dp, dvn, dqj, db, dfv, None


# Four quadrupole banks. Work on separate node fields so this operation
# is independent of where the producer stores each irrep in a projection.
@triton.jit
def _quad_sum(
    u,
    q,
    v,
    b,
    gates,
    row_ptr,
    sender,
    result,
    Q: tl.constexpr,
    B: tl.constexpr,
    WIDTH: tl.constexpr,
    TILE: tl.constexpr,
):
    i = tl.program_id(0)
    c = tl.arange(0, TILE)
    valid = c < WIDTH
    harmonic = c < Q
    moment = (c >= Q) & (c < 2 * Q)
    node = (c >= 2 * Q) & (c < 3 * Q)
    edge = (c >= 3 * Q) & valid
    start = tl.load(row_ptr + i)
    stop = tl.load(row_ptr + i + 1)
    acc = ()
    for k in tl.static_range(9):
        acc += (tl.zeros((TILE,), tl.float32),)
    for e in range(start, stop):
        j = tl.load(sender + e)
        scale = tl.load(gates + e * WIDTH + c, valid, 0.0)
        ray = ()
        vec = ()
        for k in tl.static_range(3):
            r = tl.load(u + e * 3 + k)
            ray += (r,)
            w = tl.load(v + (j * 3 + k) * Q + c - 2 * Q, node, 0.0) + tl.load(
                b + (e * 3 + k) * B + c - 3 * Q, edge, 0.0
            )
            vec += (tl.where(harmonic, r, w),)
        updated = ()
        for k in tl.static_range(9):
            field = tl.load(q + (j * 9 + k) * Q + c - Q, moment, 0.0)
            updated += (acc[k] + scale * (field + vec[k // 3] * ray[k % 3]),)
        acc = updated
    trace = (acc[0] + acc[4] + acc[8]) / 3
    for k in tl.static_range(9):
        sym = (acc[k] + acc[k % 3 * 3 + k // 3]) * 0.5
        st = sym - trace if k % 4 == 0 else sym
        tl.store(result + (i * 9 + k) * WIDTH + c, tl.where(moment, acc[k], st), valid)


@triton.jit
def _quad_grad(
    grad,
    u,
    q,
    v,
    b,
    gates,
    receiver,
    sender,
    du,
    dq,
    dv,
    db,
    dg,
    Q: tl.constexpr,
    B: tl.constexpr,
    WIDTH: tl.constexpr,
    TILE: tl.constexpr,
):
    e = tl.program_id(0)
    i = tl.load(receiver + e)
    j = tl.load(sender + e)
    c = tl.arange(0, TILE)
    valid = c < WIDTH
    harmonic = c < Q
    moment = (c >= Q) & (c < 2 * Q)
    node = (c >= 2 * Q) & (c < 3 * Q)
    edge = (c >= 3 * Q) & valid
    scale = tl.load(gates + e * WIDTH + c, valid, 0.0)
    ray = ()
    vec = ()
    for k in tl.static_range(3):
        r = tl.load(u + e * 3 + k)
        ray += (r,)
        w = tl.load(v + (j * 3 + k) * Q + c - 2 * Q, node, 0.0) + tl.load(
            b + (e * 3 + k) * B + c - 3 * Q, edge, 0.0
        )
        vec += (tl.where(harmonic, r, w),)
    g = ()
    for k in tl.static_range(9):
        g += (tl.load(grad + (i * 9 + k) * WIDTH + c, valid, 0.0),)
    trace = (g[0] + g[4] + g[8]) / 3
    local = ()
    coeff = tl.zeros((TILE,), tl.float32)
    for k in tl.static_range(9):
        sym = (g[k] + g[k % 3 * 3 + k // 3]) * 0.5
        st = sym - trace if k % 4 == 0 else sym
        w = tl.where(moment, g[k], st)
        idx = (j * 9 + k) * Q + c - Q
        field = tl.load(q + idx, moment, 0.0)
        coeff += w * (field + vec[k // 3] * ray[k % 3])
        tl.atomic_add(dq + idx, w * scale, mask=moment)
        local += (w * scale,)
    tl.store(dg + e * WIDTH + c, coeff, valid)
    for k in tl.static_range(3):
        dvec = tl.zeros((TILE,), tl.float32)
        dray = tl.zeros((TILE,), tl.float32)
        for a in tl.static_range(3):
            dvec += local[3 * k + a] * ray[a]
            dray += local[3 * a + k] * vec[a]
        tl.atomic_add(dv + (j * 3 + k) * Q + c - 2 * Q, dvec, mask=node)
        tl.store(db + (e * 3 + k) * B + c - 3 * Q, dvec, edge)
        tl.store(du + e * 3 + k, tl.sum(dray + tl.where(harmonic, dvec, 0.0), axis=0))


class QuadrupoleSum(torch.autograd.Function):
    """Reduce ST(u⊗u), Q_j, ST(v_j⊗u), ST(b_ij⊗u) under independent filters."""

    @staticmethod
    def forward(ctx, u, q, v, b, gates, graph):
        eq, db = q.size(-1), b.size(-1)
        width = 3 * eq + db
        n = len(graph.i)
        if (
            eq < 1
            or db < 1
            or u.shape != (n, 3)
            or q.shape != (graph.size, 3, 3, eq)
            or v.shape != (graph.size, 3, eq)
            or b.shape != (n, 3, db)
            or gates.shape != (n, width)
        ):
            raise ValueError("incompatible quadrupole basis shapes")
        fields = resolve_neg(u, q, v, b, gates, contiguous=True)
        ctx.save_for_backward(*fields)
        ctx.graph = graph
        ctx.opts = eq, db, width, triton.next_power_of_2(width)
        result = u.new_empty((graph.size, 3, 3, width))
        if graph.size:
            _quad_sum[graph.size,](*fields, graph.offsets, graph.j, result, *ctx.opts, num_warps=2)
        return result

    @staticmethod
    @once_differentiable
    def backward(ctx, dy):
        g = ctx.graph
        if torch.are_deterministic_algorithms_enabled():
            pairs = SitePairs(g.i, g.j, g.size)

            def quadrupoles(u, q, v, b, gates):
                return (_quadrupole_sum(pairs, gates, u.unsqueeze(-1), pairs.right(v), b,
                                        _harmonic(u), pairs.right(q)),)

            return *_frozen_vjp(ctx, quadrupoles, (dy,)), None
        u, q, v, b, gates = resolve_neg(*ctx.saved_tensors, contiguous=True)
        gradients = (
            torch.empty_like(u),
            torch.zeros_like(q),
            torch.zeros_like(v),
            torch.empty_like(b),
            torch.empty_like(gates),
        )
        if len(g.i):
            _quad_grad[len(g.i),](
                dy.contiguous().resolve_neg(), u, q, v, b, gates, g.i, g.j, *gradients, *ctx.opts, num_warps=2
            )
        return *gradients, None
