"""Receiver- and sender-CSR operations for fixed edge lists.

Adapted from KurbanIntelligenceLab/TUCIP 2a088b80 (MIT, see mp/NOTICE).
These kernels compute one force derivative with frozen parameters.
"""

import torch
from torch.autograd.function import once_differentiable
import triton
import triton.language as tl

from .triton_support import resolve_neg, row_input

# A tuple of live tensors in a JIT helper needs tuple support in the
# device language. Older frontends can silently take only its first item.
DEVICE_TUPLES = hasattr(tl, "tuple")


@triton.jit
def _segment_sum(
    val_ptr, row_ptr, perm_ptr, out_ptr, D: tl.constexpr, stride_ve, stride_om, BLOCK_D: tl.constexpr
):
    pid_m = tl.program_id(0)
    offs_d = tl.program_id(1) * BLOCK_D + tl.arange(0, BLOCK_D)
    mask_d = offs_d < D
    start = tl.load(row_ptr + pid_m)
    end = tl.load(row_ptr + pid_m + 1)
    acc = tl.zeros([BLOCK_D], dtype=tl.float32)
    for k in range(start, end):
        e = tl.load(perm_ptr + k) if perm_ptr is not None else k
        acc += tl.load(val_ptr + e * stride_ve + offs_d, mask=mask_d, other=0.0).to(tl.float32)
    tl.store(out_ptr + pid_m * stride_om + offs_d, acc, mask=mask_d)


@triton.jit
def _edge_node_swiglu_fwd_kernel(
    eg_ptr,
    seg0,
    ev_ptr,
    sev0,
    ngs_ptr,
    sngs0,
    ngd_ptr,
    sngd0,
    nvs_ptr,
    snvs0,
    nvd_ptr,
    snvd0,
    src_ptr,
    dst_ptr,
    y_ptr,
    D: tl.constexpr,
    HAS_NVS: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    e = tl.program_id(0)
    offs_d = tl.program_id(1) * BLOCK_D + tl.arange(0, BLOCK_D)
    mask_d = offs_d < D
    s = tl.load(src_ptr + e)
    d = tl.load(dst_ptr + e)
    eg = tl.load(eg_ptr + e * seg0 + offs_d, mask=mask_d, other=0.0).to(tl.float32)
    ev = tl.load(ev_ptr + e * sev0 + offs_d, mask=mask_d, other=0.0).to(tl.float32)
    ngs = tl.load(ngs_ptr + s * sngs0 + offs_d, mask=mask_d, other=0.0).to(tl.float32)
    ngd = tl.load(ngd_ptr + d * sngd0 + offs_d, mask=mask_d, other=0.0).to(tl.float32)
    nvd = tl.load(nvd_ptr + d * snvd0 + offs_d, mask=mask_d, other=0.0).to(tl.float32)
    g = eg + ngs + ngd
    if HAS_NVS:
        v = ev + tl.load(nvs_ptr + s * snvs0 + offs_d, mask=mask_d, other=0.0).to(tl.float32) + nvd
    else:
        v = ev + nvd
    sig = tl.sigmoid(g)
    tl.store(y_ptr + e * D + offs_d, (g * sig) * v, mask=mask_d)


@triton.jit
def _edge_node_swiglu_bwd1_edge_kernel(
    dy_ptr,
    sdy0,
    eg_ptr,
    seg0,
    ev_ptr,
    sev0,
    ngs_ptr,
    sngs0,
    ngd_ptr,
    sngd0,
    nvs_ptr,
    snvs0,
    nvd_ptr,
    snvd0,
    src_ptr,
    dst_ptr,
    dg_ptr,
    dv_ptr,
    D: tl.constexpr,
    HAS_NVS: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    e = tl.program_id(0)
    offs_d = tl.program_id(1) * BLOCK_D + tl.arange(0, BLOCK_D)
    mask_d = offs_d < D
    s = tl.load(src_ptr + e)
    d = tl.load(dst_ptr + e)
    dy = tl.load(dy_ptr + e * sdy0 + offs_d, mask=mask_d, other=0.0).to(tl.float32)
    eg = tl.load(eg_ptr + e * seg0 + offs_d, mask=mask_d, other=0.0).to(tl.float32)
    ev = tl.load(ev_ptr + e * sev0 + offs_d, mask=mask_d, other=0.0).to(tl.float32)
    ngs = tl.load(ngs_ptr + s * sngs0 + offs_d, mask=mask_d, other=0.0).to(tl.float32)
    ngd = tl.load(ngd_ptr + d * sngd0 + offs_d, mask=mask_d, other=0.0).to(tl.float32)
    nvd = tl.load(nvd_ptr + d * snvd0 + offs_d, mask=mask_d, other=0.0).to(tl.float32)
    g = eg + ngs + ngd
    if HAS_NVS:
        v = ev + tl.load(nvs_ptr + s * snvs0 + offs_d, mask=mask_d, other=0.0).to(tl.float32) + nvd
    else:
        v = ev + nvd
    sig = tl.sigmoid(g)
    silu = g * sig
    dsilu = sig * (1.0 + g * (1.0 - sig))
    tl.store(dg_ptr + e * D + offs_d, dy * v * dsilu, mask=mask_d)
    tl.store(dv_ptr + e * D + offs_d, dy * silu, mask=mask_d)


@triton.jit
def _rms_norm_fwd_kernel(
    x_ptr,
    gamma_ptr,
    y_ptr,
    D: tl.constexpr,
    C: tl.constexpr,
    eps,
    linear_mix,
    HAS_MIX: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    x = tl.load(x_ptr + row * D + offs, mask=mask, other=0.0).to(tl.float32)
    ms = tl.sum(x * x, axis=0) / D
    inv_rms = tl.rsqrt(ms + eps)
    scale = ((1.0 - linear_mix) * inv_rms + linear_mix) if HAS_MIX else inv_rms
    gam = tl.load(gamma_ptr + (offs % C), mask=mask, other=0.0).to(tl.float32)
    tl.store(y_ptr + row * D + offs, (x * scale) * gam, mask=mask)


@triton.jit
def _rms_norm_bwd1_kernel(
    dy_ptr,
    x_ptr,
    gamma_ptr,
    dx_ptr,
    D: tl.constexpr,
    C: tl.constexpr,
    eps,
    linear_mix,
    HAS_MIX: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    x = tl.load(x_ptr + row * D + offs, mask=mask, other=0.0).to(tl.float32)
    dy = tl.load(dy_ptr + row * D + offs, mask=mask, other=0.0).to(tl.float32)
    gam = tl.load(gamma_ptr + (offs % C), mask=mask, other=0.0).to(tl.float32)
    ms = tl.sum(x * x, axis=0) / D
    inv1 = tl.rsqrt(ms + eps)
    om = (1.0 - linear_mix) if HAS_MIX else 1.0
    s = (om * inv1 + linear_mix) if HAS_MIX else inv1
    coef = -om * (inv1 * inv1 * inv1) / D
    g = dy * gam
    p = tl.sum(x * g, axis=0)
    tl.store(dx_ptr + row * D + offs, s * g + (coef * p) * x, mask=mask)


@triton.jit
def _mh_edge_dot_fwd_kernel(
    a_ptr,
    sa0,
    sa1,
    sa2,  # (M, H, D)
    b_ptr,
    sb0,
    sb1,
    sb2,  # (M, H, D)
    src_ptr,
    dst_ptr,  # (E,) int64
    out_ptr,  # (E, H) contiguous
    filter_ptr,
    H: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    e = tl.program_id(0)
    offs_d = tl.arange(0, BLOCK_D)
    md = offs_d < D
    s = tl.load(src_ptr + e)
    d = tl.load(dst_ptr + e)
    abase = s * sa0 + offs_d * sa2
    bbase = d * sb0 + offs_d * sb2
    for h in tl.static_range(0, H):
        av = tl.load(a_ptr + abase + h * sa1, mask=md, other=0.0).to(tl.float32)
        bv = tl.load(b_ptr + bbase + h * sb1, mask=md, other=0.0).to(tl.float32)
        pair = av * bv
        if filter_ptr is not None:
            pair *= tl.load(filter_ptr + (e * H + h) * D + offs_d, mask=md, other=0.)
        tl.store(out_ptr + e * H + h, tl.sum(pair, axis=0))


@triton.jit
def _weighted_node_sum_kernel(
    g_ptr,
    sg0,
    sg1,  # (E, H)
    other_ptr,
    so0,
    so1,
    so2,  # (M, H, D)
    row_ptr,
    perm_ptr,
    other_idx_ptr,
    dn_ptr,
    sdn0,
    sdn1,
    sdn2,  # (M, H, D)
    filter_ptr,
    own_ptr,
    dfilter_ptr,
    H: tl.constexpr,
    D: tl.constexpr,
    USE_PERM: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    m = tl.program_id(0)
    h = tl.program_id(1)
    offs_d = tl.arange(0, BLOCK_D)
    md = offs_d < D

    start = tl.load(row_ptr + m)
    end = tl.load(row_ptr + m + 1)
    acc = tl.zeros([BLOCK_D], dtype=tl.float32)
    o_hd = h * so1 + offs_d * so2
    g_h = h * sg1
    if dfilter_ptr is not None:
        own = tl.load(own_ptr + (m * H + h) * D + offs_d, mask=md, other=0.)
    for r in range(start, end):
        e = tl.load(perm_ptr + r) if USE_PERM else r
        orow = tl.load(other_idx_ptr + e)
        gv = tl.load(g_ptr + e * sg0 + g_h).to(tl.float32)
        ov = tl.load(other_ptr + orow * so0 + o_hd, mask=md, other=0.0).to(tl.float32)
        if filter_ptr is not None:
            loc = (e * H + h) * D + offs_d
            if dfilter_ptr is not None:
                # Only the receiver traversal writes this unique edge row.
                tl.store(dfilter_ptr + loc, (own * ov) * gv, mask=md)
            gv = gv * tl.load(filter_ptr + loc, mask=md, other=0.)
        acc += gv * ov
    tl.store(dn_ptr + m * sdn0 + h * sdn1 + offs_d * sdn2, acc, mask=md)


@triton.jit
def _head_attn_scale_fwd_kernel(
    raw_ptr,
    attn_ptr,
    hcol_ptr,
    fs_ptr,
    fv_ptr,
    fq_ptr,
    D_TOT: tl.constexpr,
    D_S: tl.constexpr,
    FV_DIM: tl.constexpr,
    FQ_DIM: tl.constexpr,
    H: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    e = tl.program_id(0)
    offs = tl.arange(0, BLOCK_D)
    m = offs < D_TOT
    rf = tl.load(raw_ptr + e * D_TOT + offs, mask=m, other=0.0).to(tl.float32)
    hid = tl.load(hcol_ptr + offs, mask=m, other=0)
    at = tl.load(attn_ptr + e * H + hid, mask=m, other=0.0).to(tl.float32)
    val = rf * at

    m_s = offs < D_S
    m_v = (offs >= D_S) & (offs < (D_S + FV_DIM))
    m_q = (offs >= (D_S + FV_DIM)) & m
    tl.store(fs_ptr + e * D_S + offs, val, mask=m_s)
    tl.store(fv_ptr + e * FV_DIM + (offs - D_S), val, mask=m_v)
    tl.store(fq_ptr + e * FQ_DIM + (offs - (D_S + FV_DIM)), val, mask=m_q)


@triton.jit
def _head_attn_scale_bwd1_kernel(
    dfs_ptr,
    dfv_ptr,
    dfq_ptr,
    raw_ptr,
    attn_ptr,
    hcol_ptr,
    draw_ptr,
    dattn_ptr,
    D_TOT: tl.constexpr,
    D_S: tl.constexpr,
    FV_DIM: tl.constexpr,
    FQ_DIM: tl.constexpr,
    H: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    e = tl.program_id(0)
    offs = tl.arange(0, BLOCK_D)
    m = offs < D_TOT
    rf = tl.load(raw_ptr + e * D_TOT + offs, mask=m, other=0.0).to(tl.float32)
    hid = tl.load(hcol_ptr + offs, mask=m, other=0)
    at = tl.load(attn_ptr + e * H + hid, mask=m, other=0.0).to(tl.float32)

    m_s = offs < D_S
    m_v = (offs >= D_S) & (offs < (D_S + FV_DIM))
    m_q = (offs >= (D_S + FV_DIM)) & m
    dy_s = tl.load(dfs_ptr + e * D_S + offs, mask=m_s, other=0.0).to(tl.float32)
    dy_v = tl.load(dfv_ptr + e * FV_DIM + (offs - D_S), mask=m_v, other=0.0).to(tl.float32)
    dy_q = tl.load(dfq_ptr + e * FQ_DIM + (offs - (D_S + FV_DIM)), mask=m_q, other=0.0).to(tl.float32)
    dy = tl.where(m_s, dy_s, tl.where(m_v, dy_v, dy_q))

    tl.store(draw_ptr + e * D_TOT + offs, dy * at, mask=m)
    prod = dy * rf
    for h in tl.static_range(0, H):
        tl.store(dattn_ptr + e * H + h, tl.sum(tl.where(m & (hid == h), prod, 0.0), axis=0))


def reduce_rows(x, graph, reverse=False):
    n = x.size(0)
    if not x.numel():
        return x.new_zeros((graph.size, *x.shape[1:]))
    values = x.contiguous().resolve_neg().view(n, -1)
    width = values.size(1)
    tile = min(triton.next_power_of_2(width), 256)
    offsets = graph.reverse_offsets if reverse else graph.offsets
    perm = graph.reverse_perm if reverse else graph.perm
    out = x.new_empty((graph.size, *x.shape[1:]))
    _segment_sum[graph.size, triton.cdiv(width, tile)](values, offsets, perm, out, width, width, width, tile)
    return out


class SegmentSum(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, graph):
        ctx.save_for_backward(graph.i)
        return reduce_rows(x, graph)

    @staticmethod
    def backward(ctx, grad):
        return grad.index_select(0, ctx.saved_tensors[0]), None


def _matrix_args(*values):
    for x in values:
        x = row_input(x)
        yield x
        yield x.stride(0)


class EdgeSwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate, value, gi, gj, vi, vj, graph):
        ctx.save_for_backward(gate, value, gi, gj, vi, vj)
        ctx.graph = graph
        e, width = gate.shape
        tile = min(triton.next_power_of_2(width), 256)
        y = gate.new_empty(gate.shape)
        args = _matrix_args(gate, value, gi, gj, vi if vi is not None else vj, vj)
        _edge_node_swiglu_fwd_kernel[e, triton.cdiv(width, tile)](
            *args, graph.i, graph.j, y, width, vi is not None, tile
        )
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, dy):
        gate, value, gi, gj, vi, vj = ctx.saved_tensors
        g = ctx.graph
        e, width = gate.shape
        tile = min(triton.next_power_of_2(width), 256)
        dg, dv = gate.new_empty(gate.shape), value.new_empty(value.shape)
        args = _matrix_args(dy, gate, value, gi, gj, vi if vi is not None else vj, vj)
        _edge_node_swiglu_bwd1_edge_kernel[e, triton.cdiv(width, tile)](
            *args, g.i, g.j, dg, dv, width, vi is not None, tile
        )
        return (
            dg,
            dv,
            reduce_rows(dg, g),
            reduce_rows(dg, g, True),
            reduce_rows(dv, g) if vi is not None else None,
            reduce_rows(dv, g, True),
            None,
        )


def _edge_scores(q, k, graph, features=None):
    q, k = resolve_neg(q, k)
    if features is not None:
        features = features.contiguous().resolve_neg()
    _, h, d = q.shape
    score = q.new_empty((len(graph.i), h))
    _mh_edge_dot_fwd_kernel[len(graph.i),](
        q, *q.stride(), k, *k.stride(), graph.i, graph.j, score, features, h, d, triton.next_power_of_2(d)
    )
    return score


def _node_sum(weights, values, graph, reverse=False, features=None, own=None, df=None):
    weights, values = resolve_neg(weights, values)
    features, own = resolve_neg(features, own, contiguous=True)
    m, h, d = values.shape
    out = values.new_empty((m, h, d))
    _weighted_node_sum_kernel[m, h](
        weights, *weights.stride(), values, *values.stride(),
        graph.reverse_offsets if reverse else graph.offsets,
        graph.reverse_perm if reverse else graph.perm,
        graph.i if reverse else graph.j,
        out, *out.stride(), features, own, df, h, d, reverse or graph.perm is not None, triton.next_power_of_2(d),
    )
    return out


class HeadDot(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, graph, features):
        ctx.save_for_backward(q, k, features)
        ctx.graph = graph
        return _edge_scores(q, k, graph, features)

    @staticmethod
    @once_differentiable
    def backward(ctx, dy):
        q, k, features = ctx.saved_tensors
        df = features.new_empty(features.shape) if ctx.needs_input_grad[3] else None
        dq = _node_sum(dy, k, ctx.graph, False, features, q if df is not None else None, df)
        dk = _node_sum(dy, q, ctx.graph, True, features)
        return dq, dk, None, df


class WeightedSum(torch.autograd.Function):
    """The value reduction and query gradient share the same operator."""

    @staticmethod
    def forward(ctx, weights, values, graph):
        ctx.save_for_backward(weights, values)
        ctx.graph = graph
        return _node_sum(weights, values, graph)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        weights, values = ctx.saved_tensors
        return _edge_scores(grad, values, ctx.graph), _node_sum(weights, grad, ctx.graph, True), None


class FrozenRMS(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, eps, mix):
        if weight.requires_grad:
            raise ValueError("FrozenRMS requires fixed weights")
        x, weight = resolve_neg(x, weight, contiguous=True)
        ctx.save_for_backward(x, weight)
        width = x.numel() // x.size(0)
        ctx.opts = (width, weight.numel(), eps, mix, mix > 0, triton.next_power_of_2(width))
        out = torch.empty_like(x)
        _rms_norm_fwd_kernel[x.size(0),](x, weight, out, *ctx.opts)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, dy):
        x, weight = resolve_neg(*ctx.saved_tensors, contiguous=True)
        dx = torch.empty_like(x)
        _rms_norm_bwd1_kernel[x.size(0),](dy.contiguous().resolve_neg(), x, weight, dx, *ctx.opts)
        return dx, None, None, None


class ScaleBanks(torch.autograd.Function):
    """Apply a head index per column, returning three contiguous feature banks."""

    @staticmethod
    def forward(ctx, raw, weights, columns, widths):
        raw, weights, columns = resolve_neg(raw, weights, columns, contiguous=True)
        ctx.save_for_backward(raw, weights, columns)
        n, d = raw.shape
        ctx.opts = (d, *widths, weights.size(1), triton.next_power_of_2(d))
        outputs = tuple(raw.new_empty((n, w)) for w in widths)
        _head_attn_scale_fwd_kernel[n,](raw, weights, columns, *outputs, *ctx.opts)
        return outputs

    @staticmethod
    @once_differentiable
    def backward(ctx, *grads):
        raw, weights, columns = resolve_neg(*ctx.saved_tensors, contiguous=True)
        dr, dw = torch.empty_like(raw), torch.empty_like(weights)
        _head_attn_scale_bwd1_kernel[raw.size(0),](
            *resolve_neg(*grads, contiguous=True), raw, weights, columns, dr, dw, *ctx.opts
        )
        return dr, dw, None, None
