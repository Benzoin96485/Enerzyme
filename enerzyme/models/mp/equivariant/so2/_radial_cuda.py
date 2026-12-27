"""Gather node rows, broadcast compact degree gates and rotate on the same tile."""

import torch
import triton
import triton.language as tl

from ...ops.triton_support import LAUNCH_ERRORS, resolve_neg, toolchain_unavailable


@triton.jit
def _radial(
    X,
    G,
    A,
    Degree,
    First,
    Second,
    Out,
    Grad,
    DX,
    DG,
    DA,
    TX,
    TG,
    TA,
    nodes,
    R: tl.constexpr,
    K: tl.constexpr,
    L: tl.constexpr,
    C: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
    TANGENT: tl.constexpr,
):
    # X[n,r,c], G[e,l,f*c], A[e,k,r]. Endpoint f owns a disjoint channel range.
    e = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1)
    c = tile * BLOCK + tl.arange(0, BLOCK)
    offset = tl.program_id(2) * C
    node = tl.load(First + e)
    if Second is not None:
        node = tl.where(tl.program_id(2) == 0, node, tl.load(Second + e))
    valid = (node >= 0) & (node < nodes)
    tl.device_assert(valid, "Spherical gather index outside the node bank")
    r = tl.arange(0, 16)
    k = tl.arange(0, 16)
    degree = tl.load(Degree + r, r < R, 0)
    ok = (degree >= 0) & (degree < L)
    tl.device_assert(ok, "Degree index outside the gate bank")
    valid_x = (r[:, None] < R) & (c[None, :] < C) & valid
    valid_a = (k[:, None] < K) & (r[None, :] < R)
    valid_y = (k[:, None] < K) & (c[None, :] < C)
    ix = (node * R + r[:, None]) * C + c[None, :]
    ig = (e * L + degree[:, None]) * WIDTH + offset + c[None, :]
    ia = (e * K + k[:, None]) * R + r[None, :]
    iy = (e * K + k[:, None]) * WIDTH + offset + c[None, :]
    x = tl.load(X + ix, valid_x, 0.0)
    g = tl.load(G + ig, valid_x & ok[:, None], 0.0)
    a = tl.load(A + ia, valid_a, 0.0)
    z = x * g

    if TANGENT:
        tx = tl.full((16, BLOCK), 0.0, tl.float32)
        tg = tl.full((16, BLOCK), 0.0, tl.float32)
        ta = tl.full((16, 16), 0.0, tl.float32)
        if TX is not None:
            tx = tl.load(TX + ix, valid_x, 0.0)
        if TG is not None:
            tg = tl.load(TG + ig, valid_x & ok[:, None], 0.0)
        if TA is not None:
            ta = tl.load(TA + ia, valid_a, 0.0)
        tz = tx * g + x * tg

    if Out is not None:
        if TANGENT:
            y = tl.dot(a, tz, input_precision="ieee") + tl.dot(ta, z, input_precision="ieee")
        else:
            y = tl.dot(a, z, input_precision="ieee")
        tl.store(Out + iy, y, valid_y)
    if Grad is not None:
        dy = tl.load(Grad + iy, valid_y, 0.0)
        if DA is not None:
            if TANGENT:
                da = tl.dot(dy, tl.trans(tz), input_precision="ieee")
            else:
                da = tl.dot(dy, tl.trans(z), input_precision="ieee")
            tl.atomic_add(DA + ia, da, valid_a, sem="relaxed")
        if DX is not None or DG is not None:
            dz = tl.dot(tl.trans(a), dy, input_precision="ieee")
            if TANGENT:
                tdz = tl.dot(tl.trans(ta), dy, input_precision="ieee")
                dx = dz * tg + tdz * g
                dg = dz * tx + tdz * x
            else:
                dx = dz * g
                dg = dz * x
            if DX is not None:
                tl.atomic_add(DX + ix, dx, valid_x, sem="relaxed")
            if DG is not None:
                for ell in tl.static_range(L):
                    part = tl.sum(tl.where(degree[:, None] == ell, dg, 0.0), axis=0)
                    tl.store(DG + (e * L + ell) * WIDTH + offset + c, part, c < C)


def _launch(inputs, grad=None, needs=(False, False, False), tangent=None, output=False):
    # Saved tensor hooks may restore different strides or lazy signs.
    inputs = resolve_neg(*inputs, contiguous=True)
    x, g, a, degree, first, second = inputs
    edges, local, full = a.shape
    channels = x.shape[-1]
    y = x.new_empty((edges, local, g.shape[-1])) if output else None
    dx = torch.zeros_like(x) if needs[0] else None
    dg = torch.empty_like(g) if needs[1] else None
    da = torch.zeros_like(a) if needs[2] else None
    vectors = (None, None, None) if tangent is None else resolve_neg(*tangent, contiguous=True)
    block = 64 if channels % 64 == 0 else 32
    with torch.cuda.device(x.device):
        _radial[(edges, triton.cdiv(channels, block), 2 if second is not None else 1)](
            *inputs,
            y,
            grad.contiguous().resolve_neg() if grad is not None else None,
            dx,
            dg,
            da,
            *vectors,
            x.shape[0],
            full,
            local,
            g.shape[1],
            channels,
            g.shape[2],
            block,
            tangent is not None,
            num_warps=1,
            debug=True,
        )
    return y, dx, dg, da


def _differentiable_second(grad, fields, probes):
    """Use differentiable contractions when a third derivative may follow."""
    x, gates, a, degree, first, second = fields
    tx, tg, ta = (torch.zeros_like(v) if p is None else p for v, p in zip(fields, probes))
    indices = (first,) if second is None else (first, second)

    def gather(values):
        return torch.cat([values.index_select(0, ids) for ids in indices], dim=-1)

    values, dv = gather(x), gather(tx)
    weights, dw = (v.index_select(1, degree) for v in (gates, tg))
    dz = dv * weights + values * dw
    u, du = (torch.bmm(v.transpose(1, 2), grad) for v in (a, ta))
    dx = torch.zeros_like(x)
    for ids, part in zip(indices, (u * dw + du * weights).chunk(len(indices), dim=-1)):
        dx = dx.index_add(0, ids, part)
    dg = torch.zeros_like(gates).index_add(1, degree, u * dv + du * values)
    da = torch.bmm(grad, dz.transpose(1, 2))
    dgrad = torch.bmm(ta, values * weights) + torch.bmm(a, dz)
    return dgrad, dx, dg, da


class _Pullback(torch.autograd.Function):
    @staticmethod
    def forward(ctx, grad, x, gates, a, degree, first, second, needs):
        fields = (x, gates, a, degree, first, second)
        ctx.save_for_backward(grad, *fields)
        ctx.set_materialize_grads(False)
        return _launch(fields, grad, needs)[1:]

    @staticmethod
    def backward(ctx, tx, tg, ta):
        # For fixed incoming gradient, differentiate the pullback in direction
        # (tx, tg, ta). Hessian symmetry gives its transpose. The derivative
        # for the incoming gradient is the primal JVP in the same direction.
        grad, *fields = ctx.saved_tensors
        if torch.is_grad_enabled():
            result = _differentiable_second(grad, fields, (tx, tg, ta))
        else:
            result = _launch(fields, grad, ctx.needs_input_grad[1:4], (tx, tg, ta), ctx.needs_input_grad[0])
        return (*result, None, None, None, None)


class _GatherRotate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gates, wigner, degree, first, second):
        inputs = (x, gates, wigner, degree, first, second)
        ctx.save_for_backward(*inputs)
        return _launch(inputs, output=True)[0]

    @staticmethod
    def backward(ctx, grad):
        result = _Pullback.apply(grad.contiguous(), *ctx.saved_tensors, ctx.needs_input_grad[:3])
        return (*result, None, None, None)


_failed = set()


def fused(x, gates, wigner, degree, first, second):
    key = (x.device, x.shape[1:], wigner.shape[1:], second is not None)
    if key in _failed:
        return None
    try:
        return _GatherRotate.apply(x.contiguous(), gates.contiguous(), wigner.contiguous(), degree, first, second)
    except LAUNCH_ERRORS as error:
        if not toolchain_unavailable(error):
            raise
        _failed.add(key)
        return None
