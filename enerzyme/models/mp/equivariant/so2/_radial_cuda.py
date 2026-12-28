"""Gather node rows, broadcast compact degree gates and rotate on the same tile."""

import torch
import triton
import triton.language as tl

from ...ops.rotated_sum import _gated_rotation_vjp
from ...ops.triton_support import LAUNCH_ERRORS, requires_tensor_path, resolve_neg, toolchain_unavailable


@triton.jit
def _channels(
    X, G, A, Out, Grad, DX, DG, DA, TX, TG, TA,
    e, node, valid, degree, ok, r, k, c, offset, acc,
    R: tl.constexpr, K: tl.constexpr, L: tl.constexpr,
    C: tl.constexpr, WIDTH: tl.constexpr, TANGENT: tl.constexpr,
):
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
        tx = tl.full(z.shape, 0.0, tl.float32)
        tg = tl.full(z.shape, 0.0, tl.float32)
        ta = tl.full(a.shape, 0.0, tl.float32)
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
                if acc is None:
                    da = tl.dot(dy, tl.trans(tz), input_precision="ieee")
                else:
                    da = tl.dot(dy, tl.trans(tz), acc=acc, input_precision="ieee")
            else:
                da = tl.dot(dy, tl.trans(z), input_precision="ieee")
            if acc is None:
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
                    # Padded rows need not be finite for a non-finite cotangent.
                    rows = (r < R) & (degree == ell)
                    part = tl.sum(tl.where(rows[:, None], dg, 0.0), axis=0)
                    tl.store(DG + (e * L + ell) * WIDTH + offset + c, part, c < C)
    if acc is not None:
        return da


@triton.jit(debug=True)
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
    STEPS: tl.constexpr = 1,
):
    # X[n,r,c], G[e,l,f*c], A[e,k,r]. Endpoint f owns a disjoint channel range.
    e = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1)
    c = tile * (STEPS * BLOCK) + tl.arange(0, BLOCK)
    offset = tl.program_id(2) * C
    node = tl.load(First + e)
    if Second is not None:
        node = tl.where(tl.program_id(2) == 0, node, tl.load(Second + e))
    valid = (node >= 0) & (node < nodes)
    tl.device_assert(valid, "Spherical gather index outside the node bank")
    # Rectangular rotations can keep only a subset of the local orders.
    ROWS: tl.constexpr = 16 if R <= 16 else 32
    ORDERS: tl.constexpr = 16 if K <= 16 else 32
    r = tl.arange(0, ROWS)
    k = tl.arange(0, ORDERS)
    degree = tl.load(Degree + r, r < R, 0)
    ok = (degree >= 0) & (degree < L)
    tl.device_assert(ok, "Degree index outside the gate bank")
    if STEPS == 1:
        _channels(
            X, G, A, Out, Grad, DX, DG, DA, TX, TG, TA,
            e, node, valid, degree, ok, r, k, c, offset, None,
            R, K, L, C, WIDTH, TANGENT,
        )
    else:
        # Do not round two independent partial dots before cancellation.
        # Keep one rotation accumulator per original 64-channel tile.
        da = tl.full((ORDERS, ROWS), 0.0, tl.float32)
        for step in range(STEPS):
            da = _channels(
                X, G, A, Out, Grad, DX, DG, DA, TX, TG, TA,
                e, node, valid, degree, ok, r, k, c + step * BLOCK, offset, da,
                R, K, L, C, WIDTH, TANGENT,
            )
        valid_a = (k[:, None] < K) & (r[None, :] < R)
        ia = (e * K + k[:, None]) * R + r[None, :]
        tl.atomic_add(DA + ia, da, valid_a, sem="relaxed")


# A first layer can have no node tangent. Remember the last specialization
# for each case, without retaining tensors or growing with the input set.
_last_mixed = [None, None]


def _mixed_tile(tensors, sizes, grid, has_node_tangent):
    # Dtypes and dense strides are fixed here. Match pointer alignment, but
    # not the edge count, which occurs only in the launch grid.
    key = (tensors[0].device, sizes, tuple(t.data_ptr() % 16 if t is not None else None for t in tensors))
    last = _last_mixed[has_node_tangent]
    if last is not None and last[0] == key:
        return last[1]
    # Loading the entry exposes per-thread local storage in 32-bit words.
    # Only shrink if a warp needs at least two 16 x 64 tiles' worth.
    # Smaller allocations can be cheaper than repeating the index work.
    wide = _radial.warmup(*tensors, *sizes, 64, True, grid=grid, num_warps=1)
    if getattr(wide, "run", None) is None or getattr(wide, "n_spills", None) is None:
        return 64
    block = 32 if 32 * wide.n_spills >= 2 * 16 * 64 else 64
    _last_mixed[has_node_tangent] = key, block
    return block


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
    # A wide pullback holds both transposed products and the gate reduction.
    # Limit the live tile for first and mixed derivatives on all targets.
    wide_grad = full > 16 and grad is not None
    block = 64 if channels % 64 == 0 and not wide_grad else 32
    warps = 4 if full > 16 else 1
    if grad is not None:
        grad = grad.contiguous().resolve_neg()
    tensors = (*inputs, y, grad, dx, dg, da, *vectors)
    sizes = (x.shape[0], full, local, g.shape[1], channels, g.shape[2])
    endpoints = 2 if second is not None else 1
    grid = (edges, triton.cdiv(channels, block), endpoints)
    steps = 1
    with torch.cuda.device(x.device):
        # Avoid a host query for small, mostly padded matrices. With a VJP
        # the 64-column branch already implies full <= 16 and one warp.
        if (block == 64 and full > 8 and grad is not None and output and all(needs)
                and vectors[1] is not None and vectors[2] is not None and hasattr(_radial, "warmup")):
            block = _mixed_tile(tensors, sizes, grid, vectors[0] is not None)
            steps = 64 // block
        _radial[grid](*tensors, *sizes, block, tangent is not None, STEPS=steps, num_warps=warps)
    return y, dx, dg, da


def _differentiable(grad, fields, probes=None):
    """Tensor path for higher derivatives and storage-less batched cotangents."""
    x, gates, a, degree, first, second = fields
    indices = (first,) if second is None else (first, second)

    def gather(values):
        return torch.cat([values.index_select(0, ids) for ids in indices], dim=-1)

    if probes is not None:
        tx, tg, ta = probes
        probes = (None if tx is None else gather(tx),
                  None if tg is None else tg.index_select(1, degree), ta)
    dgrad, dv, dw, da = _gated_rotation_vjp(gather(x), gates.index_select(1, degree), a, grad, probes)
    dx = None
    if dv is not None:
        dx = torch.zeros_like(x)
        for ids, part in zip(indices, dv.chunk(len(indices), dim=-1)):
            dx = dx.index_add(0, ids, part)
    dg = None if dw is None else torch.zeros_like(gates).index_add(1, degree, dw)
    return dgrad, dx, dg, da


class _Pullback(torch.autograd.Function):
    @staticmethod
    def forward(ctx, grad, x, gates, a, degree, first, second, needs):
        fields = (x, gates, a, degree, first, second)
        ctx.save_for_backward(grad, *fields)
        ctx.set_materialize_grads(False)
        result = _launch(fields, grad, needs)[1:]
        # With one trainable field and a fixed cotangent the VJP is constant.
        if not grad.requires_grad and sum(needs) == 1:
            ctx.mark_non_differentiable(next(t for t in result if t is not None))
        return result

    @staticmethod
    def backward(ctx, tx, tg, ta):
        # For fixed incoming gradient, differentiate the pullback in direction
        # (tx, tg, ta). Hessian symmetry gives its transpose. The derivative
        # for the incoming gradient is the primal JVP in the same direction.
        grad, *fields = ctx.saved_tensors
        if torch.is_grad_enabled() or requires_tensor_path(grad, *fields, tx, tg, ta, atomic=True):
            result = _differentiable(grad, fields, (tx, tg, ta))
        else:
            # The Hessian has no diagonal blocks. A spurious zero grad would
            # still let AdamW decay a parameter absent from the loss.
            x, g, a = ctx.needs_input_grad[1:4]
            needs = (x and (tg is not None or ta is not None),
                     g and (tx is not None or ta is not None),
                     a and (tx is not None or tg is not None))
            result = _launch(fields, grad, needs, (tx, tg, ta), ctx.needs_input_grad[0])
        return (*result, None, None, None, None)


class _GatherRotate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gates, wigner, degree, first, second):
        inputs = (x, gates, wigner, degree, first, second)
        ctx.save_for_backward(*inputs)
        return _launch(inputs, output=True)[0]

    @staticmethod
    def backward(ctx, grad):
        fields = ctx.saved_tensors
        if requires_tensor_path(grad, *fields, atomic=True):
            result = _differentiable(grad, fields)[1:]
        else:
            result = _Pullback.apply(grad.contiguous(), *fields, ctx.needs_input_grad[:3])
        return (*result, None, None, None)


_failed = set()


def fused(x, gates, wigner, degree, first, second):
    key = (x.device, x.shape[1:], wigner.shape[1:], second is not None)
    if key in _failed or requires_tensor_path(x, gates, wigner, degree, first, second):
        return None
    try:
        return _GatherRotate.apply(x.contiguous(), gates.contiguous(), wigner.contiguous(), degree, first, second)
    except LAUNCH_ERRORS as error:
        if not toolchain_unavailable(error):
            raise
        _failed.add(key)
        return None
