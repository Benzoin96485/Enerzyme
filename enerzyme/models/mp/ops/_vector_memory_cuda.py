"""Residual projection of four gated polar bases for frozen edge updates.

Each gate bank modulates one of the direction, receiver, sender, and
symmetric pair terms. Block sizes and field offsets follow the live widths.
Uses the tiled projection idea from TUCIP (MIT, see mp/NOTICE).
"""

import torch
from torch.autograd.function import once_differentiable
import triton
import triton.language as tl

from .cartesian_messages import _frozen_vjp, polar_update
from .triton_support import resolve_neg, row_input


@triton.jit
def _update(
    gates,
    stride,
    env,
    u,
    left,
    right,
    qi,
    qj,
    weight,
    i,
    j,
    value,
    out,
    dg,
    de,
    du,
    dl,
    dr,
    dq,
    N,
    C: tl.constexpr,
    Q: tl.constexpr,
    TILE: tl.constexpr,
    ROWS: tl.constexpr,
    BWD: tl.constexpr,
):
    e = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    c = tl.arange(0, TILE)
    valid = (e[:, None] < N) & (c[None, :] < C)
    ii = tl.load(i + e, e < N, 0)
    jj = tl.load(j + e, e < N, 0)
    window = tl.load(env + e, e < N, 0.0)[:, None]
    raw = ()
    w = ()
    acc = ()
    for r in tl.static_range(4):
        raw += (tl.load(gates + e[:, None] * stride + r * C + c[None, :], valid, 0.0),)
        mat = tl.load(
            weight + c[:, None] * (4 * C) + r * C + c[None, :], (c[:, None] < C) & (c[None, :] < C), 0.0
        )
        w += (mat if BWD else tl.trans(mat),)
        acc += (tl.zeros((ROWS, TILE), tl.float32),)
    for k in tl.static_range(3):
        ray = tl.load(u + e * 3 + k, e < N, 0.0)[:, None]
        li = (ii * 3 + k)[:, None] * C + c[None, :]
        rj = (jj * 3 + k)[:, None] * C + c[None, :]
        pair = (e * 3 + k)[:, None] * Q + c[None, :]
        edge = (e * 3 + k)[:, None] * C + c[None, :]
        v = tl.load(value + edge, valid, 0.0)
        fields = (
            ray,
            tl.load(left + li, valid, 0.0),
            tl.load(right + rj, valid, 0.0),
            tl.load(qi + pair, valid, 0.0) + tl.load(qj + pair, valid, 0.0),
        )
        if BWD:
            adj = ()
            updated = ()
            for r in tl.static_range(4):
                direction = tl.dot(v, w[r], input_precision="ieee")
                adj += (direction * raw[r] * window,)
                updated += (acc[r] + direction * fields[r],)
            acc = updated
            tl.store(du + e * 3 + k, tl.sum(adj[0], axis=1), e < N)
            tl.atomic_add(dl + li, adj[1], mask=valid)
            tl.atomic_add(dr + rj, adj[2], mask=valid)
            tl.store(dq + pair, adj[3], valid)
        else:
            y = tl.zeros((ROWS, TILE), tl.float32)
            for r in tl.static_range(4):
                y += tl.dot(fields[r] * (raw[r] * window), w[r], input_precision="ieee")
            tl.store(out + edge, v + y, valid)
    if BWD:
        denv = tl.zeros((ROWS, TILE), tl.float32)
        for r in tl.static_range(4):
            tl.store(dg + e[:, None] * 4 * C + r * C + c[None, :], window * acc[r], valid)
            denv += acc[r] * raw[r]
        tl.store(de + e, tl.sum(denv, axis=1), e < N)


class VectorMemory(torch.autograd.Function):
    @staticmethod
    def forward(ctx, b, gates, env, u, left, right, qi, qj, weight, graph):
        n, c = len(graph.i), b.size(-1)
        q = qi.size(-1)
        if (
            not 0 < c <= min(q, 32)
            or weight.shape != (c, 4 * c)
            or weight.requires_grad
            or b.shape != (n, 3, c)
            or gates.shape != (n, 4 * c)
            or env.shape != (n,)
            or u.shape != (n, 3)
            or left.shape != (graph.size, 3, c)
            or right.shape != left.shape
            or qi.shape != (n, 3, q)
            or qj.shape != qi.shape
        ):
            raise ValueError("invalid frozen vector projection shapes or weights")
        gates = row_input(gates)
        fields = resolve_neg(env, u, left, right, qi, qj, weight, contiguous=True)
        ctx.save_for_backward(gates, *fields)
        ctx.graph = graph
        ctx.opts = n, c, q, max(16, triton.next_power_of_2(c)), 64
        out = b.new_empty(b.shape)
        if n:
            _update[triton.cdiv(n, 64),](
                gates,
                gates.stride(0),
                *fields,
                graph.i,
                graph.j,
                b.contiguous().resolve_neg(),
                out,
                None,
                None,
                None,
                None,
                None,
                None,
                *ctx.opts,
                False,
            )
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, dy):
        graph = ctx.graph
        if torch.are_deterministic_algorithms_enabled():
            # The residual b has the identity pullback. No need to save it.
            def update(gates, env, u, left, right, qi, qj, weight):
                return (polar_update(dy.new_zeros(()).expand_as(dy), gates, env, u, graph.left(left),
                                     graph.right(right), qi, qj, lambda v: torch.nn.functional.linear(v, weight)),)

            return dy, *_frozen_vjp(ctx, update, (dy,), skip=1), None
        gates, *fields = ctx.saved_tensors
        gates = row_input(gates)
        env, u, left, right, qi, qj, weight = resolve_neg(*fields, contiguous=True)
        n = len(graph.i)
        dg, de, du = gates.new_empty(gates.shape), torch.empty_like(env), torch.empty_like(u)
        dl, dr, dq = torch.zeros_like(left), torch.zeros_like(right), torch.zeros_like(qi)
        if n:
            _update[triton.cdiv(n, 64),](
                gates,
                gates.stride(0),
                env,
                u,
                left,
                right,
                qi,
                qj,
                weight,
                graph.i,
                graph.j,
                dy.contiguous().resolve_neg(),
                None,
                dg,
                de,
                du,
                dl,
                dr,
                dq,
                *ctx.opts,
                True,
            )
        return dy, dg, de, du, dl, dr, dq, dq, None, None
