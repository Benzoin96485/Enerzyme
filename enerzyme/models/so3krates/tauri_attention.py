"""Bidirectional short-range attention for the frozen molecular Tauri preset."""
from typing import NamedTuple

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable


class PairLayout(NamedTuple):
    first: torch.Tensor
    second: torch.Tensor
    endpoints: torch.Tensor
    edges: torch.Tensor
    edge_to_slot: torch.Tensor
    offsets: torch.Tensor

    @classmethod
    def from_reciprocal_edges(cls, sender, receiver, n):
        """The ASE tree emits both directions exactly once, grouped by receiver."""
        lo, hi = torch.minimum(sender, receiver), torch.maximum(sender, receiver)
        perm = (lo * n + hi).argsort()
        edges = perm.view(-1, 2)
        first = edges[:, 0]
        a, b = sender[first], receiver[first]
        endpoints = torch.stack((a, b), dim=1).int()
        slots = torch.empty_like(perm, dtype=torch.int32)
        slots[perm] = torch.arange(len(perm), device=perm.device, dtype=torch.int32)
        offsets = torch.searchsorted(receiver, torch.arange(n + 1, device=receiver.device)).int()
        return cls(a, b, endpoints, edges.int(), slots, offsets)


@triton.jit
def _pair_scores(Q, K, W, AB, EDGES, SCORES, DW, SIZE, NORM: tl.constexpr,
                 BACKWARD: tl.constexpr, ROWS: tl.constexpr):
    p = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    live = p < SIZE
    c = tl.arange(0, 128)
    a = tl.load(AB + 2 * p, live, 0)
    b = tl.load(AB + 2 * p + 1, live, 0)
    e = tl.load(EDGES + 2 * p, live, 0)
    r = tl.load(EDGES + 2 * p + 1, live, 0)
    qa = tl.load(Q + a[:, None] * 128 + c[None, :])
    kb = tl.load(K + b[:, None] * 128 + c[None, :])
    qb = tl.load(Q + b[:, None] * 128 + c[None, :])
    ka = tl.load(K + a[:, None] * 128 + c[None, :])
    if BACKWARD:
        ge = tl.load(SCORES + e[:, None] * 4 + (c // 32)[None, :]) / NORM
        gr = tl.load(SCORES + r[:, None] * 4 + (c // 32)[None, :]) / NORM
        tl.store(DW + p[:, None] * 128 + c[None, :], ge * qb * ka + gr * qa * kb, live[:, None])
    else:
        w = tl.load(W + p[:, None] * 128 + c[None, :], live[:, None], 0.)
        h = tl.arange(0, 4)
        forward = tl.sum(tl.reshape(qb * (ka * w), (ROWS, 4, 32)), 2) / NORM
        reverse = tl.sum(tl.reshape(qa * (kb * w), (ROWS, 4, 32)), 2) / NORM
        tl.store(SCORES + e[:, None] * 4 + h[None, :], forward, live[:, None])
        tl.store(SCORES + r[:, None] * 4 + h[None, :], reverse, live[:, None])


@triton.jit
def _node_vjp(Q, K, W, NEIGHBOR, SLOTS, EDGES, OFFSETS, G, DQ, DK,
              NORM: tl.constexpr, ROWS: tl.constexpr):
    node = tl.program_id(0)
    c = tl.arange(0, 128)
    start = tl.load(OFFSETS + node)
    end = tl.load(OFFSETS + node + 1)
    dq = tl.full((ROWS, 128), 0., tl.float32)
    dk = tl.full((ROWS, 128), 0., tl.float32)
    for offset in range(start, end, ROWS):
        i = offset + tl.arange(0, ROWS)
        live = i < end
        j = tl.load(NEIGHBOR + i, live, 0).to(tl.int32)
        slot = tl.load(SLOTS + i, live, 0)
        rev = tl.load(EDGES + (slot ^ 1))
        w = tl.load(W + (slot // 2)[:, None] * 128 + c[None, :])
        g = tl.load(G + i[:, None] * 4 + (c // 32)[None, :], live[:, None], 0.) / NORM
        rg = tl.load(G + rev[:, None] * 4 + (c // 32)[None, :], live[:, None], 0.) / NORM
        dq += (g * tl.load(K + j[:, None] * 128 + c[None, :])) * w
        dk += (rg * tl.load(Q + j[:, None] * 128 + c[None, :])) * w
    tl.store(DQ + node * 128 + c, tl.sum(dq, 0))
    tl.store(DK + node * 128 + c, tl.sum(dk, 0))


class PairScores(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query, key, weight, sender, layout, norm):
        q, k, w = query.contiguous(), key.contiguous(), weight.contiguous()
        out = w.new_empty((len(sender), 4))
        if len(w):
            _pair_scores[(triton.cdiv(len(w), 8),)](
                q, k, w, layout.endpoints, layout.edges, out, w, len(w), norm, False, 8)
        ctx.save_for_backward(q, k, w, sender, layout.endpoints, layout.edges,
                              layout.edge_to_slot, layout.offsets)
        ctx.norm = norm
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        q, k, w, neighbors, endpoints, edges, slots, offsets = ctx.saved_tensors
        g = grad.contiguous()
        dq, dk, dw = torch.empty_like(q), torch.empty_like(k), torch.empty_like(w)
        if len(w):
            _pair_scores[(triton.cdiv(len(w), 8),)](
                q, k, w, endpoints, edges, g, dw, len(w), ctx.norm, True, 8)
        if len(q):
            _node_vjp[(len(q),)](q, k, w, neighbors, slots, edges, offsets, g, dq, dk,
                                 ctx.norm, 16)
        return dq, dk, dw, None, None, None
