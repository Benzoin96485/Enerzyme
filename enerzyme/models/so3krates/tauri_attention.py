"""Bidirectional short-range attention for the frozen molecular Tauri preset."""
import math
from typing import NamedTuple

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from ..mp.ops.triton_support import resolve_neg


def _heads(features, n, e):
    """Validate the flat feature, filter and harmonic rows addressed by Triton."""
    if features.ndim != 3 or features.dtype != torch.float32 or features.layout != torch.strided:
        raise ValueError("Expected FP32 features with shape [rows, heads, head_dim]")
    _, heads, dim = features.shape
    width = heads * dim
    if heads not in (4, 8) or dim != 32:
        raise ValueError("Paired attention requires four or eight heads with 32 channels each")
    # Include padded tail lanes of the receiver loops. Node, pair and species
    # tables are distinct, so check the largest of their row counts.
    if max(n, len(features), e // 2) * width > 2**31 or (e + 31) * 6 * heads > 2**31:
        raise ValueError("Paired attention requires signed 32-bit pointer offsets")
    return heads, dim


def _indices(t, size, device):
    return (t.shape == (size,) and t.dtype in (torch.int32, torch.int64)
            and t.layout == torch.strided and t.device == device)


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
        if (not 0 <= n < 2**31 or sender.ndim != 1 or len(sender) % 2 or len(sender) >= 2**31
                or (not n and len(sender)) or not _indices(sender, len(sender), sender.device)
                or not _indices(receiver, len(sender), sender.device)):
            raise ValueError("Expected two reciprocal edge lists of even length with integer indices")
        # The pair key can exceed int32 even when both endpoint IDs fit.
        receiver = receiver.contiguous()
        lo, hi = torch.minimum(sender, receiver), torch.maximum(sender, receiver)
        perm = (lo.long() * n + hi).argsort()
        edges = perm.view(-1, 2)
        first = edges[:, 0]
        a, b = sender[first], receiver[first]
        endpoints = torch.stack((a, b), dim=1).int()
        slots = torch.empty_like(perm, dtype=torch.int32)
        slots[perm] = torch.arange(len(perm), device=perm.device, dtype=torch.int32)
        offsets = torch.searchsorted(receiver, torch.arange(n + 1, device=receiver.device)).int()
        return cls(a, b, endpoints, edges.int(), slots, offsets)

    def check(self, n, e, device):
        # The caller supplies a reciprocal graph already sorted by receiver.
        # Check metadata only, so no device read or synchronization is needed.
        if (e % 2 or n < 0 or (e and not n)
                or self.edges.shape != (e // 2, 2) or self.endpoints.shape != (e // 2, 2)
                or self.edge_to_slot.shape != (e,) or self.offsets.shape != (n + 1,)
                or any(t.dtype != torch.int32 or t.device != device or not t.is_contiguous()
                       for t in (self.endpoints, self.edges, self.edge_to_slot, self.offsets))):
            raise ValueError("Invalid reciprocal layout for paired attention")


@triton.jit
def _pair_scores(Q, K, W, AB, EDGES, SCORES, DW, SIZE, NORM: tl.constexpr,
                 BACKWARD: tl.constexpr, ROWS: tl.constexpr, HEADS: tl.constexpr, DIM: tl.constexpr):
    p = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    live = p < SIZE
    WIDTH: tl.constexpr = HEADS * DIM
    c = tl.arange(0, WIDTH)
    a = tl.load(AB + 2 * p, live, 0)
    b = tl.load(AB + 2 * p + 1, live, 0)
    e = tl.load(EDGES + 2 * p, live, 0)
    r = tl.load(EDGES + 2 * p + 1, live, 0)
    qa = tl.load(Q + a[:, None] * WIDTH + c[None, :])
    kb = tl.load(K + b[:, None] * WIDTH + c[None, :])
    qb = tl.load(Q + b[:, None] * WIDTH + c[None, :])
    ka = tl.load(K + a[:, None] * WIDTH + c[None, :])
    if BACKWARD:
        ge = tl.load(SCORES + e[:, None] * HEADS + (c // DIM)[None, :]) / NORM
        gr = tl.load(SCORES + r[:, None] * HEADS + (c // DIM)[None, :]) / NORM
        tl.store(DW + p[:, None] * WIDTH + c[None, :], ge * qb * ka + gr * qa * kb, live[:, None])
    else:
        w = tl.load(W + p[:, None] * WIDTH + c[None, :], live[:, None], 0.)
        h = tl.arange(0, HEADS)
        forward = tl.sum(tl.reshape(qb * (ka * w), (ROWS, HEADS, DIM)), 2) / NORM
        reverse = tl.sum(tl.reshape(qa * (kb * w), (ROWS, HEADS, DIM)), 2) / NORM
        tl.store(SCORES + e[:, None] * HEADS + h[None, :], forward, live[:, None])
        tl.store(SCORES + r[:, None] * HEADS + h[None, :], reverse, live[:, None])


@triton.jit
def _node_vjp(Q, K, W, NEIGHBOR, SLOTS, EDGES, OFFSETS, G, DQ, DK,
              NORM: tl.constexpr, ROWS: tl.constexpr, HEADS: tl.constexpr, DIM: tl.constexpr):
    node = tl.program_id(0)
    WIDTH: tl.constexpr = HEADS * DIM
    c = tl.arange(0, WIDTH)
    start = tl.load(OFFSETS + node)
    end = tl.load(OFFSETS + node + 1)
    dq = tl.full((ROWS, WIDTH), 0., tl.float32)
    dk = tl.full((ROWS, WIDTH), 0., tl.float32)
    for offset in range(start, end, ROWS):
        i = offset + tl.arange(0, ROWS)
        live = i < end
        j = tl.load(NEIGHBOR + i, live, 0).to(tl.int32)
        slot = tl.load(SLOTS + i, live, 0)
        rev = tl.load(EDGES + (slot ^ 1))
        w = tl.load(W + (slot // 2)[:, None] * WIDTH + c[None, :], live[:, None], 0.)
        g = tl.load(G + i[:, None] * HEADS + (c // DIM)[None, :], live[:, None], 0.) / NORM
        rg = tl.load(G + rev[:, None] * HEADS + (c // DIM)[None, :], live[:, None], 0.) / NORM
        dq += (g * tl.load(K + j[:, None] * WIDTH + c[None, :], live[:, None], 0.)) * w
        dk += (rg * tl.load(Q + j[:, None] * WIDTH + c[None, :], live[:, None], 0.)) * w
    tl.store(DQ + node * WIDTH + c, tl.sum(dq, 0))
    tl.store(DK + node * WIDTH + c, tl.sum(dk, 0))


class PairScores(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query, key, weight, sender, layout, norm):
        e = sender.numel()
        heads, dim = _heads(query, len(layout.offsets) - 1, e)
        layout.check(len(query), e, query.device)
        if (key.shape != query.shape or weight.shape != (e // 2, heads * dim)
                or not _indices(sender, e, query.device)
                or any(t.device != query.device or t.dtype != query.dtype or t.layout != torch.strided
                       for t in (key, weight))
                or not isinstance(norm, (int, float)) or not math.isfinite(norm) or norm <= 0):
            raise ValueError("Incompatible query, key, pair filters or normalization")
        q, k, w, sender = resolve_neg(query, key, weight, sender, contiguous=True)
        endpoints, edges, slots, offsets = resolve_neg(layout.endpoints, layout.edges, layout.edge_to_slot,
                                                       layout.offsets)
        out = w.new_empty((e, heads))
        rows = 1024 // (heads * dim)
        if len(w):
            _pair_scores[(triton.cdiv(len(w), rows),)](
                q, k, w, endpoints, edges, out, w, len(w), norm, False, rows, heads, dim)
        ctx.save_for_backward(q, k, w, sender, endpoints, edges, slots, offsets)
        ctx.norm, ctx.rows = norm, rows
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        q, k, w, neighbors, endpoints, edges, slots, offsets = resolve_neg(*ctx.saved_tensors, contiguous=True)
        _, heads, dim = q.shape
        rows = ctx.rows
        g = grad.resolve_neg().contiguous()
        dq, dk, dw = torch.empty_like(q), torch.empty_like(k), torch.empty_like(w)
        if len(w):
            _pair_scores[(triton.cdiv(len(w), rows),)](
                q, k, w, endpoints, edges, g, dw, len(w), ctx.norm, True, rows, heads, dim)
        if len(q):
            _node_vjp[(len(q),)](q, k, w, neighbors, slots, edges, offsets, g, dq, dk,
                                 ctx.norm, 2 * rows, heads, dim)
        return dq, dk, dw, None, None, None
