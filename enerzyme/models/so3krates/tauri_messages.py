"""Receiver-wise sums of Tauri value vectors and spherical harmonics."""
import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from ..mp.ops.triton_support import resolve_neg
from .tauri_attention import _heads, _indices


@triton.jit
def _reduce_values(V, IDS, W, OFF, OUT, SLOTS, EDGES, REVERSE: tl.constexpr,
                   ROWS: tl.constexpr, HEADS: tl.constexpr, DIM: tl.constexpr):
    node = tl.program_id(0)
    WIDTH: tl.constexpr = HEADS * DIM
    c = tl.arange(0, WIDTH)
    start = tl.load(OFF + node)
    end = tl.load(OFF + node + 1)
    total = tl.full((ROWS, WIDTH), 0., tl.float32)
    for base in range(start, end, ROWS):
        e = base + tl.arange(0, ROWS)
        valid = e < end
        j = tl.load(IDS + e, valid, 0).to(tl.int32)
        if REVERSE:
            slot = tl.load(SLOTS + e, valid, 0)
            we = tl.load(EDGES + (slot ^ 1))
        else:
            we = e
        w = tl.load(W + we[:, None] * HEADS + (c // DIM)[None, :], valid[:, None], 0.)
        v = tl.load(V + j[:, None] * WIDTH + c[None, :], valid[:, None], 0.)
        total += w * v
    tl.store(OUT + node * WIDTH + c, tl.sum(total, 0))


@triton.jit
def _reduce_harmonics(SH, W, OFF, OUT, ROWS: tl.constexpr, HEADS: tl.constexpr):
    node = tl.program_id(0)
    # Degree-major layout, with consecutive complete copies of each degree.
    COPIES: tl.constexpr = HEADS // 4
    c = tl.arange(0, 32 * COPIES)
    head = ((c >= 3 * COPIES).to(tl.int32) + (c >= 8 * COPIES).to(tl.int32)
            + (c >= 15 * COPIES).to(tl.int32))
    for copy in tl.static_range(1, COPIES):
        head += (c >= 3 * copy).to(tl.int32) + (c >= 3 * COPIES + 5 * copy).to(tl.int32)
        head += (c >= 8 * COPIES + 7 * copy).to(tl.int32) + (c >= 15 * COPIES + 9 * copy).to(tl.int32)
    start, end = tl.load(OFF + node), tl.load(OFF + node + 1)
    total = tl.full((ROWS, 32 * COPIES), 0., tl.float32)
    for base in range(start, end, ROWS):
        e = base + tl.arange(0, ROWS)
        valid = (e[:, None] < end) & (c[None, :] < 24 * COPIES)
        w = tl.load(W + e[:, None] * HEADS + head[None, :], valid, 0.)
        y = tl.load(SH + e[:, None] * (24 * COPIES) + c[None, :], valid, 0.)
        total += w * y
    tl.store(OUT + node * (24 * COPIES) + c, tl.sum(total, 0), c < 24 * COPIES)


@triton.jit
def _message_vjp(V, IDS, RECV, SH, WEV, GX, GY, DWI, DWE, DSH, N,
                 ROWS: tl.constexpr, HEADS: tl.constexpr, DIM: tl.constexpr):
    e = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    valid = e < N
    recv = tl.load(RECV + e, valid, 0).to(tl.int32)
    j = tl.load(IDS + e, valid, 0).to(tl.int32)
    WIDTH: tl.constexpr = HEADS * DIM
    c = tl.arange(0, WIDTH)
    v = tl.load(V + j[:, None] * WIDTH + c[None, :])
    gx = tl.load(GX + recv[:, None] * WIDTH + c[None, :])
    heads = tl.arange(0, HEADS)
    wi = tl.sum(tl.reshape(v * gx, (ROWS, HEADS, DIM)), 2)
    tl.store(DWI + e[:, None] * HEADS + heads[None, :], wi, valid[:, None])

    # Each head has 2l+1 magnetic components, padded to 16 reduction lanes.
    COPIES: tl.constexpr = HEADS // 4
    lane = tl.arange(0, 16 * HEADS)
    head, m = lane // 16, lane % 16
    degree, copy = head // COPIES, head % COPIES
    size = 2 * degree + 3
    index = COPIES * degree * (degree + 2) + copy * size + m
    live = valid[:, None] & (m < size)[None, :]
    gy = tl.load(GY + recv[:, None] * (24 * COPIES) + index[None, :], live, 0.)
    sh = tl.load(SH + e[:, None] * (24 * COPIES) + index[None, :], live, 0.)
    w = tl.load(WEV + e[:, None] * HEADS + head[None, :], live, 0.)
    we = tl.sum(tl.reshape(gy * sh, (ROWS, HEADS, 16)), 2)
    tl.store(DWE + e[:, None] * HEADS + heads[None, :], we, valid[:, None])
    tl.store(DSH + e[:, None] * (24 * COPIES) + index[None, :], gy * w, live)


class WeightedMessages(torch.autograd.Function):
    """Reduce per-node values or a frozen species table, plus degree-major harmonics."""

    @staticmethod
    def forward(ctx, inv, angular, values, ids, receiver, harmonics, layout):
        n, e = len(layout.offsets) - 1, ids.numel()
        heads, dim = _heads(values, n, e)
        layout.check(n, e, values.device)
        if (inv.shape != (e, heads) or angular.shape != (e, heads) or harmonics.shape != (e, 6 * heads)
                or (e and not len(values)) or (values.requires_grad and len(values) != n)
                or not _indices(ids, e, values.device) or not _indices(receiver, e, values.device)
                or any(x.device != values.device or x.dtype != values.dtype or x.layout != torch.strided
                       for x in (inv, angular, harmonics))):
            raise ValueError("Incompatible per-node values, frozen species table, attention or harmonics")
        inv, angular, values, harmonics, ids, receiver = resolve_neg(
            inv, angular, values, harmonics, ids, receiver, contiguous=True)
        offsets, slots, edges = resolve_neg(layout.offsets, layout.edge_to_slot, layout.edges)
        dx = values.new_empty((n, heads * dim))
        de = values.new_empty((n, harmonics.shape[1]))
        rows = 1024 // (heads * dim)
        if n:
            _reduce_values[(n,)](values, ids, inv, offsets, dx, slots, edges, False, 2 * rows, heads, dim)
            _reduce_harmonics[(n,)](harmonics, angular, offsets, de, 4 * rows, heads)
        ctx.save_for_backward(inv, angular, values, ids, receiver, harmonics, offsets, slots, edges)
        ctx.rows = rows
        return dx, de

    @staticmethod
    @once_differentiable
    def backward(ctx, gx, gy):
        inv, angular, values, ids, recv, harmonics, offsets, slots, edges = resolve_neg(
            *ctx.saved_tensors, contiguous=True)
        _, heads, dim = values.shape
        rows = ctx.rows
        gx, gy = resolve_neg(gx, gy, contiguous=True)
        di, da, dh = (torch.empty_like(t) for t in (inv, angular, harmonics))
        if len(ids):
            _message_vjp[(triton.cdiv(len(ids), rows),)](
                values, ids, recv, harmonics, angular, gx, gy, di, da, dh, len(ids), rows, heads, dim)
        dv = None
        if ctx.needs_input_grad[2]:
            # Trainable values use the sender IDs of this reciprocal graph.
            # A frozen species lookup needs no derivative into the table.
            dv = torch.empty_like(values)
            if len(dv):
                _reduce_values[(len(dv),)](gx, ids, inv, offsets, dv, slots, edges, True, 2 * rows, heads, dim)
        return di, da, dv, None, None, dh, None
