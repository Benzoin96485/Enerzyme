"""Receiver-wise sums of Tauri value vectors and spherical harmonics."""
import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable


@triton.jit
def _reduce_values(V, IDS, W, OFF, OUT, SLOTS, EDGES, REVERSE: tl.constexpr, ROWS: tl.constexpr):
    node = tl.program_id(0)
    c = tl.arange(0, 128)
    start = tl.load(OFF + node)
    end = tl.load(OFF + node + 1)
    total = tl.full((ROWS, 128), 0., tl.float32)
    for base in range(start, end, ROWS):
        e = base + tl.arange(0, ROWS)
        valid = e < end
        j = tl.load(IDS + e, valid, 0).to(tl.int32)
        if REVERSE:
            slot = tl.load(SLOTS + e, valid, 0)
            we = tl.load(EDGES + (slot ^ 1))
        else:
            we = e
        w = tl.load(W + we[:, None] * 4 + (c // 32)[None, :], valid[:, None], 0.)
        v = tl.load(V + j[:, None] * 128 + c[None, :], valid[:, None], 0.)
        total += w * v
    tl.store(OUT + node * 128 + c, tl.sum(total, 0))


@triton.jit
def _reduce_harmonics(SH, W, OFF, OUT, ROWS: tl.constexpr):
    node = tl.program_id(0)
    c = tl.arange(0, 32)
    head = (c >= 3).to(tl.int32) + (c >= 8).to(tl.int32) + (c >= 15).to(tl.int32)
    start, end = tl.load(OFF + node), tl.load(OFF + node + 1)
    total = tl.full((ROWS, 32), 0., tl.float32)
    for base in range(start, end, ROWS):
        e = base + tl.arange(0, ROWS)
        valid = (e[:, None] < end) & (c[None, :] < 24)
        w = tl.load(W + e[:, None] * 4 + head[None, :], valid, 0.)
        y = tl.load(SH + e[:, None] * 24 + c[None, :], valid, 0.)
        total += w * y
    tl.store(OUT + node * 24 + c, tl.sum(total, 0), c < 24)


@triton.jit
def _message_vjp(V, IDS, RECV, SH, WEV, GX, GY, DWI, DWE, DSH, N, ROWS: tl.constexpr):
    e = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    valid = e < N
    recv = tl.load(RECV + e, valid, 0).to(tl.int32)
    j = tl.load(IDS + e, valid, 0).to(tl.int32)
    c = tl.arange(0, 128)
    v = tl.load(V + j[:, None] * 128 + c[None, :])
    gx = tl.load(GX + recv[:, None] * 128 + c[None, :])
    heads = tl.arange(0, 4)
    wi = tl.sum(tl.reshape(v * gx, (ROWS, 4, 32)), 2)
    tl.store(DWI + e[:, None] * 4 + heads[None, :], wi, valid[:, None])

    # Four groups padded to 16 lanes; actual degree widths are 3, 5, 7 and 9.
    lane = tl.arange(0, 64)
    head, m = lane // 16, lane % 16
    index = head * (head + 2) + m
    live = valid[:, None] & (m < 2 * head + 3)[None, :]
    gy = tl.load(GY + recv[:, None] * 24 + index[None, :], live, 0.)
    sh = tl.load(SH + e[:, None] * 24 + index[None, :], live, 0.)
    w = tl.load(WEV + e[:, None] * 4 + head[None, :], live, 0.)
    we = tl.sum(tl.reshape(gy * sh, (ROWS, 4, 16)), 2)
    tl.store(DWE + e[:, None] * 4 + heads[None, :], we, valid[:, None])
    tl.store(DSH + e[:, None] * 24 + index[None, :], gy * w, live)


class WeightedMessages(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inv, angular, values, ids, receiver, harmonics, layout):
        inv, angular, values, harmonics = (x.contiguous() for x in (inv, angular, values, harmonics))
        n = len(layout.offsets) - 1
        dx = values.new_empty((n, 128))
        de = values.new_empty((n, 24))
        if n:
            _reduce_values[(n,)](values, ids, inv, layout.offsets, dx, layout.edge_to_slot,
                                 layout.edges, False, 16)
            _reduce_harmonics[(n,)](harmonics, angular, layout.offsets, de, 32)
        ctx.save_for_backward(inv, angular, values, ids, receiver, harmonics, layout.offsets,
                              layout.edge_to_slot, layout.edges)
        return dx, de

    @staticmethod
    @once_differentiable
    def backward(ctx, gx, gy):
        inv, angular, values, ids, recv, harmonics, offsets, slots, edges = ctx.saved_tensors
        gx, gy = gx.contiguous(), gy.contiguous()
        di, da, dh = (torch.empty_like(t) for t in (inv, angular, harmonics))
        if len(ids):
            _message_vjp[(triton.cdiv(len(ids), 8),)](
                values, ids, recv, harmonics, angular, gx, gy, di, da, dh, len(ids), 8)
        dv = None
        if ctx.needs_input_grad[2]:
            # Trainable-in-the-coordinate-graph values are per atom; layer zero
            # instead uses a frozen species lookup with no value derivative.
            dv = torch.empty_like(values)
            if len(dv):
                _reduce_values[(len(dv),)](gx, ids, inv, offsets, dv, slots, edges, True, 16)
        return di, da, dv, None, None, dh, None
