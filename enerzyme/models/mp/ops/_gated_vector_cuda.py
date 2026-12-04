"""Fused CUDA molecular-dynamics reduction without materializing per-edge vector features."""
import torch
import triton
import triton.language as tl

from .triton_support import LAUNCH_ERRORS, toolchain_unavailable
from .scatter import gather_sender, scatter_sum


@triton.jit
def _forward(vector, direction, dir_gate, vec_gate, receiver, sender, out, num_edges, num_nodes,
             dir_stride, vec_stride, F: tl.constexpr, BLOCK_E: tl.constexpr, BLOCK_F: tl.constexpr):
    edge = (tl.program_id(0) * BLOCK_E + tl.arange(0, BLOCK_E)).to(tl.int64)
    feature = tl.arange(0, BLOCK_F)
    src = tl.load(sender + edge, edge < num_edges, 0)
    dst = tl.load(receiver + edge, edge < num_edges, 0)
    endpoints_valid = (src >= 0) & (src < num_nodes) & (dst >= 0) & (dst < num_nodes)
    tl.device_assert((edge >= num_edges) | endpoints_valid, "edge endpoint outside node features")
    valid = (edge < num_edges) & endpoints_valid
    mask = valid[:, None] & (feature[None, :] < F)
    src_offset = src[:, None] * (3 * F) + feature[None, :]
    dst_offset = dst[:, None] * (3 * F) + feature[None, :]
    a = tl.load(dir_gate + edge[:, None] * dir_stride + feature[None, :], mask, 0)
    b = tl.load(vec_gate + edge[:, None] * vec_stride + feature[None, :], mask, 0)
    for axis in tl.static_range(3):
        u = tl.load(direction + edge * 3 + axis, valid, 0)
        v = tl.load(vector + src_offset + axis * F, mask, 0)
        tl.atomic_add(out + dst_offset + axis * F, a * u[:, None] + b * v, mask, sem="relaxed")


@triton.jit
def _backward(vector, direction, dir_gate, vec_gate, receiver, sender, grad, grad_v, grad_d,
              grad_a, grad_b, num_edges, num_nodes, dir_stride, vec_stride, F: tl.constexpr,
              NEED_V: tl.constexpr, NEED_D: tl.constexpr, NEED_A: tl.constexpr, NEED_B: tl.constexpr,
              BLOCK_E: tl.constexpr, BLOCK_F: tl.constexpr):
    edge = (tl.program_id(0) * BLOCK_E + tl.arange(0, BLOCK_E)).to(tl.int64)
    feature = tl.arange(0, BLOCK_F)
    src = tl.load(sender + edge, edge < num_edges, 0)
    dst = tl.load(receiver + edge, edge < num_edges, 0)
    valid = (edge < num_edges) & (src >= 0) & (src < num_nodes) & (dst >= 0) & (dst < num_nodes)
    mask = valid[:, None] & (feature[None, :] < F)
    src_offset = src[:, None] * (3 * F) + feature[None, :]
    dst_offset = dst[:, None] * (3 * F) + feature[None, :]
    if NEED_D:
        a = tl.load(dir_gate + edge[:, None] * dir_stride + feature[None, :], mask, 0)
    if NEED_V:
        b = tl.load(vec_gate + edge[:, None] * vec_stride + feature[None, :], mask, 0)
    da = tl.full((BLOCK_E, BLOCK_F), 0, grad.dtype.element_ty)
    db = tl.full((BLOCK_E, BLOCK_F), 0, grad.dtype.element_ty)
    for axis in tl.static_range(3):
        dy = tl.load(grad + dst_offset + axis * F, mask, 0)
        if NEED_A:
            u = tl.load(direction + edge * 3 + axis, valid, 0)
            da += dy * u[:, None]
        if NEED_B:
            v = tl.load(vector + src_offset + axis * F, mask, 0)
            db += dy * v
        if NEED_V:
            tl.atomic_add(grad_v + src_offset + axis * F, dy * b, mask, sem="relaxed")
        if NEED_D:
            tl.store(grad_d + edge * 3 + axis, tl.sum(dy * a, axis=1), valid)
    if NEED_A:
        tl.store(grad_a + edge[:, None] * F + feature[None, :], da, mask)
    if NEED_B:
        tl.store(grad_b + edge[:, None] * F + feature[None, :], db, mask)


_failed = set()


class _GatedVectorSum(torch.autograd.Function):
    @staticmethod
    def forward(ctx, vector, direction, dir_gate, vec_gate, receiver, sender):
        ctx.save_for_backward(vector, direction, dir_gate, vec_gate, receiver, sender)
        num_nodes, _, width = vector.shape
        out = torch.zeros_like(vector)
        grid = (triton.cdiv(receiver.numel(), 8),)
        with torch.cuda.device(vector.device):
            _forward[grid](vector, direction, dir_gate, vec_gate, receiver, sender, out,
                           receiver.numel(), num_nodes, dir_gate.stride(0), vec_gate.stride(0),
                           width, 8, triton.next_power_of_2(width), enable_fp_fusion=False, debug=True)
        return out

    @staticmethod
    def backward(ctx, grad):
        vector, direction, dir_gate, vec_gate, receiver, sender = ctx.saved_tensors
        num_nodes, _, width = vector.shape
        higher = torch.is_grad_enabled()
        key = (vector.device, vector.dtype, width)
        if not higher and not torch.are_deterministic_algorithms_enabled() and key not in _failed:
            dv = torch.zeros_like(vector) if ctx.needs_input_grad[0] else None
            # The two gates can be strided slices of one wider radial filter.
            other = [torch.empty_like(x, memory_format=torch.contiguous_format) if needed else None
                     for x, needed in zip((direction, dir_gate, vec_gate), ctx.needs_input_grad[1:4])]
            grid = (triton.cdiv(receiver.numel(), 8),)
            try:
                with torch.cuda.device(vector.device):
                    _backward[grid](vector, direction, dir_gate, vec_gate, receiver, sender,
                                    grad.contiguous(), dv, *other, receiver.numel(), num_nodes,
                                    dir_gate.stride(0), vec_gate.stride(0), width,
                                    *ctx.needs_input_grad[:4], 8, triton.next_power_of_2(width),
                                    enable_fp_fusion=False)
                return (dv, *other, None, None)
            except LAUNCH_ERRORS as error:
                if not toolchain_unavailable(error):
                    raise
                _failed.add(key)
        # Keep these partial derivatives differentiable when training on forces.
        edge_grad = gather_sender(grad, receiver)
        dv = dd = da = db = None
        if ctx.needs_input_grad[0]:
            dv = scatter_sum(edge_grad * vec_gate.unsqueeze(1), sender, num_nodes)
        if ctx.needs_input_grad[1]:
            dd = (edge_grad * dir_gate.unsqueeze(1)).sum(-1)
        if ctx.needs_input_grad[2]:
            da = (edge_grad * direction.unsqueeze(-1)).sum(1)
        if ctx.needs_input_grad[3]:
            db = (edge_grad * gather_sender(vector, sender)).sum(1)
        return dv, dd, da, db, None, None


def fused_sum(vector, direction, dir_gate, vec_gate, receiver, sender, num_nodes):
    width = vector.shape[-1]
    edges = receiver.numel()
    key = (vector.device, vector.dtype, width)
    if (key in _failed or not 0 < width <= 256 or vector.shape != (num_nodes, 3, width)
            or direction.shape != (edges, 3) or dir_gate.shape != (edges, width)
            or vec_gate.shape != dir_gate.shape or receiver.shape != (edges,) or sender.shape != receiver.shape
            or not all(t.device == vector.device for t in (direction, dir_gate, vec_gate, receiver, sender))
            or not all(t.dtype == vector.dtype for t in (direction, dir_gate, vec_gate))
            or receiver.dtype != torch.long or sender.dtype != torch.long
            or not all(t.is_contiguous() for t in (vector, direction, receiver, sender))
            or dir_gate.stride(-1) != 1 or vec_gate.stride(-1) != 1):
        return None
    try:
        return _GatedVectorSum.apply(vector, direction, dir_gate, vec_gate, receiver, sender)
    except LAUNCH_ERRORS as error:
        if not toolchain_unavailable(error):
            raise
        _failed.add(key)
        return None
