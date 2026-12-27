"""Fused CUDA molecular-dynamics reduction without materializing per-edge vector features."""
import torch
import triton
import triton.language as tl

from .triton_support import LAUNCH_ERRORS, resolve_neg, toolchain_unavailable
from .scatter import gather_sender, scatter_sum


@triton.jit
def _gate_column(feature, head_stride, F: tl.constexpr, HEAD: tl.constexpr):
    if HEAD == F:
        return feature
    else:
        return (feature // HEAD) * head_stride + feature % HEAD


@triton.jit
def _forward(vector, direction, dir_gate, vec_gate, receiver, sender, out, num_edges, num_nodes,
             vector_stride, direction_stride, dir_stride, vec_stride, dir_head_stride, vec_head_stride,
             M: tl.constexpr, F: tl.constexpr, HEAD: tl.constexpr, BLOCK_E: tl.constexpr, BLOCK_F: tl.constexpr):
    edge = (tl.program_id(0) * BLOCK_E + tl.arange(0, BLOCK_E)).to(tl.int64)
    feature = tl.arange(0, BLOCK_F)
    src = tl.load(sender + edge, edge < num_edges, 0)
    dst = tl.load(receiver + edge, edge < num_edges, 0)
    endpoints_valid = (src >= 0) & (src < num_nodes) & (dst >= 0) & (dst < num_nodes)
    tl.device_assert((edge >= num_edges) | endpoints_valid, "edge endpoint outside node features")
    valid = (edge < num_edges) & endpoints_valid
    mask = valid[:, None] & (feature[None, :] < F)
    src_offset = src[:, None] * vector_stride + feature[None, :]
    dst_offset = dst[:, None] * (M * F) + feature[None, :]
    column_a = _gate_column(feature, dir_head_stride, F, HEAD)
    column_b = _gate_column(feature, vec_head_stride, F, HEAD)
    a = tl.load(dir_gate + edge[:, None] * dir_stride + column_a[None, :], mask, 0)
    b = tl.load(vec_gate + edge[:, None] * vec_stride + column_b[None, :], mask, 0)
    for axis in tl.static_range(M):
        u = tl.load(direction + edge * direction_stride + axis, valid, 0)
        v = tl.load(vector + src_offset + axis * F, mask, 0)
        tl.atomic_add(out + dst_offset + axis * F, a * u[:, None] + b * v, mask, sem="relaxed")


@triton.jit
def _backward(vector, direction, dir_gate, vec_gate, receiver, sender, grad, grad_v, grad_d,
              grad_a, grad_b, num_edges, num_nodes,
              vector_stride, direction_stride, dir_stride, vec_stride, dir_head_stride, vec_head_stride,
              M: tl.constexpr, F: tl.constexpr, HEAD: tl.constexpr,
              NEED_V: tl.constexpr, NEED_D: tl.constexpr, NEED_A: tl.constexpr, NEED_B: tl.constexpr,
              BLOCK_E: tl.constexpr, BLOCK_F: tl.constexpr):
    edge = (tl.program_id(0) * BLOCK_E + tl.arange(0, BLOCK_E)).to(tl.int64)
    feature = tl.arange(0, BLOCK_F)
    src = tl.load(sender + edge, edge < num_edges, 0)
    dst = tl.load(receiver + edge, edge < num_edges, 0)
    valid = (edge < num_edges) & (src >= 0) & (src < num_nodes) & (dst >= 0) & (dst < num_nodes)
    mask = valid[:, None] & (feature[None, :] < F)
    src_offset = src[:, None] * vector_stride + feature[None, :]
    dst_offset = dst[:, None] * (M * F) + feature[None, :]
    if NEED_D:
        column_a = _gate_column(feature, dir_head_stride, F, HEAD)
        a = tl.load(dir_gate + edge[:, None] * dir_stride + column_a[None, :], mask, 0)
    if NEED_V:
        column_b = _gate_column(feature, vec_head_stride, F, HEAD)
        b = tl.load(vec_gate + edge[:, None] * vec_stride + column_b[None, :], mask, 0)
    da = tl.full((BLOCK_E, BLOCK_F), 0, grad.dtype.element_ty)
    db = tl.full((BLOCK_E, BLOCK_F), 0, grad.dtype.element_ty)
    for axis in tl.static_range(M):
        dy = tl.load(grad + dst_offset + axis * F, mask, 0)
        if NEED_A:
            u = tl.load(direction + edge * direction_stride + axis, valid, 0)
            da += dy * u[:, None]
        if NEED_B:
            v = tl.load(vector + src_offset + axis * F, mask, 0)
            db += dy * v
        if NEED_V:
            grad_offset = src[:, None] * (M * F) + feature[None, :]
            tl.atomic_add(grad_v + grad_offset + axis * F, dy * b, mask, sem="relaxed")
        if NEED_D:
            tl.store(grad_d + edge * M + axis, tl.sum(dy * a, axis=1), valid)
    if NEED_A:
        tl.store(grad_a + edge[:, None] * F + feature[None, :], da, mask)
    if NEED_B:
        tl.store(grad_b + edge[:, None] * F + feature[None, :], db, mask)


_failed = set()


def _layout(vector, direction, dir_gate, vec_gate):
    # All writes are contiguous. Inputs may be slices of packed node states,
    # radial filters or per-head projections with a padded head stride.
    return (vector.stride(0), direction.stride(0), dir_gate.stride(0), vec_gate.stride(0),
            dir_gate.stride(-2), vec_gate.stride(-2), vector.shape[1], vector.shape[2], dir_gate.shape[-1])


def _tiles(edges, components, width):
    block_f = triton.next_power_of_2(width)
    # The eight-component pullback keeps both gate gradients in registers.
    # Limit the tile for wide channels to avoid spilling those accumulators.
    block_e = min(8, 512 // block_f) if components == 8 else 8
    return (triton.cdiv(edges, block_e),), block_e, block_f


def _packed(vector, direction, dir_gate, vec_gate, receiver, sender):
    return (receiver.is_contiguous() and sender.is_contiguous()
            and vector.stride()[1:] == (vector.shape[-1], 1) and direction.stride(-1) == 1
            and dir_gate.stride(-1) == 1 and vec_gate.stride(-1) == 1)


class _GatedVectorSum(torch.autograd.Function):
    @staticmethod
    def forward(ctx, vector, direction, dir_gate, vec_gate, receiver, sender):
        ctx.save_for_backward(vector, direction, dir_gate, vec_gate, receiver, sender)
        vector, direction, dir_gate, vec_gate, receiver, sender = resolve_neg(
            vector, direction, dir_gate, vec_gate, receiver, sender
        )
        num_nodes, components, width = vector.shape
        out = torch.zeros_like(vector, memory_format=torch.contiguous_format)
        grid, block_e, block_f = _tiles(receiver.numel(), components, width)
        with torch.cuda.device(vector.device):
            _forward[grid](vector, direction, dir_gate, vec_gate, receiver, sender, out,
                           receiver.numel(), num_nodes, *_layout(vector, direction, dir_gate, vec_gate),
                           block_e, block_f, enable_fp_fusion=False, debug=True)
        return out

    @staticmethod
    def backward(ctx, grad):
        values = ctx.saved_tensors
        vector, direction, dir_gate, vec_gate, receiver, sender = values
        num_nodes, components, width = vector.shape
        higher = torch.is_grad_enabled()
        key = (vector.device, vector.dtype, components, width, dir_gate.shape[-1])
        if (not higher and not torch.are_deterministic_algorithms_enabled() and key not in _failed
                and _packed(*values)):
            vector, direction, dir_gate, vec_gate, receiver, sender = resolve_neg(*values)
            dv = torch.zeros_like(vector, memory_format=torch.contiguous_format) if ctx.needs_input_grad[0] else None
            # The two gates can be strided slices of one wider radial filter.
            other = [torch.empty_like(x, memory_format=torch.contiguous_format) if needed else None
                     for x, needed in zip((direction, dir_gate, vec_gate), ctx.needs_input_grad[1:4])]
            grid, block_e, block_f = _tiles(receiver.numel(), components, width)
            try:
                with torch.cuda.device(vector.device):
                    _backward[grid](vector, direction, dir_gate, vec_gate, receiver, sender,
                                    grad.contiguous().resolve_neg(), dv, *other, receiver.numel(), num_nodes,
                                    *_layout(vector, direction, dir_gate, vec_gate),
                                    *ctx.needs_input_grad[:4], block_e, block_f,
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
            dv = scatter_sum(edge_grad * vec_gate.flatten(1).unsqueeze(1), sender, num_nodes)
        if ctx.needs_input_grad[1]:
            dd = (edge_grad * dir_gate.flatten(1).unsqueeze(1)).sum(-1)
        if ctx.needs_input_grad[2]:
            da = (edge_grad * direction.unsqueeze(-1)).sum(1).reshape_as(dir_gate)
        if ctx.needs_input_grad[3]:
            db = (edge_grad * gather_sender(vector, sender)).sum(1).reshape_as(vec_gate)
        return dv, dd, da, db, None, None


def fused_sum(vector, direction, dir_gate, vec_gate, receiver, sender, num_nodes):
    if vector.ndim != 3 or dir_gate.ndim not in (2, 3) or not vector.is_cuda:
        return None
    nodes, components, width = vector.shape
    edges = receiver.numel()
    key = (vector.device, vector.dtype, components, width, dir_gate.shape[-1])
    if (key in _failed or not 0 < width <= 256 or components not in (3, 8) or nodes != num_nodes
            or not edges or vector.dtype not in (torch.float32, torch.float64)
            or direction.shape != (edges, components) or dir_gate.shape[0] != edges or dir_gate.numel() != edges * width
            or vec_gate.shape != dir_gate.shape or receiver.shape != (edges,) or sender.shape != receiver.shape
            or not all(t.device == vector.device for t in (direction, dir_gate, vec_gate, receiver, sender))
            or not all(t.dtype == vector.dtype for t in (direction, dir_gate, vec_gate))
            or receiver.dtype != torch.long or sender.dtype != torch.long
            or not _packed(vector, direction, dir_gate, vec_gate, receiver, sender)):
        return None
    try:
        return _GatedVectorSum.apply(vector, direction, dir_gate, vec_gate, receiver, sender)
    except LAUNCH_ERRORS as error:
        if not toolchain_unavailable(error):
            raise
        _failed.add(key)
        return None
