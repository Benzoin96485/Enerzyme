"""Reduce angular messages and their derivatives without storing vector features per edge."""

import torch
import triton
import triton.language as tl

from ..nn.guards import recompute_vjp
from .triton_support import LAUNCH_ERRORS, is_batched, requires_tensor_path, resolve_neg, toolchain_unavailable
from .gated_vector import supports_transport
from .scatter import gather_sender, scatter_sum


def _edge_kernel(*, debug=None):
    """Reuse a binary when only the divisibility of the neighbor count changes."""
    def bind(fn):
        fixed = triton.jit(fn, debug=debug)
        varying = triton.jit(fn, debug=debug, do_not_specialize=["num_edges"])

        def select(dtype, edges):
            # A singleton can fold away the edge bound. In double precision
            # that bound can affect vectorized loads and mixed derivatives.
            return varying if dtype == torch.float32 and edges > 1 else fixed

        return select

    return bind


@triton.jit
def _gate_column(feature, head_stride, F: tl.constexpr, HEAD: tl.constexpr):
    if HEAD == F:
        return feature
    else:
        return (feature // HEAD).to(tl.int64) * head_stride + feature % HEAD


@_edge_kernel(debug=True)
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


@_edge_kernel()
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


@_edge_kernel()
def _tangent(v, d, a, b, i, j, p, q, r, s, out, num_edges, N,
             vs, ds, a0, b0, ah, bh, ps, qs, r0, s0, rh, sh,
             M: tl.constexpr, F: tl.constexpr, HEAD: tl.constexpr,
             BLOCK_E: tl.constexpr, BLOCK_F: tl.constexpr):
    e = (tl.program_id(0) * BLOCK_E + tl.arange(0, BLOCK_E)).to(tl.int64)
    c = tl.arange(0, BLOCK_F)
    src = tl.load(j + e, e < num_edges, 0)
    dst = tl.load(i + e, e < num_edges, 0)
    valid = (e < num_edges) & (src >= 0) & (src < N) & (dst >= 0) & (dst < N)
    mask = valid[:, None] & (c[None, :] < F)
    if s is not None:
        sw = tl.load(s + e[:, None] * s0 + _gate_column(c, sh, F, HEAD)[None, :], mask, 0)
    if r is not None:
        rw = tl.load(r + e[:, None] * r0 + _gate_column(c, rh, F, HEAD)[None, :], mask, 0)
    if q is not None:
        aw = tl.load(a + e[:, None] * a0 + _gate_column(c, ah, F, HEAD)[None, :], mask, 0)
    if p is not None:
        bw = tl.load(b + e[:, None] * b0 + _gate_column(c, bh, F, HEAD)[None, :], mask, 0)
    for axis in tl.static_range(M):
        col = c[None, :] + axis * F
        # Accumulate only connected terms, in reverse pullback order.
        t = tl.full((BLOCK_E, BLOCK_F), 0, out.dtype.element_ty)
        if s is not None:
            t = sw * tl.load(v + src[:, None] * vs + col, mask, 0)
        if r is not None:
            t += rw * tl.load(d + e * ds + axis, valid, 0)[:, None]
        if q is not None:
            t += aw * tl.load(q + e * qs + axis, valid, 0)[:, None]
        if p is not None:
            t += bw * tl.load(p + src[:, None] * ps + col, mask, 0)
        tl.atomic_add(out + dst[:, None] * (M * F) + col, t, mask, sem="relaxed")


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


def _cuda_vjp(values, grad, needs):
    vector, direction, dir_gate, vec_gate, receiver, sender = resolve_neg(*values)
    num_nodes, components, width = vector.shape
    dv = torch.zeros_like(vector, memory_format=torch.contiguous_format) if needs[0] else None
    other = [torch.empty_like(x, memory_format=torch.contiguous_format) if needed else None
             for x, needed in zip((direction, dir_gate, vec_gate), needs[1:])]
    grid, block_e, block_f = _tiles(receiver.numel(), components, width)
    with torch.cuda.device(vector.device):
        kernel = _backward(vector.dtype, receiver.numel())
        kernel[grid](vector, direction, dir_gate, vec_gate, receiver, sender, grad.contiguous().resolve_neg(),
                     dv, *other, receiver.numel(), num_nodes, *_layout(vector, direction, dir_gate, vec_gate),
                     *needs, block_e, block_f, enable_fp_fusion=False)
    return (dv, *other)


def _torch_vjp(values, grad, needs):
    vector, direction, dir_gate, vec_gate, receiver, sender = values
    edge_grad = gather_sender(grad, receiver)
    dv = dd = da = db = None
    if needs[0]:
        src = edge_grad * vec_gate.flatten(1).unsqueeze(1)
        # An unbatched accumulator cannot be mutated under a batched VJP.
        dv = (torch.zeros_like(vector).index_add(0, sender, src) if is_batched(src)
              else scatter_sum(src, sender, vector.shape[0]))
    if needs[1]:
        dd = (edge_grad * dir_gate.flatten(1).unsqueeze(1)).sum(-1)
    if needs[2]:
        da = (edge_grad * direction.unsqueeze(-1)).sum(1).reshape_as(dir_gate)
    if needs[3]:
        db = (edge_grad * gather_sender(vector, sender)).sum(1).reshape_as(vec_gate)
    return dv, dd, da, db


def _mixed(values, grad, probes, needs, trial, budget):
    """Use the partner probe in each bilinear pullback and sum the four terms of d(grad)."""
    if (torch.is_grad_enabled() or torch.are_deterministic_algorithms_enabled() or torch.is_autocast_enabled()
            or requires_tensor_path(*values, grad, *probes) or not _packed(*values)):
        return
    partners = tuple(p if p is not None else v for v, p in zip(values, probes))
    if any(type(p) not in (torch.Tensor, torch.nn.Parameter)
           or p.shape != v.shape or p.dtype != v.dtype or p.device != v.device
           for p, v in zip(partners, values)):
        return
    if not _packed(*partners, *values[4:]) or not _fits((*values, *probes), budget, trial=trial):
        return
    # v pairs with b and d with a. A missing probe disconnects its partner.
    # Replacing it by zero would expose unrelated nonfinite inputs.
    vjp = tuple(need and p is not None for need, p in zip(needs, reversed(probes)))
    result = (None,) * 4
    if any(vjp):
        result = _cuda_vjp((*partners, *values[4:]), grad, vjp)
    dg = None
    if needs[6] and any(p is not None for p in probes):
        v, d, a, b, i, j, *directions = resolve_neg(*values, *probes)
        layout = _layout(*(x if p is None else p for x, p in zip((v, d, a, b), directions)))
        dg = torch.zeros_like(v, memory_format=torch.contiguous_format)
        grid, be, bf = _tiles(i.numel(), v.size(1), v.size(2))
        with torch.cuda.device(v.device):
            kernel = _tangent(v.dtype, i.numel())
            kernel[grid](v, d, a, b, i, j, *directions, dg, i.numel(), len(v),
                         *_layout(v, d, a, b)[:6], *layout, be, bf, enable_fp_fusion=False)
    return *result, None, None, dg, None


class _TransportVJP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, vector, direction, dir_gate, vec_gate, receiver, sender, grad, control):
        ctx.control = control
        values = (vector, direction, dir_gate, vec_gate, receiver, sender)
        ctx.save_for_backward(*values, grad)
        ctx.set_materialize_grads(False)
        needs = ctx.needs_input_grad[:4]
        result = _cuda_vjp(values, grad, needs)
        if not grad.requires_grad:
            # Each partial depends only on its bilinear partner (v,b) or (d,a).
            ctx.mark_non_differentiable(*(x for x, active in zip(result, reversed(needs))
                                          if x is not None and not active))
        return result

    @staticmethod
    def backward(ctx, *probes):
        *values, grad = ctx.saved_tensors
        trial, budget = ctx.control
        try:
            result = _mixed(values, grad, probes, ctx.needs_input_grad, trial, budget)
            if result is not None:
                return result
        except LAUNCH_ERRORS as error:
            if not toolchain_unavailable(error):
                raise
        trial.decline()
        v, d, a, b, receiver, sender = values
        needs = tuple(p is not None for p in probes)

        def pullback(v, d, a, b, g):
            return _torch_vjp((v, d, a, b, receiver, sender), g, needs)

        dv, dd, da, db, dg = recompute_vjp(pullback, (v, d, a, b, grad), probes)
        return dv, dd, da, db, None, None, dg, None


def _fits(values, budget, *, trial=None):
    from ..fusion_cost import BackendTrial

    vector = values[0]
    size = sum(t.numel() * t.element_size() for t in values if t is not None and t.is_neg())
    if trial is not None or torch.is_grad_enabled() and any(t.requires_grad for t in values[:4]):
        size += vector.numel() * vector.element_size()  # potentially strided upstream
    required = (trial or BackendTrial("recipe_contractions")).workspace(size)
    return required <= budget


class _GatedVectorSum(torch.autograd.Function):
    @staticmethod
    def forward(ctx, vector, direction, dir_gate, vec_gate, receiver, sender, budget):
        ctx.budget = budget
        if budget is not None:
            from ..fusion_cost import BackendTrial

            ctx.trial = BackendTrial("recipe_contractions")
        ctx.save_for_backward(vector, direction, dir_gate, vec_gate, receiver, sender)
        vector, direction, dir_gate, vec_gate, receiver, sender = resolve_neg(
            vector, direction, dir_gate, vec_gate, receiver, sender
        )
        num_nodes, components, width = vector.shape
        out = torch.zeros_like(vector, memory_format=torch.contiguous_format)
        grid, block_e, block_f = _tiles(receiver.numel(), components, width)
        with torch.cuda.device(vector.device):
            kernel = _forward(vector.dtype, receiver.numel())
            kernel[grid](vector, direction, dir_gate, vec_gate, receiver, sender, out,
                         receiver.numel(), num_nodes, *_layout(vector, direction, dir_gate, vec_gate),
                         block_e, block_f, enable_fp_fusion=False)
        return out

    @staticmethod
    def backward(ctx, grad):
        values = ctx.saved_tensors
        vector, _, dir_gate = values[:3]
        needs = ctx.needs_input_grad[:4]
        higher = torch.is_grad_enabled()
        key = (vector.device, vector.dtype, *vector.shape[1:], dir_gate.shape[-1])
        allowed = not higher if ctx.budget is None else _fits(values, ctx.budget, trial=ctx.trial)
        if (allowed and not torch.are_deterministic_algorithms_enabled() and not torch.is_autocast_enabled()
                and key not in _failed and not requires_tensor_path(grad, *values) and _packed(*values)):
            try:
                if higher:
                    result = _TransportVJP.apply(*values, grad, (ctx.trial, ctx.budget))
                else:
                    result = _cuda_vjp(values, grad, needs)
                return (*result, None, None, None)
            except LAUNCH_ERRORS as error:
                if not toolchain_unavailable(error):
                    raise
                _failed.add(key)
        if ctx.budget is not None:
            ctx.trial.decline()
        return (*_torch_vjp(values, grad, needs), None, None, None)


def fused_sum(vector, direction, dir_gate, vec_gate, receiver, sender, num_nodes, *, budget=None):
    if vector.ndim != 3 or dir_gate.ndim not in (2, 3) or not vector.is_cuda:
        return None
    nodes, components, width = vector.shape
    edges = receiver.numel()
    key = (vector.device, vector.dtype, components, width, dir_gate.shape[-1])
    values = (vector, direction, dir_gate, vec_gate, receiver, sender)
    if (key in _failed or not supports_transport(components, width) or nodes != num_nodes
            or not 0 < edges < 2**31 or vector.dtype not in (torch.float32, torch.float64)
            or direction.shape != (edges, components) or dir_gate.shape[0] != edges or dir_gate.numel() != edges * width
            or vec_gate.shape != dir_gate.shape or receiver.shape != (edges,) or sender.shape != receiver.shape
            or not all(t.device == vector.device for t in (direction, dir_gate, vec_gate, receiver, sender))
            or not all(t.dtype == vector.dtype for t in (direction, dir_gate, vec_gate))
            or receiver.dtype != torch.long or sender.dtype != torch.long
            or requires_tensor_path(*values) or not _packed(*values)):
        return None
    if budget is not None and not _fits(values, budget):
        return None
    try:
        return _GatedVectorSum.apply(*values, budget)
    except LAUNCH_ERRORS as error:
        if not toolchain_unavailable(error):
            raise
        _failed.add(key)
        return None
