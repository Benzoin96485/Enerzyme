"""Fused sender gather and per-edge radial weighting for large CUDA MD graphs."""

import torch

from ..ops import scatter_sum
from ..ops.triton_support import LAUNCH_ERRORS, requires_tensor_path, resolve_neg, toolchain_unavailable

try:
    import triton
    import triton.language as tl
except ImportError:  # optional CUDA toolchain
    triton = None

_unavailable = set()


if triton is not None:
    @triton.jit
    def _node_offset(index, edge, channel, edges, nodes, F: tl.constexpr, WRAP: tl.constexpr):
        node = tl.load(index + edge, mask=edge < edges, other=0).to(tl.int64)
        if WRAP:
            node = tl.where(node < 0, node + nodes, node)
        valid = (node >= 0) & (node < nodes)
        tl.device_assert(valid, "node index outside the feature matrix")
        return node[:, None] * F + channel[None, :], valid[:, None]

    @triton.jit(debug=True)
    def _sender_weight(x, weight, envelope, sender, receiver, out, edges, nodes,
                       F: tl.constexpr, BF: tl.constexpr, BE: tl.constexpr,
                       SCALED: tl.constexpr, WRAP: tl.constexpr, REDUCE: tl.constexpr):
        edge = tl.program_id(0).to(tl.int64) * BE + tl.arange(0, BE)
        channel = tl.arange(0, BF)
        active = (edge[:, None] < edges) & (channel[None, :] < F)
        source, valid = _node_offset(sender, edge, channel, edges, nodes, F, WRAP)
        offset = edge[:, None] * F + channel[None, :]
        w = tl.load(weight + offset, mask=active, other=0.0)
        if SCALED:
            scale = tl.load(envelope + edge, mask=edge < edges, other=0.0)
            w = w * scale[:, None]
        h = tl.load(x + source, mask=active & valid, other=0.0)
        if REDUCE:
            target, valid_target = _node_offset(receiver, edge, channel, edges, nodes, F, False)
            tl.atomic_add(out + target, h * w, mask=active & valid_target, sem="relaxed")
        else:
            tl.store(out + offset, h * w, mask=active)

    @triton.jit(debug=True)
    def _sender_weight_grad(grad, x, weight, envelope, sender, receiver, dx, dw, ds, edges, nodes,
                            F: tl.constexpr, BF: tl.constexpr, BE: tl.constexpr,
                            SCALED: tl.constexpr, WRAP: tl.constexpr, REDUCE: tl.constexpr, NEED_X: tl.constexpr,
                            NEED_W: tl.constexpr, NEED_S: tl.constexpr):
        edge = tl.program_id(0).to(tl.int64) * BE + tl.arange(0, BE)
        channel = tl.arange(0, BF)
        active = (edge[:, None] < edges) & (channel[None, :] < F)
        source, valid = _node_offset(sender, edge, channel, edges, nodes, F, WRAP)
        source_active = active & valid
        offset = edge[:, None] * F + channel[None, :]
        if REDUCE:
            target, valid_target = _node_offset(receiver, edge, channel, edges, nodes, F, False)
            g = tl.load(grad + target, mask=active & valid_target, other=0.0)
        else:
            g = tl.load(grad + offset, mask=active, other=0.0)
        if SCALED:
            scale = tl.load(envelope + edge, mask=edge < edges, other=0.0)
        if NEED_X or NEED_S:
            w = tl.load(weight + offset, mask=active, other=0.0)
        if NEED_W or NEED_S:
            h = tl.load(x + source, mask=source_active, other=0.0)
            weighted_grad = g * h
            if NEED_S:
                tl.store(ds + edge, tl.sum(weighted_grad * w, axis=1), mask=edge < edges)
            if NEED_W:
                if SCALED:
                    weighted_grad = weighted_grad * scale[:, None]
                tl.store(dw + offset, weighted_grad, mask=active)
        if NEED_X:
            if SCALED:
                w = w * scale[:, None]
            tl.atomic_add(dx + source, g * w, mask=source_active, sem="relaxed")


def _native(x, weight, sender, envelope, wrap, receiver):
    weighted = weight if envelope is None else weight * envelope
    source = x[sender.resolve_neg()] if wrap else x.index_select(0, sender)
    messages = source * weighted
    return messages if receiver is None else scatter_sum(messages, receiver, x.size(0))


def _native_grad(x, weight, sender, envelope, wrap, receiver, grad, needs):
    # Explicit partial derivatives retain the graph when force derivatives are requested.
    if receiver is not None:
        grad = grad.index_select(0, receiver)
    if wrap:
        sender = torch.where(sender < 0, sender + x.shape[0], sender)
    dx = dw = ds = None
    if needs[0]:
        w = weight if envelope is None else weight * envelope
        dx = torch.zeros_like(x).index_add(0, sender, grad * w)
    if needs[1] or needs[3]:
        weighted_grad = grad * x.index_select(0, sender)
        if needs[1]:
            dw = weighted_grad if envelope is None else weighted_grad * envelope
        if needs[3]:
            ds = (weighted_grad * weight).sum(dim=1, keepdim=True)
    return dx, dw, None, ds, None, None


class _FilteredSender(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, sender, envelope, wrap, receiver):
        edges, width = weight.shape
        out = torch.empty_like(weight) if receiver is None else torch.zeros_like(x)
        ctx.save_for_backward(x, weight, sender, envelope, receiver)
        x, weight, sender, envelope, receiver = resolve_neg(x, weight, sender, envelope, receiver)
        ctx.wrap = wrap
        with torch.cuda.device(x.device):
            _sender_weight[(triton.cdiv(edges, 8),)](
                x, weight, envelope, sender, receiver, out, edges, x.shape[0], width,
                triton.next_power_of_2(width), 8, envelope is not None, wrap, receiver is not None,
                enable_fp_fusion=False,
            )
        return out

    @staticmethod
    def backward(ctx, grad):
        x, weight, sender, envelope, receiver = ctx.saved_tensors
        needs = ctx.needs_input_grad
        edges, width = weight.shape
        key = (x.device, x.dtype, width)
        if (not torch.is_grad_enabled() and key not in _unavailable
                and not requires_tensor_path(x, weight, sender, envelope, receiver, grad, atomic=True)):
            x, weight, sender, envelope, receiver, grad = resolve_neg(
                x, weight, sender, envelope, receiver, grad, contiguous=True
            )
            dx = torch.zeros_like(x) if needs[0] else None
            dw = torch.empty_like(weight) if needs[1] else None
            ds = torch.empty_like(envelope) if needs[3] else None
            try:
                with torch.cuda.device(x.device):
                    _sender_weight_grad[(triton.cdiv(edges, 8),)](
                        grad, x, weight, envelope, sender, receiver, dx, dw, ds, edges,
                        x.shape[0], width, triton.next_power_of_2(width), 8,
                        envelope is not None, ctx.wrap, receiver is not None, needs[0], needs[1], needs[3],
                        enable_fp_fusion=False,
                    )
                return dx, dw, None, ds, None, None
            except LAUNCH_ERRORS as error:
                if not toolchain_unavailable(error):
                    raise
                _unavailable.add(key)
        return _native_grad(x, weight, sender, envelope, ctx.wrap, receiver, grad, needs)


def filtered_sender(x, weight, sender, envelope=None, *, wrap=False, receiver=None):
    """Weight sender features by edge, optionally summing directly into receiver rows."""
    if (triton is not None and x.is_cuda and x.dtype in (torch.float32, torch.float64)
            and x.ndim == weight.ndim == 2 and x.shape[0] > 0 and weight.shape[0] > 0
            and 0 < x.shape[1] == weight.shape[1] <= 256 and x.dtype == weight.dtype
            and isinstance(sender, torch.Tensor) and x.device == weight.device == sender.device
            and sender.shape == weight.shape[:1]
            and sender.dtype in (torch.int32, torch.int64)
            and x.is_contiguous() and weight.is_contiguous() and sender.is_contiguous()
            and (receiver is None or (isinstance(receiver, torch.Tensor) and receiver.shape == sender.shape
                 and receiver.device == x.device and receiver.dtype in (torch.int32, torch.int64)
                 and receiver.is_contiguous()))
            and (envelope is None or (isinstance(envelope, torch.Tensor) and envelope.shape == (weight.shape[0], 1)
                 and envelope.is_contiguous() and envelope.dtype == x.dtype and envelope.device == x.device))
            and not requires_tensor_path(x, weight, sender, envelope, receiver, atomic=True)
            and getattr(torch.autograd.forward_ad, "_current_level", 0) < 0):
        key = (x.device, x.dtype, x.shape[1])
        if key not in _unavailable:
            try:
                return _FilteredSender.apply(x, weight, sender, envelope, wrap, receiver)
            except LAUNCH_ERRORS as error:
                if not toolchain_unavailable(error):
                    raise
                _unavailable.add(key)
    return _native(x, weight, sender, envelope, wrap, receiver)
