"""Fuse a frozen channelwise cubic and reuse its Jacobian for forces."""

from itertools import chain

import torch
from torch import fx, nn

from ..nn.guards import can_inline, generated_signature
from ..ops.triton_support import is_batched


def _flat(x, dims):
    return torch.cat([p.flatten(-2) for p in x.split(dims, -1)], -1)


def _group(x, channels, dims):
    parts = x.split([channels * d for d in dims], -1)
    return torch.cat([v.unflatten(-1, (channels, d)) for v, d in zip(parts, dims)], -1)


def _dims(layout):
    return tuple(ir.dim for _, ir in layout)


def _table(tp, channels):
    """Evaluate the frozen bilinear map on pairs of basis vectors.

    This uses the actual Wigner buffers, path ordering and normalizations.
    Unweighted uuu paths must act identically on every channel.
    """
    def basis(layout):
        dims = _dims(layout)
        eye = torch.eye(sum(dims), device=tp.weight.device, dtype=tp.weight.dtype)
        return _flat(eye[:, None, :].expand(-1, channels, -1), dims)

    out = tp(basis(tp.irreps_in1)[:, None], basis(tp.irreps_in2)[None, :])
    values = _group(out, channels, _dims(tp.irreps_out))
    if torch.equal(values, values[:, :, :1].expand_as(values)):
        return values[:, :, 0].movedim(-1, 0)


def _jacobian(x, j, k, weight, order):
    pairs = x.index_select(-1, j) * x.index_select(-1, k)
    active = pairs @ weight
    # Inactive rows share one zero column.
    full = nn.functional.pad(active, (0, 1)).index_select(-1, order)
    return full.unflatten(-1, (-1, x.size(-1)))


class _Cubic(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, j, k, weight, order):
        jac = _jacobian(x, j, k, weight, order)
        ctx.save_for_backward(x, j, k, weight, order, jac)
        # Euler's identity for homogeneous cubics.
        return (jac * x.unsqueeze(-2)).sum(-1) / 3

    @staticmethod
    def backward(ctx, dy):
        x, j, k, weight, order, jac = ctx.saved_tensors
        if torch.is_grad_enabled():
            # The forward ran without a tape. Restore the x dependence for HVPs.
            jac = _jacobian(x, j, k, weight, order)
        return (jac * dy.unsqueeze(-1)).sum(-2), None, None, None, None


def _original(layer):
    from e3nn import o3
    from ..equivariant.e3nn.tensor_product import UUUTensorProduct

    if type(layer) is not UUUTensorProduct or type(layer.tp) is not o3.TensorProduct:
        return False
    code = getattr(layer, "_uuu_program", None)
    return (
        code is not None
        and code == generated_signature(getattr(layer.tp, "_compiled_main_left_right", None))
        and all(not m.training and can_inline(m) for m in layer.modules())
    )


def _state(*modules):
    return tuple(
        (id(t), None if t.is_inference() else t._version, t.requires_grad)
        for m in modules for t in chain(m.parameters(), m.buffers())
    )


class FrozenCubic(nn.Module):
    """Pack the nonzero rows and pair columns of a quadratic Jacobian."""

    def __init__(self, first, second, channels, p, q):
        super().__init__()
        self.channels = channels
        self.source = _dims(first.tp.irreps_in1)
        self.target = _dims(second.tp.irreps_out)
        # T[d,i,j,k] x_i x_j x_k. Sum the three placements of the derivative,
        # then collect x_j x_k and x_k x_j only once, even for asymmetric paths.
        t = torch.einsum("dmk,mij->dijk", q, p)
        g = t + t.transpose(1, 2) + t.permute(0, 3, 1, 2)
        j, k = torch.triu_indices(t.size(1), t.size(1), device=t.device)
        w = (g[:, :, j, k] + g[:, :, k, j] * (j != k)).flatten(0, 1)
        rows, cols = (w != 0).any(1), (w != 0).any(0)
        order = (rows.long().cumsum(0) - 1).masked_fill(~rows, rows.sum())
        self.register_buffer("j", j[cols], persistent=False)
        self.register_buffer("k", k[cols], persistent=False)
        self.register_buffer("weight", w[rows][:, cols].T.contiguous(), persistent=False)
        self.register_buffer("order", order, persistent=False)
        self._source_state = _state(first, second, self)

    def forward(self, x, first, second):
        if (
            torch.compiler.is_compiling() or self.training or type(x) is not torch.Tensor
            or x.ndim != 2 or not x.numel() or x.layout != torch.strided
            or x.dtype != torch.float64 or x.device != self.weight.device
            or torch.is_autocast_enabled(x.device.type)
            or torch.autograd.forward_ad._current_level >= 0 or is_batched(x)
            # Bound the largest intermediate (including the saved Jacobian).
            or x.size(0) * self.channels * max(self.order.numel(), self.j.numel()) > 2**22
            or not _original(first) or not _original(second)
            or _state(first, second, self) != self._source_state
        ):
            return second(first(x, x), x)
        grouped = _group(x, self.channels, self.source)
        out = _Cubic.apply(grouped, self.j, self.k, self.weight, self.order)
        return _flat(out, self.target)


@torch.no_grad()
def _plan(first, second):
    if not _original(first) or not _original(second):
        return None
    p, q = first.tp, second.tp
    if (
        not p.irreps_in1 or not p.irreps_out or not q.irreps_out
        or p.irreps_in1 != p.irreps_in2 or p.irreps_in1 != q.irreps_in2
        or p.irreps_out != q.irreps_in1
        or p.weight.device.type not in ("cpu", "cuda") or torch.is_autocast_enabled(p.weight.device.type)
        or (p.weight.is_cuda and torch.cuda.is_current_stream_capturing())
        or p.weight_numel or q.weight_numel
        or any(i.connection_mode != "uuu" or i.has_weight for i in chain(p.instructions, q.instructions))
        or any(t.dtype != torch.float64 or t.device != p.weight.device or t.requires_grad or t.is_inference()
               for m in (first, second) for t in chain(m.parameters(), m.buffers()))
    ):
        return None
    channels = p.irreps_in1[0].mul
    if not channels or any(c != channels for c, _ in chain(p.irreps_in1, p.irreps_out, q.irreps_out)):
        return None
    a, mid, d = (layout.dim // channels for layout in (p.irreps_in1, p.irreps_out, q.irreps_out))
    # Include broadcasted inputs to both basis probes, even for a narrow
    # intermediate or a final projection with very few outputs.
    if max(a * a * max(a, mid) * channels, mid * a * max(mid, a, d) * channels, d * a**3) > 1_000_000:
        return None
    left, right = _table(p, channels), _table(q, channels)
    if left is not None and right is not None:
        plan = FrozenCubic(first, second, channels, left, right)
        if plan.weight.numel() and torch.isfinite(plan.weight).all():
            return plan.eval()


def pack_cubics(fn):
    """Match Q(P(x,x),x) with one use of the intermediate and no dynamic weights."""
    graph = fn.graph
    for node in list(graph.nodes):
        if node.op != "call_module" or node.kwargs or len(node.args) != 2:
            continue
        source, x = node.args
        if (
            not isinstance(source, fx.Node) or not isinstance(x, fx.Node)
            or source.op != "call_module" or source.kwargs or source.args != (x, x)
            or len(source.users) != 1 or not node.users
        ):
            continue
        pair = (source.target, node.target)
        plan = _plan(*(fn.get_submodule(name) for name in pair))
        if plan is not None:
            name = "_cubic_" + node.name
            while hasattr(fn, name):
                name += "_"
            fn.add_module(name, plan)
            with graph.inserting_before(node):
                layers = tuple(graph.get_attr(key) for key in pair)
                node.replace_all_uses_with(graph.call_module(name, (x, *layers)))
            graph.erase_node(node)
            graph.erase_node(source)
            yield "cubic", pair
