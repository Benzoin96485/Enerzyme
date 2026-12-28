"""Tabulate frozen channelwise products, optionally reusing a cubic Jacobian."""

from collections import defaultdict
from itertools import chain

import torch
from torch import fx, nn

from ..nn.guards import can_inline, frozen_state, generated_signature
from ..ops.triton_support import is_batched


def _flat(x, dims):
    return torch.cat([p.flatten(-2) for p in x.split(dims, -1)], -1)


def _group(x, channels, dims):
    parts = x.split([channels * d for d in dims], -1)
    return torch.cat([v.unflatten(-1, (channels, d)) for v, d in zip(parts, dims)], -1)


def _dims(layout):
    return tuple(ir.dim for _, ir in layout)


def _bounded(t):
    # Six factors in U*w*x^3*y and at most 6*2**23 contributions. Leave
    # exponent headroom if inputs use the same scale as the frozen factors.
    mag = t.abs()
    return ((mag == 0) | ((mag >= 2.**-160) & (mag <= 2.**160))).all()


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
    if tp.weight_numel:
        return values.permute(3, 0, 1, 2)
    if torch.equal(values, values[:, :, :1].expand_as(values)):
        return values[:, :, 0].movedim(-1, 0)


def _coefficients(t, j, k):
    # T[d,i,j,k,p] x_i x_j x_k, keeping an optional path axis. Sum the
    # three placements of the derivative, then combine jk and kj once.
    g = t + t.transpose(1, 2) + t.movedim(3, 1)
    return (g[:, :, j, k] + g[:, :, k, j] * (j != k)[:, None]).flatten(0, 1)


def _jacobian(x, order, *tables):
    def block(j, k, weight):
        pairs = x.index_select(-1, j) * x.index_select(-1, k)
        return pairs @ weight

    parts = [block(*tables[i:i + 3]) for i in range(0, len(tables), 3)]
    active = parts[0] if len(parts) == 1 else torch.cat(parts, -1)
    # Inactive rows share one zero column.
    full = nn.functional.pad(active, (0, 1)).index_select(-1, order)
    return full.unflatten(-1, (-1, x.size(-1)))


class _Cubic(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, *pack):
        jac = _jacobian(x, *pack)
        ctx.save_for_backward(x, jac, *pack)
        # Divide before the dot. The unscaled sum is 3*f and can overflow
        # even when the homogeneous polynomial and Jacobian are finite.
        return (jac * (x / 3).unsqueeze(-2)).sum(-1)

    @staticmethod
    def backward(ctx, dy):
        x, jac, *pack = ctx.saved_tensors
        if torch.is_grad_enabled():
            # The forward ran without a tape. Restore the x dependence for HVPs.
            jac = _jacobian(x, *pack)
        return ((jac * dy.unsqueeze(-1)).sum(-2),) + (None,) * len(pack)


def _shared_original(tp, *, rebuilding=False):
    from e3nn import o3
    from ..equivariant.e3nn.dispatch import _GeneratedKernel, _shared_signature

    if (type(tp) is not o3.TensorProduct or getattr(tp, "_shared_program", None) is None
            or not tp.shared_weights or not tp.internal_weights
            or "_get_weights" in vars(tp) or "_prep_weights_python" in vars(tp)):
        return False
    kernel = getattr(tp, "_compiled_main_left_right", None)
    if type(kernel) is _GeneratedKernel:
        # The eager script and FX are hidden from modules() and must still
        # refer to the same registered constants and unmodified call.
        if (not can_inline(kernel._script) or kernel._fx._buffers is not kernel._buffers
                or kernel._script_forward is not kernel._script.forward
                or any(getattr(kernel._script, key, None) is not t for key, t in kernel._buffers.items())):
            return False
        kernel = kernel._fx
    return tp._shared_program == _shared_signature(tp, kernel, rebuilding=rebuilding) and can_inline(kernel)


def _original(layer, residual=False):
    from e3nn import o3
    from ..equivariant.e3nn.tensor_product import UUUTensorProduct

    if residual:
        valid = _shared_original(layer)
    else:
        if type(layer) is not UUUTensorProduct or type(layer.tp) is not o3.TensorProduct:
            return False
        code = getattr(layer, "_uuu_program", None)
        valid = code is not None and code == generated_signature(getattr(layer.tp, "_compiled_main_left_right", None))
    return valid and all(not m.training and can_inline(m) for m in layer.modules())


class FrozenCubic(nn.Module):
    """Pack a cubic Jacobian or two bilinear maps with a residual."""

    residual = False

    def __init__(self, first, second, channels, p, q):
        super().__init__()
        self.channels = channels
        self.source = _dims((first if self.residual else first.tp).irreps_in1)
        self.target = _dims((second if self.residual else second.tp).irreps_out)
        self._pack(p, q)
        self._source_state = frozen_state(first, second, self)

    def _pack(self, p, q):
        t = torch.einsum("dmk,mij->dijk", q, p)
        j, k = torch.triu_indices(t.size(1), t.size(1), device=t.device)
        w = _coefficients(t.unsqueeze(-1), j, k).squeeze(-1)
        rows, cols = (w != 0).any(1), (w != 0).any(0)
        order = (rows.long().cumsum(0) - 1).masked_fill(~rows, rows.sum())
        self.register_buffer("j", j[cols], persistent=False)
        self.register_buffer("k", k[cols], persistent=False)
        self.register_buffer("weight", w[rows][:, cols].T.contiguous(), persistent=False)
        self.register_buffer("order", order, persistent=False)
        self._workspace = max(self.order.numel(), self.j.numel())

    def _accepts(self, x, first, second):
        return not (
            torch.compiler.is_compiling() or torch.jit.is_tracing() or self.training or type(x) is not torch.Tensor
            or x.ndim != 2 or not x.numel() or x.layout != torch.strided
            or x.size(1) != self.channels * sum(self.source)
            or x.dtype != torch.float64 or x.device != self.weight.device
            or torch.is_autocast_enabled(x.device.type)
            or torch.autograd.forward_ad._current_level >= 0 or is_batched(x)
            # Bound the largest intermediate (including the saved Jacobian).
            or x.size(0) * self.channels * self._workspace > 2**22
            or not _original(first, self.residual) or not _original(second, self.residual)
            or frozen_state(first, second, self) != self._source_state
        )

    def forward(self, x, first, second):
        if not self._accepts(x, first, second):
            return second(first(x, x), x)
        grouped = _group(x, self.channels, self.source)
        out = _Cubic.apply(grouped, self.order, self.j, self.k, self.weight)
        return _flat(out, self.target)


def _bilinear(x, y, weight):
    return torch.bmm((x.unsqueeze(-1) * y.unsqueeze(-2)).flatten(-2), weight)


class _ResidualCubic(FrozenCubic):
    residual = True

    def __init__(self, first, second, *args):
        super().__init__(first, second, *args)
        self._programs = first._shared_program, second._shared_program

    def _pack(self, p, q):
        # Keeping both maps preserves (base + p) + q even if the first
        # two terms cancel and the last term is much smaller.
        for name, table in (("weight", p), ("right", q)):
            weight = table.permute(3, 1, 2, 0).flatten(1, 2).contiguous()
            self.register_buffer(name, weight, persistent=False)
        self._workspace = max(self.weight.size(1), self.right.size(1))

    def forward(self, x, products, base):
        if (type(products) is nn.ModuleList and len(products) == 2
                and self._accepts(x, products[0], products[1])
                and self._programs == (products[0]._shared_program, products[1]._shared_program)
                and type(base) is torch.Tensor and base.dtype == x.dtype and base.device == x.device
                and base.layout == torch.strided and base.shape == (len(x), self.channels * sum(self.target))):
            w = _group(x, self.channels, self.source).transpose(0, 1)
            p = _bilinear(w, w, self.weight)
            q = _bilinear(p, w, self.right)
            return base + _flat(p.transpose(0, 1), self.target) + _flat(q.transpose(0, 1), self.target)
        # Read the second module only after the first call and addition.
        p = products[0](x, x)
        return base + p + products[1](p, x)


@torch.no_grad()
def _plan(first, second, *, residual=False):
    if not _original(first, residual) or not _original(second, residual):
        return None
    p, q = (first, second) if residual else (first.tp, second.tp)
    if (
        not p.irreps_in1 or not p.irreps_out or not q.irreps_out
        or p.irreps_in1 != p.irreps_in2 or p.irreps_in1 != q.irreps_in2
        or p.irreps_out != q.irreps_in1
        or p.weight.device.type not in ("cpu", "cuda") or torch.is_autocast_enabled(p.weight.device.type)
        or (p.weight.is_cuda and torch.cuda.is_current_stream_capturing())
        or any(bool(t.weight_numel) != residual for t in (p, q))
        or (residual and p.irreps_out != q.irreps_out)
        or any(i.connection_mode != "uuu" or i.has_weight != residual for i in chain(p.instructions, q.instructions))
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
    # The residual stores both channel-dependent maps. Only the unweighted
    # chain needs to materialize all coefficients of the composed cubic.
    volume = mid * a * (a + d) * channels if residual else d * a**3
    if max(a * a * max(a, mid) * channels, mid * a * max(mid, a, d) * channels, volume) > 1_000_000:
        return None
    if residual and not torch.stack([_bounded(t) for m in (p, q) for t in chain(m.parameters(), m.buffers())]).all():
        return None
    left, right = _table(p, channels), _table(q, channels)
    if left is not None and right is not None and _bounded(left) & _bounded(right):
        cls = _ResidualCubic if residual else FrozenCubic
        plan = cls(first, second, channels, left, right)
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


def _components(mask):
    # Each connected component of the row/pair graph can use its own
    # dense product. A pair is never duplicated across components.
    rows, cols = defaultdict(set), defaultdict(set)
    for r, c in mask.nonzero().tolist():
        rows[r].add(c)
        cols[c].add(r)
    pending = set(rows)
    while pending:
        rs = {min(pending)}
        while True:
            cs = set.union(*(rows[r] for r in rs))
            expanded = set.union(*(cols[c] for c in cs))
            if expanded == rs:
                break
            rs = expanded
        pending -= rs
        yield sorted(rs), sorted(cs)


def _lift(layer, a, j, k):
    # Homogenize lower powers with w = (x, 1). Keep the path axis until
    # after partitioning, so temporary storage does not scale with channels.
    terms, weights = [], []
    for degree, weight in enumerate((*reversed(layer.weights), layer.weights_max), 1):
        u = layer.U_tensors(degree)
        shape = (a,) * degree + (u.size(-1),)
        u = u.reshape(-1, *shape)
        t = u.new_zeros((len(u), a + 1, a + 1, a + 1, u.size(-1)))
        t[(slice(None),) + (slice(a),) * degree + (a,) * (3 - degree)] = u
        terms.append(_coefficients(t, j, k))
        weights.append(weight[0])
    return torch.cat(terms, -1), torch.cat(weights)


class _SymmetricCubic(nn.Module):
    def __init__(self, target, channels, width, order, blocks):
        super().__init__()
        self.target = target
        self.channels = channels
        self.width = width
        self.register_buffer("order", order, persistent=False)
        for i, block in enumerate(blocks):
            for name, value in zip(("j", "k", "weight"), block):
                self.register_buffer(f"{name}_{i}", value, persistent=False)

    def accepts(self, module, x, y):
        return (
            type(x) is torch.Tensor and type(y) is torch.Tensor
            and x.device == y.device == self.order.device and x.dtype == torch.float64
            and x.ndim == 3 and x.size(0) * self.channels * self.width <= 2**24
            and torch.autograd.forward_ad._current_level < 0 and not is_batched(x, y)
            and _symmetric_inputs(module, x, y)
            and self._source_state == frozen_state(module)
        )

    @torch.jit.unused
    def forward(self, x, y):
        w = nn.functional.pad(x.transpose(0, 1), (0, 1), value=1.)
        # Registration order is the inverse row map followed by (j, k, W) per block.
        out = _Cubic.apply(w, *self._buffers.values())
        # y need not be constant or nonzero. Its derivatives are independent
        # of the homogeneous lift and remain on the ordinary tape.
        return _flat(out.transpose(0, 1) * y.unsqueeze(-1), self.target)


def _symmetric_inputs(module, x, y):
    from ..equivariant.e3nn.symmetric_contraction import Contraction

    return (
        type(module.contractions) is nn.ModuleList and can_inline(module)
        and all(not m.training for m in module.modules())
        and all(type(m) is Contraction and m.correlation == 3 and m._shared_element(x, y)
                for m in module.contractions)
    )


def _symmetric_plan(module, budget):
    from ..equivariant.e3nn.symmetric_contraction import Contraction

    # A parametrization can run arbitrary code when a weight is read.
    if not budget or type(module.contractions) is not nn.ModuleList or not module.contractions:
        return None
    layer = module.contractions[0]
    if type(layer) is not Contraction or not getattr(layer, "_shared_shapes", None):
        return None
    c, a = layer.num_features, layer._shared_shapes[-1][-2]
    ref = layer.weights_max
    if (
        not c or a <= 1 or type(ref) is not nn.Parameter or ref.dtype != torch.float64
        or ref.device.type not in ("cpu", "cuda")
        or (ref.is_cuda and torch.cuda.is_current_stream_capturing())
        or any(t.dtype != ref.dtype or t.device != ref.device or t.requires_grad or t.is_inference()
               for t in chain(module.parameters(), module.buffers()))
        or not _symmetric_inputs(module, ref.new_empty(1, c, a), ref.new_empty(1, 1))
    ):
        return None
    # Bound construction separately from retained storage. Do not build
    # the dense per-channel cubic or infer sparsity from fitted weights.
    target = _dims(module.irreps_out)
    if len(target) != len(module.contractions):
        return None
    paths = 0
    for d, m in zip(target, module.contractions):
        for degree in range(1, 4):
            u = m.U_tensors(degree)
            if not u.size(-1) or u.numel() != d * a**degree * u.size(-1):
                return None
            paths += d * u.size(-1)
    if paths * (a + 1)**3 > 2**23:
        return None
    if not torch.stack([_bounded(t) for t in chain(module.parameters(), module.buffers())]).all():
        return None
    j, k = torch.triu_indices(a + 1, a + 1, device=ref.device)
    groups = [_lift(m, a, j, k) for m in module.contractions]
    mask = torch.cat([u.ne(0).any(-1) for u, _ in groups]).cpu()
    parts = list(_components(mask))
    size = 8 * (len(mask) + sum(len(cs) * (2 + c * len(rs)) for rs, cs in parts))
    if not parts or size > budget:
        return None

    order = torch.full((len(mask),), sum(len(rs) for rs, _ in parts), dtype=torch.long, device="cpu")
    blocks, start = [], 0
    for rows, cols in parts:
        idx = j.new_tensor(cols)
        matrices, offset = [], 0
        for u, weight in groups:
            local = [r - offset for r in rows if offset <= r < offset + len(u)]
            if local:
                terms = u.index_select(0, j.new_tensor(local)).index_select(1, idx)
                matrices.append(terms @ weight)
            offset += len(u)
        matrix = torch.cat(matrices).permute(2, 1, 0).contiguous()
        if not torch.isfinite(matrix).all():
            return None
        blocks.append((j[idx], k[idx], matrix))
        order[rows] = torch.arange(start, start + len(rows), device="cpu")
        start += len(rows)
    width = max(len(mask), *(len(cs) for _, cs in parts))
    plan = _SymmetricCubic(target, c, width, order.to(ref.device), blocks)
    return plan.eval(), size


@torch.inference_mode(False)
@torch.no_grad()
def prepare_frozen_products(model, *, max_bytes=64 << 20):
    """Pack eligible symmetric contractions in-place on a frozen FP64 model.

    Returns the retained table bytes by module path. Load weights and move
    the model first. Call again to repack after a change, or with zero bytes
    to discard these plans. No parameters or checkpoint keys are replaced.
    """
    from ..equivariant.e3nn.symmetric_contraction import SymmetricContraction

    if type(max_bytes) is not int or max_bytes < 0:
        raise ValueError("max_bytes must be a nonnegative integer")
    if model.training or any(t.requires_grad for t in model.parameters()):
        raise ValueError("prepare an eval model with frozen parameters")
    packed = {}
    for name, layer in model.named_modules():
        if type(layer) is not SymmetricContraction:
            continue
        if isinstance(getattr(layer, "_frozen_cubic", None), _SymmetricCubic):
            del layer._frozen_cubic
        built = _symmetric_plan(layer, max_bytes)
        if built is not None:
            plan, size = built
            layer._frozen_cubic = plan
            plan._source_state = frozen_state(layer)
            packed[name] = size
            max_bytes -= size
    return packed
