"""Channel products with shared or per-row weights and optional reduction."""

from functools import lru_cache
from itertools import groupby
import math
from typing import NamedTuple

import torch

from ..backend_precision import full_precision_matmul
from ..nn.guards import can_inline
from ..nn.md_kernels import GATHER_SCHEDULES, _product_event, channel_kernel_enabled, channel_schedule, staged_tables
from ..ops.scatter import gather_sender, scatter_sum


class RetryProducts(Exception):
    """A site declined inside a measured group. Discard the partial result."""


def decline_product(atomic=True):
    """Record the refusal exactly once before any whole-graph retry."""
    from ..fusion_cost import declined

    declined("recipe_contractions")
    if atomic:
        raise RetryProducts


class Path(NamedTuple):
    left: int
    angular: int
    output: int
    a: int
    c: int
    channels: int
    weight: int
    stride: int


class Layout(NamedTuple):
    paths: tuple[Path, ...]
    tables: tuple
    offsets: torch.Tensor
    launches: tuple[tuple[int, int, int, int], ...]
    base: torch.Tensor
    positions: torch.Tensor
    scales: torch.Tensor
    channels: int
    output: int
    columns: int
    order: torch.Tensor | None
    inverse: torch.Tensor | None
    x_order: torch.Tensor | None
    x_inverse: torch.Tensor | None
    z_order: torch.Tensor | None
    z_inverse: torch.Tensor | None
    segmented: bool = False


def _permutation(terms, device):
    """(channel, magnetic) to (magnetic, channel) within each independent slot."""
    slots = [torch.arange(s.start, s.stop, device="cpu").reshape(t.mul, t.ir.dim).T.flatten()
             for s, t in zip(terms.slices(), terms, strict=True)]
    order = torch.cat(slots)
    return order.to(device), order.argsort().to(device)


def _launches(paths, channels, columns, schedule):
    """Partition paths by the actual padded workgroup shape, never by degree names."""
    def shape(path):
        c = path.c if schedule in GATHER_SCHEDULES else 1 << (path.c - 1).bit_length()
        return (path.channels - 1).bit_length(), c

    if schedule == "joint":
        return paths, ((0, len(paths), channels, columns),)
    ordered, launches = [], []
    for (u, c), group in groupby(sorted(paths, key=shape), key=shape):
        start = len(ordered)
        ordered.extend(group)
        launches.append((start, len(ordered), 1 << u, c))
    return ordered, tuple(launches)


@lru_cache(maxsize=64)
@torch.inference_mode(False)
def _layout(left, right, output, instructions, specialized, device, stream_id=None, schedule="joint",
            *, dtype=torch.float32):
    """Cache indices and normalization only. Read every Wigner buffer at execution."""
    if not instructions or not left or not right or not output or len(instructions) > 256:
        return
    mode = instructions[0].connection_mode
    if mode not in ("uvu", "uuu"):
        return
    paired = mode == "uuu"
    u = max(term.mul for term in left)
    segmented64 = dtype == torch.float64 and schedule == "segmented" and not paired
    if not 1 <= u <= (512 if segmented64 else 256) or (paired and any(term.mul != u for term in right)):
        return
    dims = [term.ir.dim * (1 if paired else term.mul) for term in right]
    paths, groups, tables = [], [], []
    width = columns = weight = 0
    xs, ys, zs = left.slices(), right.slices(), output.slices()
    for t in instructions:
        i, j, k = t.i_in1, t.i_in2, t.i_out
        m, v = left[i].mul, right[j].mul
        if (t.connection_mode != mode or not t.has_weight or min(m, v) < 1 or m != output[k].mul
                or t.path_shape != ((m,) if paired else (m, v)) or (paired and m != u)):
            return
        a, b, c = left[i].ir.dim, right[j].ir.dim, output[k].ir.dim
        # In uvu, W[e,u,v] is flattened in channel-major order. One
        # path per right channel keeps these weights in their original
        # storage, including nonuniform widths across angular degrees.
        stride = 1 if paired else v
        if max(a, b, c) > 16 or len(paths) + stride > 256:
            return
        # FP64 uses at most 128 channels per warp. Keep 16-column
        # tiles on narrow paths only, as in the single-warp kernel.
        if segmented64 and m > 64 and c > 8:
            return
        for channel in range(stride):
            paths.append(Path(xs[i].start, width, zs[k].start, a, c, m, weight + channel, stride))
            first = ys[j].start // u if paired else ys[j].start + channel * b
            groups.append((t, first))
            width += a * c
        columns = max(columns, c)
        weight += m * stride
    if width * sum(dims) > 2**18:
        return
    # Each path owns an a by c block H_e,ik = sum_j Y_e,j C_ijk.
    # The generated scalar paths use an implicit identity instead of C.
    order = inverse = None
    if paired:
        indices = [start.start + channel * d + j
                   for channel in range(u) for start, d in zip(ys, dims, strict=True) for j in range(d)]
        order = torch.tensor(indices, device=device, dtype=torch.long)
        inverse = torch.tensor(indices, device="cpu").argsort().to(device)
    base = torch.zeros((sum(dims), width), dtype=dtype, device="cpu")
    positions, scales = [], []
    for (t, first), path in zip(groups, paths, strict=True):
        i, j, k = t.i_in1, t.i_in2, t.i_out
        a, b, c = path.a, right[j].ir.dim, path.c
        start = path.angular
        scale = t.path_weight
        if specialized and 1 in (a, b, c):
            length = max(a, b, c)
            for m in range(length):
                col = start + (m % a) * c + m % c
                base[first + m % b, col] = scale / math.sqrt(length)
        else:
            name = f"_w3j_{left[i].ir.l}_{right[j].ir.l}_{output[k].ir.l}"
            tables.append((name, (a, b, c)))
            positions.extend((first + q) * width + start + p * c + r
                             for p in range(a) for q in range(b) for r in range(c))
            scales.extend([scale] * (a * b * c))
    if paired:
        schedule = "joint"
    ordered, launches = _launches(paths, u, columns, schedule)
    permutations = (None,) * 4
    if schedule in GATHER_SCHEDULES:
        permutations = (*_permutation(left, device), *_permutation(output, device))
    return Layout(tuple(paths), tuple(tables), torch.tensor(ordered, device=device, dtype=torch.int32), launches,
                  base.to(device), torch.tensor(positions, device=device, dtype=torch.long),
                  torch.tensor(scales, device=device, dtype=dtype), u, output.dim, columns, order, inverse,
                  *permutations, segmented=schedule == "segmented")


def _coefficients(plan, kernel):
    if not plan.tables:
        return plan.base
    tables = []
    for name, shape in plan.tables:
        value = getattr(kernel, name, None)
        if (not torch.is_tensor(value) or value.shape != shape or value.requires_grad
                or value.dtype != plan.base.dtype or value.device != plan.base.device):
            return
        tables.append(value.reshape(-1))
    values = torch.cat(tables) * plan.scales
    bank = plan.base.clone()
    bank.view(-1).index_copy_(0, plan.positions, values)
    return bank


@lru_cache(maxsize=1)
def _backend():
    try:
        from ._product_sum_cuda import fused
    except ImportError:
        return None
    return fused


class _ReceiverBMM(torch.autograd.Function):
    """Multiply along (neighbor, input component) without retaining a scaled edge tensor."""

    @staticmethod
    def forward(ctx, x, w, h, rows):
        ctx.save_for_backward(x, w, h)
        ctx.rows = rows
        # One path. x[e,a,u], w[e,u], h[e,a,c], result[i,u,c].
        left = (x * w[:, None, :]).reshape(rows, -1, x.shape[-1])
        return left.transpose(1, 2).bmm(h.reshape(rows, -1, h.shape[-1]))

    @staticmethod
    def backward(ctx, grad):
        x, w, h = ctx.saved_tensors
        n = ctx.rows
        dx = dw = dh = None
        if ctx.needs_input_grad[0] or ctx.needs_input_grad[1]:
            pull = h.reshape(n, -1, h.shape[-1]).bmm(grad.transpose(1, 2)).view_as(x)
            if ctx.needs_input_grad[0]:
                dx = pull * w[:, None, :]
            if ctx.needs_input_grad[1]:
                dw = (pull * x).sum(1)
        if ctx.needs_input_grad[2]:
            left = (x * w[:, None, :]).reshape(n, -1, x.shape[-1])
            dh = left.bmm(grad).view_as(h)
        return dx, dw, dh, None


def _bmm_rows(counts, packed, output):
    """Choose a uniform contraction length from the cost of padding and partial outputs."""
    longest = int(counts.max())
    # Keep unsplit rows as the first choice, including isolated atoms.
    widths = counts.new_tensor([longest, *(1 << j for j in range(1, (longest - 1).bit_length()))])
    # Plan before the workspace check. Above 2 MiB of int64 block counts,
    # score one width at a time and rebuild only the winning split.
    if len(counts) * len(widths) > 2**18:
        blocks = None
        rows = counts.new_empty(len(widths))
        for k, width in enumerate(widths[1:], 1):
            rows[k] = ((counts + (width - 1)) // width).sum()
    else:
        blocks = (counts[None, :] + (widths[:, None] - 1)) // widths[:, None]
        rows = blocks.sum(1)
    rows[0] = len(counts)
    slots = rows * widths
    # With split rows we must materialize an extra row per partial sum.
    cost = slots * packed
    cost[1:] += rows[1:] * output
    cost.masked_fill_(slots > 2 * counts.sum(), torch.iinfo(cost.dtype).max)
    best = int(cost.argmin())
    if not best:
        return longest, None
    degree = int(widths[best])
    return degree, (counts + (degree - 1)) // degree if blocks is None else blocks[best]


def _bmm_edges(index, degree, counts, blocks):
    """Map each edge into its receiver's consecutive slots, retaining its original order."""
    rows = degree if blocks is None else degree * blocks
    padding = rows - counts
    offsets = padding.cumsum(0) - padding
    ranks = torch.arange(len(index), device=index.device)
    if (index[1:] < index[:-1]).any():
        perm = index.argsort(stable=True)
        ranks = torch.empty_like(ranks).scatter_(0, perm, ranks)
    return offsets.index_select(0, index) + ranks


def _receiver_bmm(tp, x, y, w, index, n, source, budget, plan, post_scale):
    """Pack CPU receiver rows with at most one extra slot per edge on average."""
    if plan is None or plan.order is not None or type(n) is not int or n > 2 * len(w):
        return
    lo, hi = torch.aminmax(index)
    if lo < 0 or hi >= n:
        return
    counts = torch.bincount(index, minlength=n)
    columns = x.shape[1] + y.shape[1] + w.shape[1] + plan.base.shape[1]
    degree, blocks = _bmm_rows(counts, columns, plan.output)
    rows = n if blocks is None else int(blocks.sum())
    slots = rows * degree
    if slots > 2 * len(w):
        return
    if budget is not None:
        from ..fusion_cost import backend_workspace

        # Include packing, the dense angular projection, path scratch and
        # adjoints. Higher derivatives can keep every path's pullback alive.
        widths = [p.channels * p.a for p in plan.paths]
        scratch = sum(widths) if tp.training else max(widths)
        elements = slots * (3 * columns + 3 * scratch) + 3 * rows * plan.output
        if blocks is not None:
            elements += 3 * n * plan.output
        elements += 2 * (plan.base.numel() + plan.positions.numel())
        if post_scale is not None:
            elements += 3 * y.numel()
        size = elements * x.element_size() + 64 * slots
        backend_workspace("recipe_contractions", size)
        if size > budget:
            return
    # Padding reads row zero with zero weight. A disconnected source may
    # contain NaN or infinity, which would then leak into unrelated receivers.
    if slots != len(w) and not torch.isfinite(x[0]).all():
        return
    bank = _coefficients(plan, tp._compiled_main_left_right)
    if bank is None:
        return
    if post_scale is not None:
        y = y * post_scale
    if slots != len(w) or (index[1:] < index[:-1]).any():
        dest = _bmm_edges(index, degree, counts, blocks)
        if source is None:
            source = torch.arange(len(w), device=x.device)
        source = source.new_zeros(slots).index_copy_(0, dest, source)
        y = y.new_zeros(slots, y.shape[1]).index_copy_(0, dest, y)
        w = w.new_zeros(slots, w.shape[1]).index_copy_(0, dest, w)

    left = []
    for part, (u, ir) in zip(x.split([t.dim for t in tp.irreps_in1], -1), tp.irreps_in1, strict=True):
        part = part.unflatten(1, (u, ir.dim)).transpose(1, 2)
        left.append(part if source is None else part.index_select(0, source))
    angular = (y @ bank).split([p.a * p.c for p in plan.paths], 1)
    # uvu weights are channel-major. Distinct right channels share the
    # same left feature, but have different angular matrices and weights.
    weights = w.split([math.prod(t.path_shape) for t in tp.instructions], 1)
    paths = ((t, row) for t, part in zip(tp.instructions, weights, strict=True)
             for row in part.unflatten(1, t.path_shape).unbind(2))
    parts = [None] * len(tp.irreps_out)
    for (t, row), h, p in zip(paths, angular, plan.paths, strict=True):
        term = _ReceiverBMM.apply(left[t.i_in1], row, h.unflatten(1, (p.a, p.c)), rows).flatten(1)
        k = t.i_out
        parts[k] = term if parts[k] is None else parts[k] + term
    for k, irrep in enumerate(tp.irreps_out):
        if parts[k] is None:
            parts[k] = x.new_zeros(rows, irrep.dim)
    _product_event(0)
    result = parts[0] if len(parts) == 1 else torch.cat(parts, 1)
    if blocks is None:
        return result
    receiver = torch.arange(n, device=x.device).repeat_interleave(blocks)
    return x.new_zeros(n, plan.output).index_add_(0, receiver, result)


def _accelerated(tp, x, y, w, index, n, source, budget, schedule, post_scale):
    from e3nn import o3

    from .e3nn.dispatch import _GeneratedKernel

    if (type(tp) is not o3.TensorProduct or tp.internal_weights or tp.shared_weights
            or not isinstance(tp._compiled_main_left_right, (torch.fx.GraphModule, torch.jit.ScriptModule, _GeneratedKernel))
            or not all(can_inline(m) for m in tp.modules())
            or (x.dtype != torch.float32 and schedule != "bmm" and not (
                x.dtype == torch.float64 and schedule == "segmented" and index is not None and source is not None))
            or (x.dtype == torch.float32 and not full_precision_matmul())
            or torch.are_deterministic_algorithms_enabled() or n <= 0 or not x.numel()
            or w.ndim != 2 or any(t.dtype not in (torch.int32, torch.int64) or t.shape != (len(w),)
                   or not t.is_contiguous() or t.device != x.device for t in (index, source) if t is not None)
            or any(v.ndim != 2 or v.dtype != x.dtype or v.device != x.device
                   or v.layout != torch.strided or v.stride(1) != 1 for v in (x, y, w))
            or not len(w) or len(y) != len(w) or (source is None and len(x) != len(w))
            or (x.shape[1], y.shape[1], w.shape[1]) != (tp.irreps_in1.dim, tp.irreps_in2.dim, tp.weight_numel)):
        return
    if post_scale is not None and (
            post_scale.shape != (len(y), 1) or post_scale.device != y.device or post_scale.dtype != y.dtype):
        return
    key = (tp.irreps_in1, tp.irreps_in2, tp.irreps_out, tuple(tp.instructions),
           tp._specialized_code, x.device)
    if schedule == "bmm":
        # Paired paths can require a large channel permutation. The CPU
        # reduction cannot use it, so decline before building the cache entry.
        if not tp.instructions or tp.instructions[0].connection_mode != "uvu":
            return
        return _receiver_bmm(tp, x, y, w, index, n, source, budget, _layout(*key, dtype=x.dtype), post_scale)
    if torch.cuda.current_device() != x.device.index:
        with torch.cuda.device(x.device):
            return _accelerated(tp, x, y, w, index, n, source, budget, schedule, post_scale)
    # An entry contains asynchronous host-to-device transfers. Avoid a
    # first-use race if another stream is constructing the same layout.
    if source is None and schedule in GATHER_SCHEDULES:
        schedule = "grouped"  # No node gather to amortize the change of layout.
    key += (torch.cuda.current_stream().cuda_stream, schedule)
    tables = staged_tables()
    if tables is None:
        # An external CUDA graph cannot pin our cached device addresses.
        if torch.cuda.is_current_stream_capturing():
            return
        layout = _layout(*key, dtype=x.dtype)
        if layout is not None:
            # A later eviction on another stream must not recycle memory
            # while an earlier eager kernel still holds these pointers.
            stream = torch.cuda.current_stream(x.device)
            for tensor in layout:
                if torch.is_tensor(tensor):
                    tensor.record_stream(stream)
    else:
        entry = (*key, x.dtype)
        if entry not in tables:
            if torch.cuda.is_current_stream_capturing():
                return
            tables[entry] = _layout(*key, dtype=x.dtype)
        layout = tables[entry]
    if layout is None or (index is None) != (layout.order is not None):
        return
    if x.dtype == torch.float64 and budget is None:
        # Bound unplanned workspace by the larger of the standard
        # trial budget and the edge matrices avoided here.
        budget = max(32 << 20, len(w) * (x.shape[1] + layout.output) * x.element_size())
    # Recompute H in backward. The mixed step uses H, its tangent
    # and one adjoint. Check live shapes before allocating workspaces.
    rows = len(w) * (layout.channels if layout.order is not None else 1)
    elements = rows * layout.base.shape[1]
    if layout.order is not None and elements > 2**25:
        return
    if budget is not None:
        temporary = (3 if tp.training else 2) * elements
        temporary += 2 * layout.base.numel() + 2 * layout.positions.numel()
        if post_scale is not None:
            temporary += 3 * y.numel()
        if layout.order is not None:
            temporary += y.numel()
        if layout.x_order is not None:
            # One gathered input and the restored output in forward.
            # The mixed pass also permutes the incoming adjoints.
            temporary += (3 if tp.training else 2) * (x.numel() + n * layout.output)
            temporary += 4 * (x.shape[1] + layout.output)  # pairs of int64 maps
        from ..fusion_cost import backend_workspace

        size = temporary * x.element_size()
        # Raw pointers cannot encode a lazy sign. Materializing an edge
        # weight matrix alone can exceed the entire angular workspace.
        size += sum(t.nbytes for t in (x, w, index, source) if t is not None and t.is_neg())
        backend_workspace("recipe_contractions", size)
        if size > budget:
            return
    backend = _backend()
    if backend is None:
        return
    bank = _coefficients(layout, tp._compiled_main_left_right)
    if bank is not None:
        if post_scale is not None:
            y = y * post_scale
        return backend(x, y, w, index, n, layout, bank, source)


def _maybe_fused(tp, x, y, weights, index, size, source, python_index, budget, schedule, post_scale=None):
    if torch.compiler.is_compiling():
        return
    planned = budget is not None
    schedule = schedule if planned else channel_schedule(receiver=index is not None)
    # The default whole-model polynomial control uses a gather for receivers.
    # Recipe plans assign the two schedules independently.
    if schedule == "polynomial" and index is not None:
        schedule = "channels_last"
    grouped = schedule == "grouped" and x.device.type == "cpu"
    if grouped and index is not None:
        schedule = "bmm"
    bmm = schedule == "bmm"
    if (bmm and index is None) or (index is not None and schedule == "direct"):
        return
    _product_event(polynomial=schedule == "polynomial")
    portable = weights is None or (index is None and (not x.is_cuda or x.dtype != torch.float32))
    direct = schedule == "direct"
    # Shared weights use the row-local analytic kernel, which has no
    # receiver reduction or source gather.
    eligible = (not bmm or x.device.type == "cpu") and (index is None or weights is not None)
    # Moving the scalar across the coupling changes rounding. Require
    # explicit product opt-in or a calibrated candidate even in MD mode.
    explicit = portable or bmm or (post_scale is not None and x.is_cuda)
    if eligible and channel_kernel_enabled(x, tp.training, planned=planned, portable=explicit):
        rows = source
        if (not direct and schedule != "polynomial" and source is not None and python_index
                and source.dtype in (torch.int32, torch.int64)):
            rows = torch.where(source < 0, source + len(x), source)
        if schedule == "polynomial":
            from ._polynomial import polynomial

            result = polynomial(tp, x, y, weights, budget, rows, python_index)
            if result is not None:
                _product_event(1, polynomial=True)
        elif portable or direct:
            if grouped and not planned and weights is None:
                from ._packed_cg import _project
                from .e3nn.channel_product import ChannelTensorProduct

                if type(tp) is ChannelTensorProduct and tp.irreps_in1.lmax >= 2:
                    result = _project(tp, x, y, budget)
                    if result is not None:
                        _product_event(0, packed_cg=True)
                    return result
            result = _analytic_channels(tp, x, y, weights, budget, direct=direct, rows=rows, python_index=python_index)
            shared_right = grouped and result is None and weights is not None
            if shared_right:
                from ._grouped_product import grouped_product

                result = grouped_product(tp, x, y, weights, budget)
            if result is not None:
                _product_event(int(direct), shared_right=shared_right)
        else:
            result = _accelerated(tp, x, y, weights, index, size, rows, budget, schedule, post_scale)
        if result is not None:
            return result


def product_sum(tp, x, y, weights, index, size, source=None, *, python_index=True, budget=None, schedule="joint",
                post_scale=None, atomic=False, index_add=False):
    """Keep the literal layer and sum for unsupported layouts and ordinary calls."""
    result = _maybe_fused(tp, x, y, weights, index, size, source, python_index, budget, schedule, post_scale)
    if result is not None:
        return result
    if atomic or budget is not None:
        decline_product(atomic)
    if source is not None:
        x = x[source.resolve_neg()] if python_index else gather_sender(x, source)
    message = tp(x, y, weights)
    if post_scale is not None:
        message = message * post_scale
    if index_add:
        # Some literal layers use index_add even with no edges. Preserve
        # their connected zero gradient instead of scatter_sum's grad=None.
        return message.new_zeros(size, message.shape[-1]).index_add_(0, index, message)
    return scatter_sum(message, index, size)


class AnalyticPath(NamedTuple):
    left: int
    right: int
    output: int
    width: int
    a: int
    b: int
    c: int
    divisor: float

    @property
    def components(self):
        return max(self.a, self.b, self.c)

    @property
    def terms(self):
        return 6 if self.a == self.b == self.c == 3 else self.components


@lru_cache(maxsize=256)
def analytic_paths(left, right, output, paths):
    """Whether every ordered uuu path has a simple 3j coefficient.

    Use the same test on a recipe coupling and on the live tensor product.
    A scalar operand or result gives 1/sqrt(d), the vector cross gives
    1/sqrt(6). Path normalization and weights remain live.
    """
    if not paths or {k for _, _, k in paths} != set(range(len(output))):
        return
    terms = []
    for i, j, k in paths:
        width = left[i].mul
        a, b, c = left[i].ir.dim, right[j].ir.dim, output[k].ir.dim
        if width != right[j].mul or width != output[k].mul:
            return
        if 1 not in (a, b, c) and (a, b, c) != (3, 3, 3):
            return
        terms.append(AnalyticPath(i, j, k, width, a, b, c, math.sqrt(6 if a == b == c == 3 else max(a, b, c))))
    return tuple(terms)


def _analytic_channels(layer, x, y, weights, budget, *, direct, rows, python_index):
    from e3nn import o3

    from .e3nn.channel_product import ChannelTensorProduct
    from .e3nn.dispatch import _GeneratedKernel

    per_path = False
    if type(layer) is ChannelTensorProduct:
        tp = layer.tp
        per_path = not layer.path_channel_coupling
        if (type(tp) is not o3.TensorProduct or weights is not None or not tp.shared_weights
                or tp.internal_weights == per_path or tp.irreps_in1 != layer.irreps_in1
                or tp.irreps_in2 != layer.irreps_in2 or tp.irreps_out != layer.irreps_out):
            return
        weights = layer.path_weight if per_path else tp.weight
    else:
        tp = layer
        if (type(tp) is not o3.TensorProduct or tp.shared_weights != (weights is None)
                or tp.internal_weights != tp.shared_weights):
            return
        if weights is None:
            weights = tp.weight
    if (not tp._specialized_code or not all(can_inline(m) for m in layer.modules())
            or not isinstance(tp._compiled_main_left_right,
                              (torch.fx.GraphModule, torch.jit.ScriptModule, _GeneratedKernel))
            or x.ndim != 2 or y.ndim != 2 or not len(x) or not len(y) or (rows is None and len(x) != len(y))
            or x.shape[1] != tp.irreps_in1.dim or y.shape[1] != tp.irreps_in2.dim
            or any(v.dtype != x.dtype or v.device != x.device or v.layout != torch.strided for v in (x, y, weights))
            or any(p.connection_mode != "uuu" or not p.has_weight for p in tp.instructions)):
        return
    paths = analytic_paths(tp.irreps_in1, tp.irreps_in2, tp.irreps_out,
                           tuple((p.i_in1, p.i_in2, p.i_out) for p in tp.instructions))
    if not paths:
        return
    sizes = [1 if per_path else p.width for p in paths]
    expected = (sum(sizes),) if tp.shared_weights else (len(x), sum(sizes))
    if weights.shape != expected:
        return
    width = paths[0].width
    if direct:
        if (not x.is_cuda or x.dtype not in (torch.float32, torch.float64)
                or torch.are_deterministic_algorithms_enabled()
                or (x.dtype == torch.float32 and not full_precision_matmul())
                or sum(p.terms for p in paths) > 32
                or width < 1 or width > 256 or width & (width - 1) or any(p.width != width for p in paths)
                or (rows is not None and (rows.device != x.device or rows.shape != (len(x),)
                    or rows.dtype not in (torch.int32, torch.int64) or not rows.is_contiguous()))):
            return
        try:
            from ._analytic_cuda import fused, reduction_blocks
        except ImportError:
            return
    if budget is not None:
        from ..fusion_cost import backend_workspace

        if direct:
            # Only shared weight pullbacks reduce row blocks. No materialized
            # gathers, angular banks or contiguous copies of the adjoints.
            blocks = reduction_blocks(len(x), width) if tp.shared_weights and weights.requires_grad else 0
            temporary = (blocks + int(per_path)) * len(paths) * width
        else:
            # Allow a product, rescaled operand and accumulated result per path.
            temporary = 3 * len(x) * sum(p.width * p.components for p in paths)
        size = temporary * x.element_size()
        backend_workspace("recipe_contractions", size)
        if size > budget:
            return
    if direct:
        with torch.cuda.device(x.device):
            if per_path:
                weights = weights.repeat_interleave(width)
            return fused(tp, x, y, weights, rows, paths, python_index)
    left = x.split([t.dim for t in tp.irreps_in1], -1)
    right = y.split([t.dim for t in tp.irreps_in2], -1)
    outputs = [None] * len(tp.irreps_out)
    for w, ins, path in zip(weights.split(sizes, -1), tp.instructions, paths, strict=True):
        i, j, k, width, a, b, c, divisor = path
        factor = ins.path_weight / divisor
        if factor != 1.:
            w = w * factor
        if c == 1:
            term = left[i] * right[j]
            if a != 1:
                term = term.unflatten(-1, (width, a)).sum(-1)
            term = term * w
        elif a == 1 or b == 1:
            scalar, other = (left[i], right[j]) if a == 1 else (right[j], left[i])
            term = (scalar * w).unsqueeze(-1) * other.unflatten(-1, (width, c))
        else:
            term = torch.linalg.cross(left[i].unflatten(-1, (width, 3)), right[j].unflatten(-1, (width, 3)))
            term = w.unsqueeze(-1) * term
        term = term.flatten(1)
        outputs[k] = term if outputs[k] is None else outputs[k] + term
    return outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=-1)


def channel_product(tp, x, y, weights=None, *, budget=None, schedule="joint", right_index=None, python_index=False,
                    atomic=False):
    """Row-local channel product, optionally reading a private endpoint."""
    def gather():
        return y[right_index.resolve_neg()] if python_index else gather_sender(y, right_index)

    direct = (not torch.compiler.is_compiling()
              and (schedule if budget is not None else channel_schedule()) in ("direct", "polynomial"))
    rows = right_index if direct else None
    other = gather() if not direct and right_index is not None else y
    result = _maybe_fused(tp, x, other, weights, None, len(x), rows, python_index, budget, schedule)
    if result is not None:
        return result
    if atomic or budget is not None:
        decline_product(atomic)
    if rows is not None:
        other = gather()
    return tp(x, other) if weights is None else tp(x, other, weights)
