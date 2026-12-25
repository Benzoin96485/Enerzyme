"""Reduce externally weighted channel products directly onto their endpoints."""

from functools import lru_cache
from itertools import groupby
import math
from typing import NamedTuple

import torch

from ..nn.guards import can_inline
from ..nn.md_kernels import GATHER_SCHEDULES, _product_event, channel_cuda_enabled, channel_schedule, staged_tables
from ..ops.scatter import gather_sender, scatter_sum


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
def _layout(left, right, output, instructions, specialized, device, stream_id=None, schedule="joint"):
    """Cache indices and normalization only. Read every Wigner buffer at execution."""
    if not instructions or not left or not right or not output or len(instructions) > 256:
        return
    mode = instructions[0].connection_mode
    if mode not in ("uvu", "uuu"):
        return
    paired = mode == "uuu"
    u = max(term.mul for term in left)
    if not 1 <= u <= 256 or (paired and any(term.mul != u for term in right)):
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
    base = torch.zeros((sum(dims), width), dtype=torch.float32, device="cpu")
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
                  torch.tensor(scales, device=device, dtype=torch.float32), u, output.dim, columns, order, inverse,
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


def _accelerated(tp, x, y, w, index, n, source, budget, schedule):
    from e3nn import o3

    from .e3nn.dispatch import _GeneratedKernel

    if (type(tp) is not o3.TensorProduct or tp.internal_weights or tp.shared_weights
            or not isinstance(tp._compiled_main_left_right, (torch.fx.GraphModule, torch.jit.ScriptModule, _GeneratedKernel))
            or not all(can_inline(m) for m in tp.modules())
            or x.dtype != torch.float32 or torch.get_float32_matmul_precision() != "highest"
            or torch.are_deterministic_algorithms_enabled() or n <= 0 or not x.numel()
            or w.ndim != 2 or any(t.dtype not in (torch.int32, torch.int64) or t.shape != (len(w),)
                   or not t.is_contiguous() or t.device != x.device for t in (index, source) if t is not None)
            or any(v.ndim != 2 or v.dtype != x.dtype or v.device != x.device
                   or v.layout != torch.strided or v.stride(1) != 1 for v in (x, y, w))
            or not len(w) or len(y) != len(w) or (source is None and len(x) != len(w))
            or (x.shape[1], y.shape[1], w.shape[1]) != (tp.irreps_in1.dim, tp.irreps_in2.dim, tp.weight_numel)):
        return
    key = (tp.irreps_in1, tp.irreps_in2, tp.irreps_out, tuple(tp.instructions),
           tp._specialized_code, x.device)
    if torch.cuda.current_device() != x.device.index:
        with torch.cuda.device(x.device):
            return _accelerated(tp, x, y, w, index, n, source, budget, schedule)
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
        layout = _layout(*key)
        if layout is not None:
            # A later eviction on another stream must not recycle memory
            # while an earlier eager kernel still holds these pointers.
            stream = torch.cuda.current_stream(x.device)
            for tensor in layout:
                if torch.is_tensor(tensor):
                    tensor.record_stream(stream)
    else:
        if key not in tables:
            if torch.cuda.is_current_stream_capturing():
                return
            tables[key] = _layout(*key)
        layout = tables[key]
    if layout is None or (index is None) != (layout.order is not None):
        return
    # Recompute H in backward. The mixed step uses H, its tangent
    # and one adjoint. Check live shapes before allocating workspaces.
    rows = len(w) * (layout.channels if layout.order is not None else 1)
    elements = rows * layout.base.shape[1]
    if layout.order is not None and elements > 2**25:
        return
    if budget is not None:
        temporary = (3 if tp.training else 2) * elements
        temporary += 2 * layout.base.numel() + 2 * layout.positions.numel()
        if layout.order is not None:
            temporary += y.numel()
        if layout.x_order is not None:
            # One gathered input and the restored output in forward.
            # The mixed pass also permutes the incoming adjoints.
            temporary += (3 if tp.training else 2) * (x.numel() + n * layout.output)
            temporary += 4 * (x.shape[1] + layout.output)  # pairs of int64 maps
        from ..fusion_cost import backend_workspace

        size = temporary * x.element_size()
        backend_workspace("recipe_contractions", size)
        if size > budget:
            return
    backend = _backend()
    if backend is None:
        return
    bank = _coefficients(layout, tp._compiled_main_left_right)
    if bank is not None:
        result = backend(x, y, w, index, n, layout, bank, source)
        if result is not None:
            _product_event(len(layout.launches), reordered=layout.x_order is not None, segmented=layout.segmented)
        return result


def _maybe_fused(tp, x, y, weights, index, size, source, python_index, budget, schedule):
    if torch.compiler.is_compiling():
        return
    _product_event()
    planned = budget is not None
    if channel_cuda_enabled(x, tp.training, planned=planned):
        rows = source
        if source is not None and python_index and source.dtype in (torch.int32, torch.int64):
            rows = torch.where(source < 0, source + len(x), source)
        result = _accelerated(tp, x, y, weights, index, size, rows, budget,
                              schedule if planned else channel_schedule())
        if result is not None:
            return result
    if planned:
        from ..fusion_cost import declined

        declined("recipe_contractions")


def product_sum(tp, x, y, weights, index, size, source=None, *, python_index=True, budget=None, schedule="joint"):
    """Keep the literal layer and sum for unsupported layouts and ordinary calls."""
    result = _maybe_fused(tp, x, y, weights, index, size, source, python_index, budget, schedule)
    if result is not None:
        return result
    if source is not None:
        x = x[source] if python_index else gather_sender(x, source)
    return scatter_sum(tp(x, y, weights), index, size)


def channel_product(tp, x, y, weights, *, budget=None):
    """Row-local coupling with one right operand per feature channel."""
    result = _maybe_fused(tp, x, y, weights, None, len(x), None, False, budget, "joint")
    if result is not None:
        return result
    return tp(x, y, weights)
