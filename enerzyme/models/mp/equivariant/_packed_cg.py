"""Pack row-independent channel couplings for a measured CPU contraction."""

from functools import lru_cache
import math
from typing import NamedTuple

import torch
from e3nn import o3

from ._grouped_product import _peak
from .cg import tower_paths
from .e3nn.channel_product import ChannelTensorProduct
from .e3nn.dispatch import _GeneratedKernel
from .product_ladder import SparseCGProduct
from .product_sum import _bmm_edges, _bmm_rows, decline_product
from ..backend_precision import full_precision_matmul
from ..fusion_cost import backend_workspace
from ..nn.guards import can_inline
from ..nn.md_kernels import channel_kernel_enabled
from ..ops.scatter import gather_sender


@lru_cache(maxsize=32)
@torch.inference_mode(False)
def _slots(widths, paths, transpose=False):
    """A path owns a disjoint brick of the three angular axes."""
    a, b, c = map(sum, widths)
    slots = torch.arange(a * b * c, device="cpu")
    slots = slots.view(b, a, c).transpose(0, 1) if transpose else slots.view(a, b, c)
    columns, owner, shapes = [], [], []
    for p, path in enumerate(paths):
        slices = tuple(slice(sum(axis[:i]), sum(axis[:i + 1])) for axis, i in zip(widths, path, strict=True))
        tile = slots[slices]
        columns.append(tile.flatten())
        owner.append(torch.full((tile.numel(),), p, dtype=torch.long, device="cpu"))
        shapes.append(tile.shape)
    return torch.cat(columns), torch.cat(owner), tuple(shapes)


@lru_cache(maxsize=32)
@torch.inference_mode(False)
def _channels(widths, instructions, specialized, dtype):
    """Use analytic tables for scalar paths and crosses only when e3nn does."""
    names, scales = [], []
    for t in instructions:
        a, b, c = widths[0][t.i_in1], widths[1][t.i_in2], widths[2][t.i_out]
        scale = t.path_weight
        if specialized and min(a, b, c) == 1:
            coeff = torch.eye(max(a, b, c), dtype=dtype, device="cpu").view(a, b, c)
            scale /= math.sqrt(max(a, b, c))
        elif specialized and a == b == c == 3:
            eye = torch.eye(3, dtype=dtype, device="cpu")
            coeff = torch.linalg.cross(eye[:, None], eye[None, :], dim=-1)
            scale /= math.sqrt(6.)
        else:
            coeff = f"_w3j_{a // 2}_{b // 2}_{c // 2}"
        names.append(coeff)
        scales.append(scale)
    return names, torch.tensor(scales, dtype=dtype, device="cpu")


def _terms(layer, x):
    if type(layer) is SparseCGProduct:
        # Equal towers ensure a path from every input degree to every
        # output degree. Keep the full tower first-order dependencies.
        lmax, out = layer.lmax_left, layer.Lmax
        if (lmax != layer.lmax_right or not 0 <= out <= lmax <= 5 or "_coefficients" in vars(layer)
                or tuple(layer.paths) != tower_paths(lmax, lmax, out)):
            return
        widths = tuple(tuple(range(1, 2 * degree + 2, 2)) for degree in (lmax, lmax, out))
        tables = [getattr(layer, f"cg_{i}", None) for i in range(len(layer.paths))]
        norm = layer.path_norm
        if not isinstance(norm, torch.Tensor) or norm.requires_grad:
            return
        return widths, tuple(layer.paths), tables, layer.path_weight, norm.to(layer.path_weight)

    if type(layer) is not ChannelTensorProduct or "_shared_channel_weight" in vars(layer):
        return
    tp = layer.tp
    if (type(tp) is not o3.TensorProduct or not tp.shared_weights or tp.internal_weights != layer.path_channel_coupling
            or not isinstance(tp._compiled_main_left_right, (torch.fx.GraphModule, torch.jit.ScriptModule, _GeneratedKernel))
            or not 0 < len(tp.instructions) == layer.num_paths <= 256
            or any(t.connection_mode != "uuu" or not t.has_weight or t.path_shape != (layer.mul,)
                   for t in tp.instructions)):
        return
    layouts = tp.irreps_in1, tp.irreps_in2, tp.irreps_out
    if (layouts != (layer.irreps_in1, layer.irreps_in2, layer.irreps_out)
            or any(m != layer.mul for axis in layouts for m, _ in axis)):
        return
    widths = tuple(tuple(ir.dim for _, ir in axis) for axis in layouts)
    paths = tuple((t.i_in1, t.i_in2, t.i_out) for t in tp.instructions)
    if len(set(paths)) != len(paths) or max(map(sum, widths)) > 36:
        return
    tables, scales = _channels(widths, tuple(tp.instructions), tp._specialized_code, x.dtype)
    live = [getattr(tp._compiled_main_left_right, t, None) if isinstance(t, str) else t for t in tables]
    return widths, paths, live, tp.weight if layer.path_channel_coupling else layer.path_weight, scales


class _Rows(NamedTuple):
    index: torch.Tensor
    counts: torch.Tensor | None
    blocks: torch.Tensor | None
    rows: int
    width: int
    planning: int


def indexed_plan_bytes(nodes, edges):
    return 8 * (12 * edges + 8 * nodes + 2 * min(nodes * (1 + edges.bit_length()), 2**18))


def _indexed_rows(index, python_index, nodes, edges, a, c, budget, *, pad=False):
    """Share the same split and padding planner as receiver reductions."""
    if (type(index) is not torch.Tensor or index.device.type != "cpu" or index.layout != torch.strided
            or index.dtype not in (torch.int32, torch.int64) or index.shape != (edges,)
            or not 0 < nodes <= edges):
        return
    # Bound index maps, permutations and the planner's width trials before
    # allocating even a histogram. Never size a tensor by an unchecked index.
    planning = indexed_plan_bytes(nodes, edges)
    if budget is not None and planning > budget:
        return
    lo, hi = torch.aminmax(index)
    if hi >= nodes or lo < (-nodes if python_index else 0):
        return
    index = index.long()
    if lo < 0:
        index = index.remainder(nodes)
    if c == 1:
        return _Rows(index, None, None, nodes, 0, planning)
    counts = torch.bincount(index, minlength=nodes)
    width, blocks = _bmm_rows(counts, a + c, a * c)
    rows = nodes if blocks is None else int(blocks.sum())
    if rows * width > 2 * edges:
        return
    if pad and rows * width > edges:
        # Keep four leading binary digits of an already padded dimension.
        # Extra slots are <1/8, still bounded by two slots per edge. The
        # split width is a power of two, so extend its row count instead.
        n = width if blocks is None else rows
        step = 1 << max(0, n.bit_length() - 4)
        extra = -n % step
        if blocks is None:
            if rows * (width + extra) <= 2 * edges:
                width += extra
        elif extra and (rows + extra) * width <= 2 * edges:
            blocks = blocks.clone()
            blocks[-1] += extra
            rows += extra
    return _Rows(index, counts, blocks, rows, width, planning)


def _indexed_product(lhs, rhs, bank, plan, c):
    """Project the shared endpoint once per row, then restore the caller's edge order."""
    u, edges, a = lhs.shape
    index, counts, blocks, rows, k, _ = plan
    if blocks is not None:
        owners = torch.arange(len(blocks), device=index.device).repeat_interleave(blocks, output_size=rows)
        rhs = rhs.index_select(1, owners)
    projected = torch.bmm(rhs, bank) if len(bank) == u else rhs @ bank[0]
    if c == 1:
        # A scalar head needs only one vector per edge, with no padding.
        return (lhs * projected.index_select(1, index)).sum(-1, keepdim=True)
    slots = rows * k
    consecutive = slots == edges and not (index[1:] < index[:-1]).any()
    if not consecutive:
        positions = _bmm_edges(index, k, counts, blocks)
        lhs = lhs.new_zeros(u, slots, a).index_copy_(1, positions, lhs)
    z = torch.bmm(lhs.reshape(u * rows, k, a), projected.view(u * rows, a, c)).view(u, slots, c)
    return z if consecutive else z.index_select(1, positions)


def _project(layer, left, right, budget, *, right_index=None, python_index=False, pad=False):
    tower = type(layer) is SparseCGProduct
    if tower and (not isinstance(left, (list, tuple)) or not left or not isinstance(right, (list, tuple))):
        return
    x = left[0] if tower else left
    if (not torch.is_tensor(x) or x.device.type != "cpu" or not x.ndim or not len(x)
            or not channel_kernel_enabled(x, layer.training, planned=True, portable=True)
            or (x.dtype == torch.float32 and not full_precision_matmul())
            or torch.are_deterministic_algorithms_enabled()
            or not all(can_inline(m) for m in layer.modules())):
        return
    terms = _terms(layer, x)
    if terms is None:
        return
    widths, paths, tables, weight, scale = terms
    a, b, c = map(sum, widths)
    n, u = len(x), layer.channels if tower else layer.mul
    channels = not tower and layer.path_channel_coupling
    banks = u if channels else 1
    # Live tables and their adjoints, packed values and the retained
    # partial projection for a force-loss backward. Count the index maps.
    entries = sum(widths[0][i] * widths[1][j] * widths[2][k] for i, j, k in paths)
    index_bytes = 16 * entries
    plan = None
    right_rows = n
    if right_index is not None:
        if (tower or type(right) not in (torch.Tensor, torch.nn.Parameter) or right.ndim != 2
                or right.layout != torch.strided or right.device != x.device or right.dtype != x.dtype):
            return
        right_rows = len(right)
        plan = _indexed_rows(right_index, python_index, right_rows, n, a, c, budget, pad=pad)
        if plan is None:
            return
        if (torch.is_grad_enabled() and any(t.requires_grad for t in (left, right, weight))
                and any(t.is_inference() for t in (left, right, weight, right_index))):
            return
        index_bytes += plan.planning
        scratch = u * (n * (a + 2 * c) + (right_rows + plan.rows) * b + plan.rows * a * c)
        # A scalar readout retains both the gathered projection and
        # the edge product on the mixed derivative path.
        scratch += u * (2 * n * a if c == 1 else plan.rows * plan.width * (a + c))
    else:
        scratch = n * u * (a + b + b * c + 2 * c)
    scratch += banks * (a * b * c + 2 * entries)
    size = 3 * scratch * x.element_size() + index_bytes
    backend_workspace("recipe_contractions", size)
    if budget is not None and size > budget:
        return
    dest, source, shapes = _slots(widths, paths, plan is not None)

    def valid(t, shape):
        return (type(t) in (torch.Tensor, torch.nn.Parameter) and t.shape == shape
                and t.layout == torch.strided and t.dtype == x.dtype and t.device == x.device)

    if (not valid(weight, (banks * len(paths),)) or not valid(scale, (len(paths),)) or scale.requires_grad
            or any(not valid(t, s) or t.requires_grad for t, s in zip(tables, shapes, strict=True))):
        return
    if tower:
        for seq in (left, right):
            if len(seq) != len(widths[0]) or any(not valid(t, (n, u, s)) for t, s in zip(seq, widths[0])):
                return
        lhs = torch.cat(left, -1)
        rhs = lhs if right is left else torch.cat(right, -1)
    else:
        if not valid(left, (n, u * a)) or not valid(right, (right_rows, u * b)):
            return
        def unpack(z, axis):
            parts = [v.unflatten(1, (u, d)) for v, d in zip(z.split([u * d for d in axis], 1), axis)]
            if plan is not None:
                parts = [v.transpose(0, 1) for v in parts]
            return torch.cat(parts, 2)
        lhs, rhs = unpack(left, widths[0]), unpack(right, widths[1])
    raw = torch.cat([t.flatten() for t in tables])
    w = weight.reshape(len(paths), banks).T
    factors = w * scale
    finfo = torch.finfo(x.dtype)
    # Contracting one side with the coefficients first changes the dynamic
    # range of forward and backward intermediates. Avoid extreme operands
    # even if a small multiplier would make the final answer finite.
    peak = _peak(lhs)
    peaks = peak, peak if lhs is rhs else _peak(rhs), _peak(raw), _peak(factors)
    # dBank can sum over rows before multiplying by a zero table
    # coefficient. Guard that reduction as well as the angular sums.
    reduction = n if channels else n * u
    magnitude = math.prod(peaks)
    limit = finfo.max / (2 * a * b * reduction)
    if max(peaks) > math.sqrt(finfo.max) or magnitude > limit:
        return
    if torch.is_grad_enabled() and any(t.requires_grad for t in (lhs, rhs, weight)):
        # With a local squared loss the bank adjoint accumulates
        # 2*z*x*y before using the table, even at a zero coefficient.
        # Each peak is at least one. This also covers 2*z*x in a shared
        # projection and the opposite contraction order. External loss
        # scaling and arbitrary upstream adjoints need separate checks.
        if magnitude * peaks[0] * peaks[1] > limit:
            return
    multiples = factors.index_select(1, source)
    values = multiples * raw
    if (((factors.abs() < finfo.tiny) & (w != 0) & (scale != 0)).any()
            or ((values.abs() < finfo.tiny) & (multiples != 0) & (raw != 0)).any()):
        return
    # Weights are shared over rows. Assemble a live bank, then contract
    # the two angular axes in turn. No path weights are cached or detached.
    flat = raw.new_zeros(banks, a * b * c).index_copy_(1, dest, values)
    if plan is not None:
        z = _indexed_product(lhs, rhs, flat.view(banks, b, a * c), plan, c).transpose(0, 1)
    elif channels:
        bank = flat.view(banks, a, b * c)
        first = torch.bmm(lhs.transpose(0, 1), bank).view(u, n, b, c)
        z = (first * rhs.transpose(0, 1).unsqueeze(-1)).sum(2).transpose(0, 1)
    else:
        first = lhs.reshape(-1, a) @ flat.view(a, b * c)
        if c == 1:
            z = (first.view(n, u, b) * rhs).sum(-1, keepdim=True)
        else:
            z = torch.bmm(rhs.reshape(-1, 1, b), first.view(-1, b, c)).view(n, u, c)
    blocks = z.split(widths[2], -1)
    if tower:
        return [v.clone(memory_format=torch.contiguous_format) for v in blocks]
    return torch.cat([v.flatten(1) for v in blocks], 1)


def packed_cg(layer, left, right, *, budget, right_index=None, python_index=False, indexed=False, pad=False):
    """Evaluate a measured static coupling or request a full reference replay."""
    if indexed and right_index is None:
        decline_product()
    if not indexed and right_index is not None:
        right = right[right_index] if python_index else gather_sender(right, right_index)
        right_index = None
    result = _project(layer, left, right, budget, right_index=right_index, python_index=python_index, pad=pad)
    if result is None:
        decline_product()
    return result
