"""Row-weighted uuu couplings sharing the same right operand on CPU."""

from functools import lru_cache
import math
from typing import NamedTuple

import torch
from e3nn import o3

from ..backend_precision import full_precision_matmul
from ..nn.guards import can_inline
from .e3nn.dispatch import _GeneratedKernel


class _Plan(NamedTuple):
    widths: tuple
    factors: torch.Tensor
    simple: tuple
    tables: dict
    groups: tuple
    bank: int
    packed: int
    outer: tuple


def shared_right(left, right, output, paths):
    """Require distinct output slots and reuse of a non-analytic right operand."""
    if not 1 <= len(paths) <= 256 or sorted(k for _, _, k in paths) != list(range(len(output))):
        return False
    seen = set()
    for i, j, k in paths:
        dims = left[i].ir.dim, right[j].ir.dim, output[k].ir.dim
        if min(dims) > 1 and dims != (3, 3, 3):
            if j in seen:
                return True
            seen.add(j)
    return False


@lru_cache(maxsize=64)
@torch.inference_mode(False)
def _layout(left, right, output, instructions, specialized, dtype):
    """Cache only static indices, analytic constants and workspace dimensions."""
    paths = [(t.i_in1, t.i_in2, t.i_out) for t in instructions]
    if not shared_right(left, right, output, paths):
        return
    simple, widths, factors = [], [], []
    groups, tables = {}, {}
    for p, t in enumerate(instructions):
        i, j, k = t.i_in1, t.i_in2, t.i_out
        u = left[i].mul
        a, b, c = left[i].ir.dim, right[j].ir.dim, output[k].ir.dim
        if (t.connection_mode != "uuu" or not t.has_weight or t.path_shape != (u,)
                or right[j].mul != u or output[k].mul != u or not 1 <= u <= 256 or max(a, b, c) > 16):
            return
        factor = t.path_weight
        cross = a == b == c == 3
        if specialized and (a == 1 or b == 1 or cross):
            simple.append((p, i, j, k, cross))
            factor /= math.sqrt(6 if cross else c)
        else:
            if specialized and c == 1:
                table = torch.eye(a, device="cpu", dtype=dtype).reshape(-1, 1)
                factor /= math.sqrt(a)
            else:
                table = f"_w3j_{left[i].ir.l}_{right[j].ir.l}_{output[k].ir.l}"
                tables[table] = (a, b, c)
            groups.setdefault(j, {}).setdefault(i, []).append((p, k, c, table))
        widths.append(u)
        factors.extend([factor] * u)
    plan, outer = [], []
    packed = bank = 0
    for j, pairs in groups.items():
        paths = [path for group in pairs.values() for path in group]
        sizes = [c for _, _, c, _ in paths]
        a = sum(left[i].ir.dim for i in pairs)
        cols = a * right[j].ir.dim
        bank += cols * sum(sizes)
        if bank > 2**18:
            return
        outer.append(cols * right[j].mul)
        packed += (a + right[j].ir.dim) * right[j].mul
        blocks = [[table for _, _, _, table in group] for group in pairs.values()]
        plan.append((j, tuple(pairs), blocks, sizes, [(p, k) for p, k, _, _ in paths]))
    return _Plan(tuple(widths), torch.tensor(factors, dtype=dtype, device="cpu"), tuple(simple),
                 tables, tuple(plan), bank, packed, tuple(outer))


def _slots(x, layout):
    return [v.unflatten(1, (t.mul, t.ir.dim))
            for v, t in zip(x.split([t.dim for t in layout], 1), layout, strict=True)]


def _peak(x):
    lo, hi = torch.aminmax(x.detach())
    value = max(abs(lo.item()), abs(hi.item()))
    return max(value, 1.) if math.isfinite(value) else math.inf


def grouped_product(tp, x, y, weights, budget):
    """Form each ordered outer product once and project all its output paths together."""
    if (type(tp) is not o3.TensorProduct or tp.shared_weights or tp.internal_weights or weights is None
            or not isinstance(tp._compiled_main_left_right, (torch.fx.GraphModule, torch.jit.ScriptModule, _GeneratedKernel))
            or not all(can_inline(m) for m in tp.modules())
            or x.device.type != "cpu" or x.dtype not in (torch.float32, torch.float64)
            or (x.dtype == torch.float32 and not full_precision_matmul())
            or torch.are_deterministic_algorithms_enabled() or x.ndim != 2 or not len(x)
            or any(t.shape != (len(x), width) or t.dtype != x.dtype or t.device != x.device or t.layout != torch.strided
                   for t, width in ((x, tp.irreps_in1.dim), (y, tp.irreps_in2.dim), (weights, tp.weight_numel)))):
        return
    plan = _layout(tp.irreps_in1, tp.irreps_in2, tp.irreps_out, tuple(tp.instructions), tp._specialized_code, x.dtype)
    if plan is None:
        return
    if budget is not None:
        from ..fusion_cost import backend_workspace

        # A gradient through a pullback may retain all groups. Include scaled
        # weights, packed inputs, projected values, their adjoints and banks.
        tracked = torch.is_grad_enabled() and any(t.requires_grad for t in (x, y, weights))
        outer = sum(plan.outer) if tracked or tp.training else max(plan.outer)
        row = outer + plan.packed + tp.weight_numel + tp.irreps_out.dim
        size = (3 * len(x) * row + 2 * plan.bank + plan.factors.numel()) * x.element_size()
        backend_workspace("recipe_contractions", size)
        if size > budget:
            return
    live = {}
    for name, shape in plan.tables.items():
        value = getattr(tp._compiled_main_left_right, name, None)
        if (not torch.is_tensor(value) or value.requires_grad or value.shape != shape
                or value.device != x.device or value.dtype != x.dtype or value.layout != torch.strided):
            return
        live[name] = value.flatten(0, 1)
    # Changing the order of weighting and projection can overflow a
    # partial sum even if the final weighted answer fits. Bound all
    # factors separately (including the live coefficient tables).
    # Each output column sees at most 16² nonzeros from one block.
    finfo = torch.finfo(x.dtype)
    peaks = (_peak(x), _peak(y), _peak(weights), _peak(plan.factors),
             max((_peak(matrix) for matrix in live.values()), default=1.))
    if max(peaks) > math.sqrt(finfo.max) or math.prod(peaks) > finfo.max / (2 * 16**2):
        return
    # Applying normalization to the dynamic weight first can lose a
    # representable result and its pullback when the weight is subnormal.
    scaled = weights * plan.factors
    if ((scaled.abs() < finfo.tiny) & (weights != 0) & (plan.factors != 0)).any():
        return
    left, right = _slots(x, tp.irreps_in1), _slots(y, tp.irreps_in2)
    w = scaled.unsqueeze(-1).split(plan.widths, 1)
    result = [None] * len(tp.irreps_out)
    for p, i, j, k, cross in plan.simple:
        if cross:
            term = torch.linalg.cross(left[i], right[j]) * w[p]
        else:
            scalar, other = (left[i], right[j]) if left[i].shape[-1] == 1 else (right[j], left[i])
            term = other * (w[p] * scalar)
        result[k] = term.flatten(1)
    for j, indices, blocks, sizes, paths in plan.groups:
        # cat_i(X_i) ⊗ Y_j = cat_i(X_i ⊗ Y_j). Only paths from the same
        # pair share matrix rows. The original weight and output orders differ.
        banks = [torch.cat([live[t] if isinstance(t, str) else t for t in group], 1) for group in blocks]
        bank = torch.block_diag(*banks) if len(banks) > 1 else banks[0]
        # Keep channels contiguous in [row, angular pair, channel] so the
        # product and both pullbacks stream over channels, including odd l.
        src = torch.cat([left[i].transpose(1, 2) for i in indices], 1)
        rhs = right[j].transpose(1, 2).contiguous()
        projected = (bank.T @ (src.unsqueeze(2) * rhs.unsqueeze(1)).flatten(1, 2)).transpose(1, 2)
        for (p, k), z in zip(paths, projected.split(sizes, -1), strict=True):
            result[k] = (z * w[p]).flatten(1)
    return torch.cat(result, 1)
