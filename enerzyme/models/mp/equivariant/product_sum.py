"""Reduce externally weighted channel products directly onto their endpoints."""

from functools import lru_cache
import math
from typing import NamedTuple

import torch

from ..nn.guards import can_inline
from ..nn.md_kernels import md_cuda_enabled, staged_tables
from ..ops.scatter import gather_sender, scatter_sum


class Layout(NamedTuple):
    paths: tuple
    tables: tuple
    offsets: torch.Tensor
    base: torch.Tensor
    positions: torch.Tensor
    scales: torch.Tensor
    channels: int
    output: int
    columns: int
    order: torch.Tensor | None
    inverse: torch.Tensor | None


@lru_cache(maxsize=64)
@torch.inference_mode(False)
def _layout(left, right, output, instructions, specialized, device):
    """Cache indices and normalization only. Read every Wigner buffer at execution."""
    if not instructions or not left or not right or not output:
        return
    u = left[0].mul
    if not 1 <= u <= 256 or len(instructions) > 256:
        return
    paths, tables = [], []
    mode = instructions[0].connection_mode
    if mode not in ("uvu", "uuu"):
        return
    paired = mode == "uuu"
    v = u if paired else 1
    if any(term.mul != v for term in right):
        return
    dims = [term.ir.dim for term in right]
    width = columns = 0
    xs, ys, zs = left.slices(), right.slices(), output.slices()
    for t in instructions:
        i, j, k = t.i_in1, t.i_in2, t.i_out
        if (t.connection_mode != mode or not t.has_weight or t.path_shape != ((u,) if paired else (u, 1))
                or (left[i].mul, output[k].mul) != (u, u)):
            return
        a, b, c = left[i].ir.dim, right[j].ir.dim, output[k].ir.dim
        if max(a, b, c) > 16:
            return
        paths.append((xs[i].start, width, zs[k].start, a, c))
        columns = max(columns, c)
        width += a * c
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
    for t, (_, start, _, a, c) in zip(instructions, paths, strict=True):
        i, j, k = t.i_in1, t.i_in2, t.i_out
        first, b = ys[j].start // v, right[j].ir.dim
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
    return Layout(tuple(paths), tuple(tables), torch.tensor(paths, device=device, dtype=torch.int32),
                  base.to(device), torch.tensor(positions, device=device, dtype=torch.long),
                  torch.tensor(scales, device=device, dtype=torch.float32), u, output.dim, columns, order, inverse)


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


def _accelerated(tp, x, y, w, index, n, source):
    from e3nn import o3

    if (type(tp) is not o3.TensorProduct or tp.training or tp.internal_weights or tp.shared_weights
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
    if (layout is None or w.shape[1] != layout.channels * len(layout.paths)
            or (index is None) != (layout.order is not None)):
        return
    # Bound the dense angular workspace for a paired-channel gate.
    if layout.order is not None and len(w) * layout.channels * layout.base.shape[1] > 2**25:
        return
    backend = _backend()
    if backend is None:
        return
    bank = _coefficients(layout, tp._compiled_main_left_right)
    if bank is not None:
        return backend(x, y, w, index, n, layout, bank, source)


def product_sum(tp, x, y, weights, index, size, source=None, *, python_index=True):
    """Keep the literal layer and sum for unsupported layouts and ordinary calls."""
    if not torch.compiler.is_compiling() and md_cuda_enabled(x):
        rows = source
        if source is not None and python_index and source.dtype in (torch.int32, torch.int64):
            rows = torch.where(source < 0, source + len(x), source)
        result = _accelerated(tp, x, y, weights, index, size, rows)
        if result is not None:
            return result
    if source is not None:
        x = x[source] if python_index else gather_sender(x, source)
    return scatter_sum(tp(x, y, weights), index, size)


def channel_product(tp, x, y, weights):
    """Row-local coupling with one right operand per feature channel."""
    if not torch.compiler.is_compiling() and md_cuda_enabled(x):
        result = _accelerated(tp, x, y, weights, None, len(x), None)
        if result is not None:
            return result
    return tp(x, y, weights)
