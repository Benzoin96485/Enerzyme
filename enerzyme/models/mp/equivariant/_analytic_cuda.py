"""Channel-diagonal polynomials with an optional right endpoint gather.

For fixed channel u, X, Y, W and Z occupy slots 0, 1, 2 and 3.
Each monomial has one coefficient and one column in each of the four
slots. Choosing which slot to write gives either the original product
or one of its three pullbacks. Applying this rule again differentiates
a force loss without materializing per-edge environments or Jacobians.
"""

from functools import lru_cache

import torch
import triton
import triton.language as tl

from ..fusion_cost import BackendTrial
from ..nn.md_kernels import product_trial
from ..ops.triton_support import LAUNCH_ERRORS, requires_tensor_path, toolchain_unavailable


@triton.jit
def _column_offset(channel, stride, start: tl.constexpr, step: tl.constexpr):
    # A narrow view can still span more than 2**31 elements. Widen
    # before multiplying by the input or cotangent's column stride.
    return (start + channel.to(tl.int64) * step) * stride


@triton.jit(debug=True)
def _contract(
    A,
    B,
    C,
    Endpoint,
    D,
    edges,
    centers,
    sa,
    sb,
    sc,
    sd,
    ka,
    kb,
    kc,
    WRAP: tl.constexpr,
    U: tl.constexpr,
    ROWS: tl.constexpr,
    TERMS: tl.constexpr,
    N: tl.constexpr,
    INDEX: tl.constexpr,
    REDUCE: tl.constexpr,
):
    lane = tl.arange(0, ROWS * U)
    row = tl.program_id(0).to(tl.int64) * ROWS + lane // U
    channel = lane % U
    valid = row < edges
    if Endpoint is not None:
        j = tl.load(Endpoint + row, valid, 0).to(tl.int64)
        if WRAP:
            j = tl.where(j < 0, j + centers, j)
        bounded = (j >= 0) & (j < centers)
        tl.device_assert(bounded | ~valid, "Invalid channel endpoint")
        valid = valid & bounded
    else:
        j = row
    aa = A + (j if INDEX == 0 else row) * sa
    bb = B + (j if INDEX == 1 else row) * sb
    cc = C + (j if INDEX == 2 else row) * sc
    acc = tl.full((ROWS * U,), 0.0, A.dtype.element_ty)
    # Each entry contains four (offset, channel stride) pairs, the
    # coefficient and a flag ending one output column. Read the Python
    # constants directly so this works on frontends without tl.tuple.
    for t in tl.static_range(N):
        a = tl.load(aa + _column_offset(channel, ka, TERMS.value[t][0], TERMS.value[t][1]), valid, 0.0)
        b = tl.load(bb + _column_offset(channel, kb, TERMS.value[t][2], TERMS.value[t][3]), valid, 0.0)
        c = tl.load(cc + _column_offset(channel, kc, TERMS.value[t][4], TERMS.value[t][5]), valid, 0.0)
        # Materialize each normalization in the working precision. A
        # default FP32 literal would round a wide coefficient too early.
        factor = tl.full((), TERMS.value[t][8], A.dtype.element_ty)
        acc += (a * b) * (c * factor)
        if TERMS.value[t][9]:
            if REDUCE:
                total = tl.sum(tl.reshape(acc, (ROWS, U)), 0)
                tl.store(D + tl.program_id(0).to(tl.int64) * sd + TERMS.value[t][6] + tl.arange(0, U), total)
            elif INDEX == 3:
                ptr = D + j * sd + TERMS.value[t][6] + channel * TERMS.value[t][7]
                tl.atomic_add(ptr, acc, valid, sem="relaxed")
            else:
                # Never return an uninitialized value on a malformed index,
                # even if device assertions were compiled out.
                ptr = D + row * sd + TERMS.value[t][6] + channel * TERMS.value[t][7]
                tl.store(ptr, tl.where(valid, acc, float("nan")), row < edges)
            acc = tl.full((ROWS * U,), 0.0, A.dtype.element_ty)


def _angular(a, b, c):
    if 1 in (a, b, c):
        for i in range(max(a, b, c)):
            yield i % a, i % b, i % c, 1
    else:
        # The only other admitted path is the real vector cross product.
        for k in range(3):
            yield (k + 1) % 3, (k + 2) % 3, k, 1
            yield (k + 2) % 3, (k + 1) % 3, k, -1


@lru_cache(128)
def _terms(left, right, output, paths, factors):
    terms = []
    xs, ys, zs = left.slices(), right.slices(), output.slices()
    for t, ((i, j, k, u, a, b, c, d), f) in enumerate(zip(paths, factors, strict=True)):
        for x, y, z, s in _angular(a, b, c):
            terms.append(((xs[i].start + x, a), (ys[j].start + y, b), (t * u, 1), (zs[k].start + z, c), s * f / d))
    return tuple(terms)


@lru_cache(512)
def _program(terms, target):
    # Preserve path order within every destination. Unused input
    # irreps need a zero gradient even when all outputs are written.
    order = tuple(i for i in range(4) if i != target) + (target,)
    groups = {}
    for t in terms:
        groups.setdefault(t[target], []).append(t)
    entries = tuple(
        (*sum((term[i] for i in order), ()), term[4], j == len(group) - 1)
        for group in groups.values()
        for j, term in enumerate(group)
    )
    # Direct Triton constants use plain tuples. Generated programs retain
    # the identity keys of the interned column representation.
    return order, type(terms)(entries), len(groups)


def reduction_blocks(edges, width):
    return triton.cdiv(edges, 1024 // width)


def _tensor_product(data, index, spec, target):
    """Interpret the very same columns for cotangents without raw storage."""
    terms, width, sizes, wrap, generate = spec
    order, entries, _ = _program(terms, target)
    endpoint = -1 if index is None else order.index(1)
    if index is not None:
        if wrap:
            index = torch.where(index < 0, index + sizes[1][0], index)
        if endpoint != 3:
            data[endpoint] = data[endpoint].index_select(0, index)

    def block(t, start, step):
        # A full slice can become aten::alias, unsupported by legacy vmap.
        return t if start == 0 and step == 1 and t.shape[-1] == width else t[..., start:start + width * step:step]

    columns, pieces = [], []
    stack = []
    for i, si, j, sj, k, sk, dst, step, factor, end in entries:
        a = block(data[0], i, si)
        b = block(data[1], j, sj)
        c = block(data[2], k, sk)
        term = (a * c) * (b * factor) if generate else (a * b) * (c * factor)
        # Match the generated pairwise tree without keeping an edge tensor
        # for every term. The direct kernel simply accumulates left to right.
        span = 1
        while stack and (end or not generate or stack[-1][0] == span):
            n, left = stack.pop()
            term = left + term
            span += n
        if end:
            pieces.append(term)
            columns.extend(range(dst, dst + step * width, step))
        else:
            stack.append((span, term))
    # Unused irreps have zero derivative. Multiple edges may read the
    # same right endpoint, and shared weights sum over all edge rows.
    values = torch.cat(pieces, dim=-1)
    del pieces
    if columns == list(range(sizes[target][-1])):
        rows = values
    else:
        ids = torch.tensor(columns, dtype=torch.long, device=values.device)
        rows = values.new_zeros(sizes[0][0], sizes[target][-1]).index_copy(-1, ids, values)
    if endpoint == 3:
        return values.new_zeros(sizes[target]).index_add(0, index, rows)
    return rows.sum(0) if len(sizes[target]) == 1 else rows


class _Triple(torch.autograd.Function):
    """Check the initial operands here, then check each pullback once in backward."""

    @staticmethod
    def forward(ctx, a, b, c, index, spec, target, trial=None):
        if trial is None and requires_tensor_path(a, b, c, index):
            return None
        terms, u, sizes, wrap, generate = spec
        order, entries, count = _program(terms, target)
        ctx.save_for_backward(a, b, c, index)
        ctx.spec, ctx.order = spec, order
        ctx.trial = trial or BackendTrial("recipe_contractions", counts=product_trial())
        ctr = -1 if index is None else order.index(1)
        # A saved-tensor hook can restore equivalent endpoints with a
        # different stride. Both kernels address these as Index + row.
        if index is not None and (index.is_neg() or not index.is_contiguous()):
            index = index.resolve_neg().contiguous()
        if generate:
            from ._triton_polynomial import row_product

            return row_product((a, b, c), index, sizes, target, ctr, wrap, u, entries, count)
        if ctr == 3 and torch.are_deterministic_algorithms_enabled():
            # Only the adjoint of the indexed slot uses an atomic scatter.
            ctx.trial.decline()
            return _tensor_product([a, b, c], index, spec, target)
        reduce = len(sizes[target]) == 1
        # Shared weight gradients reduce a block of rows before a
        # final sum. Row weights and ordinary outputs have no reduction.
        rows = (1024 if reduce else 256) // u
        blocks = reduction_blocks(sizes[0][0], u) if reduce else triton.cdiv(sizes[0][0], rows)
        shape = (blocks, sizes[target][0]) if reduce else sizes[target]
        result = a.new_zeros(shape) if ctr == 3 or count * u != shape[-1] else a.new_empty(shape)
        # Raw pointers do not encode PyTorch's lazy negative bit. This
        # also applies to cotangents passed in by recursive pullbacks.
        data = tuple(v.resolve_neg() for v in (a, b, c))
        _contract[(blocks,)](
            *data,
            index,
            result,
            sizes[0][0],
            sizes[1][0],
            *(v.stride(0) if v.ndim == 2 else 0 for v in data),
            result.stride(0),
            *(v.stride(-1) for v in data),
            wrap,
            u,
            rows,
            entries,
            len(entries),
            ctr,
            reduce,
        )
        return result.sum(0) if reduce else result

    @staticmethod
    def backward(ctx, grad):
        a, b, c, index = ctx.saved_tensors
        # Exchange each active input with the adjoint. Reuse the same
        # order for all derivatives with the same target.
        live = dict(zip(ctx.order, (a, b, c, grad)))
        # Saved tensor hooks can also supply wrappers. Check once before
        # launching any recursive program and revoke the original trial.
        fallback = requires_tensor_path(a, b, c, index, grad)
        if fallback:
            ctx.trial.decline()

        def pull(i):
            if ctx.needs_input_grad[i]:
                k = ctx.order[i]
                data = [live[t] for t in range(4) if t != k]
                if fallback:
                    # A nested Function would detach a hidden batch from its graph.
                    return _tensor_product(data, index, ctx.spec, k)
                return _Triple.apply(*data, index, ctx.spec, k, ctx.trial)

        return pull(0), pull(1), pull(2), None, None, None, None


def fused(tp, x, y, w, idx, paths, python_index):
    u = paths[0].width
    terms = _terms(tp.irreps_in1, tp.irreps_in2, tp.irreps_out, paths, tuple(t.path_weight for t in tp.instructions))
    sizes = tuple(tuple(v.shape) for v in (x, y, w)) + ((len(x), tp.irreps_out.dim),)
    try:
        return _Triple.apply(x, y, w, idx, (terms, u, sizes, python_index and idx is not None, False), 3)
    except LAUNCH_ERRORS as exc:
        if not toolchain_unavailable(exc):
            raise
