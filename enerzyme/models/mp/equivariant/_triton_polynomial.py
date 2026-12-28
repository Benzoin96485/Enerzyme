"""Static FP32 row code for four-slot polynomials with repeated column reads."""

from functools import lru_cache
from itertools import count
import linecache
import math
import weakref

import torch
import triton
import triton.language as tl


def _sum(products):
    # A balanced sum bounds the dependency chain for high angular degrees.
    while len(products) > 1:
        products = [f"({x} + {y})" for x, y in zip(products[::2], products[1::2])] + (
            products[-1:] if len(products) % 2 else []
        )
    return products[0]


def _source(entries, channels, endpoint, wrap):
    """Emit only tensor reads, products and sums of checked numeric constants.

    An entry gives the start and stride of three input columns and one
    destination, a coefficient and a flag marking the final term of the
    destination. Common reads appear only once, even across output paths.
    """
    lanes = max(32, channels)
    lines = [
        "def row(A, B, C, Index, D, edges, centers, sa, sb, sc, sd):",
        f"    lane = tl.arange(0, {lanes})",
        f"    row = tl.program_id(0).to(tl.int64) * {lanes // channels} + lane // {channels}",
        f"    u = lane % {channels}",
        "    valid = row < edges",
    ]
    if endpoint >= 0:
        lines.append("    j = tl.load(Index + row, valid, 0).to(tl.int64)")
        if wrap:
            lines.append("    j = tl.where(j < 0, j + centers, j)")
        lines.extend([
            "    bounded = (j >= 0) & (j < centers)",
            '    tl.device_assert(bounded | (row >= edges), "Invalid channel endpoint")',
            "    valid = valid & bounded",
            "    j = tl.where(valid, j, 0)",
        ])
    for i, name in enumerate("ABCD"):
        offset = "j" if i == endpoint else "row"
        lines.append(f"    p{i} = {name} + {offset} * s{name.lower()}")

    # Store each completed component before loading the next group's
    # private inputs. Keeping all loads live inflates register pressure.
    reads, products = {}, []
    for entry in entries:
        values = []
        for i in range(3):
            start, stride = map(int, entry[2 * i:2 * i + 2])
            key = (i, start, stride)
            if key not in reads:
                name = f"v{len(reads)}"
                reads[key] = name
                lines.append(f"    {name} = tl.load(p{i} + ({start} + {stride} * u), valid, 0.)")
            values.append(reads[key])
        a, b, c = values
        start, stride, coefficient, last = entry[6:]
        factor = float(coefficient)
        if not math.isfinite(factor):
            raise ValueError("Invalid polynomial coefficient")
        # Apply row weights before summing to avoid an overflowing unscaled sum.
        products.append(f"(({a} * {c}) * ({b} * {factor!r}))")
        if last:
            dest = f"p3 + ({int(start)} + {int(stride)} * u)"
            value = _sum(products)
            if endpoint == 3:
                lines.append(f'    tl.atomic_add({dest}, {value}, valid, sem="relaxed")')
            elif endpoint >= 0:
                lines.append(f'    tl.store({dest}, tl.where(valid, {value}, float("nan")), row < edges)')
            else:
                lines.append(f"    tl.store({dest}, {value}, valid)")
            products = []
    return "\n".join(lines) + "\n"


_NAMES = count()


@lru_cache(maxsize=64)
def _kernel(entries, channels, endpoint, wrap):
    # No identifier, expression or other text comes from the recipe.
    # Some Triton versions inspect the source again on first launch or
    # recompilation. Keep it available only for this kernel's lifetime.
    source = _source(entries, int(channels), endpoint, wrap)
    filename = f"<enerzyme-polynomial-{next(_NAMES)}>"
    namespace = {"tl": tl, "__name__": __name__, "__builtins__": {"float": float}}
    linecache.cache[filename] = (len(source), None, source.splitlines(True), filename)
    try:
        exec(compile(source, filename, "exec"), namespace)
        # Each row has one edge bound. Without a gather the second
        # shape argument is unused and usually equals the same bound.
        dynamic = ["edges"] if endpoint >= 0 else ["edges", "centers"]
        kernel = triton.jit(namespace["row"], do_not_specialize=dynamic, debug=endpoint >= 0)
        weakref.finalize(kernel, linecache.cache.pop, filename, None)
        return kernel
    except Exception:
        linecache.cache.pop(filename, None)
        raise


def row_product(data, index, sizes, target, endpoint, wrap, u, entries, count):
    """Exchange any slot with the cotangent while preserving the right gather."""
    edges, centers = sizes[0][0], sizes[1][0]
    # Only the pullback of the indexed operand scatters. Delegate that
    # reduction to PyTorch when deterministic execution is required.
    separate = endpoint == 3 and torch.are_deterministic_algorithms_enabled()
    if separate:
        endpoint = -1
    shape = (edges, sizes[target][1]) if separate else sizes[target]
    a = data[0]
    result = a.new_zeros(shape) if endpoint == 3 or count * u != shape[1] else a.new_empty(shape)
    data = tuple(v if v.stride(-1) == 1 and not v.is_neg() else v.resolve_neg().contiguous() for v in data)
    fn = _kernel(entries, u, endpoint, wrap and endpoint >= 0)
    lanes = max(u, 32)
    with torch.cuda.device_of(a):
        fn[(triton.cdiv(edges, lanes // u),)](
            *data, index if endpoint >= 0 else a, result, edges, centers,
            *(v.stride(0) for v in data), result.stride(0), num_warps=lanes // 32,
        )
    if separate:
        if wrap:
            index = torch.where(index < 0, index + centers, index)
        return a.new_zeros(sizes[target]).index_add_(0, index, result)
    return result
