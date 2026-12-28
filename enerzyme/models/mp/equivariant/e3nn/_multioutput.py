"""Group e3nn linear projections sharing a single input irrep."""

import operator
from itertools import groupby
from typing import NamedTuple

import torch
from e3nn import o3

from ...backend_precision import full_precision_matmul
from ...nn.guards import can_inline
from ...nn.md_kernels import channel_kernel_enabled, md_cuda_enabled, staged_tables


class _Block(NamedTuple):
    channels: int
    dim: int
    paths: tuple
    scale: float
    where: str


class _Plan(NamedTuple):
    inputs: tuple
    weights: tuple
    blocks: tuple


def _match(owner, graph):
    """Consume the complete split FX program, including the actual scale placement."""
    nodes = iter(graph.graph.nodes)
    current = next(nodes)

    def take(target, *args, **kwargs):
        nonlocal current
        n = current
        kind = "call_function" if callable(target) else "call_method"
        if target in ("x", "w", "b"):
            kind = "placeholder"
        if n.op != kind or n.target != target or tuple(n.args) != args or n.kwargs != kwargs:
            raise ValueError
        current = next(nodes)
        return n

    def parts(value, widths):
        split = take("split", value, list(widths), -1)
        return [take(operator.getitem, split, i) for i in range(len(widths))]

    left, right = owner.irreps_in, owner.irreps_out
    sizes = tuple(t.dim for t in left)
    weights = tuple(t.path_shape[0] * t.path_shape[1] for t in owner.instructions)
    x, w = take("x"), take("w")
    take("b")
    shape = take(operator.getitem, take(getattr, x, "shape"), slice(None, -1))
    shape = take(operator.add, shape, (right.dim,))
    x = take("reshape", x, -1, left.dim)
    rows = take(operator.getitem, take(getattr, x, "shape"), 0)
    w = take("reshape", w, -1, sum(weights))
    xs = [take("reshape", a, rows, t.mul, t.ir.dim) for a, t in zip(parts(x, sizes), left)]
    outputs, groups = [None] * len(right), [[] for _ in left]
    for p, (path, piece) in enumerate(zip(owner.instructions, parts(w, weights))):
        i, k, scale = path.i_in, path.i_out, path.path_weight
        a, b = xs[i], take("reshape", piece, (left[i].mul, right[k].mul))
        where = "output"
        if current.target is operator.mul:
            if current.args[0] is a:
                a, where = take(operator.mul, a, scale), "input"
            else:
                b, where = take(operator.mul, b, scale), "weight"
        # e3nn's JIT preparation canonicalizes both argument lists.
        if "dims" in current.kwargs:
            y = take(torch.tensordot, a, b, dims=((1,), (0,)), out=None)
        else:
            y = take(torch.tensordot, a, b, ([1], [0]), out=None)
        if where == "output" and scale != 1:
            y = take(operator.mul, y, scale)
        y = take("permute", y, [0, 2, 1]) if len(current.args) == 2 else take("permute", y, 0, 2, 1)
        outputs[k] = take("reshape", y, rows, right[k].dim)
        groups[i].append((p, k, scale, where))
    out = take("reshape", take(torch.cat, outputs, dim=-1), shape)
    if current.op != "output" or current.args != (out,) or next(nodes, None) is not None:
        return
    blocks = []
    for t, paths in zip(left, groups):
        if len({(scale, where) for _, _, scale, where in paths}) != 1:
            return
        entries = tuple((p, k, right[k].dim) for p, k, _, _ in paths)
        blocks.append(_Block(t.mul, t.ir.dim, entries, *paths[0][2:]))
    return _Plan(sizes, weights, tuple(blocks))


def multioutput_plan(owner, lowered, *, single=False):
    """Match one path per output. Only explicit layout trials also support one per input."""
    if (type(owner) is not o3.Linear or not owner.internal_weights or not owner.shared_weights
            or owner.bias_numel or owner.weight.ndim != 1
            or (not single and len(owner.instructions) <= len(owner.irreps_in))
            or sorted(t.i_out for t in owner.instructions) != list(range(len(owner.irreps_out)))
            or not isinstance(lowered, torch.fx.GraphModule) or not can_inline(owner) or not can_inline(lowered)
            or lowered.code != lowered.graph.python_code("self").src):
        return
    try:
        return _match(owner, lowered)
    except (IndexError, ValueError, StopIteration):
        return


def _pack(plan, weight):
    pieces = weight.split(plan.weights)
    matrices = []
    for block in plan.blocks:
        cols = [pieces[p].reshape(block.channels, -1) for p, _, _ in block.paths]
        w = torch.cat(cols, 1) if len(cols) > 1 else cols[0]
        matrices.append(w * block.scale if block.where == "weight" else w)
    return matrices


def _batch(plan, weight, matrices):
    """Coalesce consecutive equal channel maps without a second weight bank."""
    for shape, run in groupby(zip(plan.blocks, matrices), key=lambda pair: pair[1].shape):
        blocks, values = zip(*run)
        n = len(blocks)
        # Limit row padding to the original volume. Pairs alone saved too
        # few launches to pay for padding in the measured frozen schedules.
        if n >= 3 and max(b.dim for b in blocks) * n <= 2 * sum(b.dim for b in blocks):
            if all(len(b.paths) > 1 for b in blocks):
                yield torch.stack(values)  # replaces the individual column packs
                continue
            p = blocks[0].paths[0][0]
            if all(len(b.paths) == 1 and b.where != "weight" and b.paths[0][0] == p + i
                   for i, b in enumerate(blocks)):
                yield weight.narrow(0, sum(plan.weights[:p]), n * values[0].numel()).view(n, *shape)
                continue
        yield from values


def _separate(matrices):
    for w in matrices:
        if w.ndim == 3:
            yield from w.unbind(0)
        else:
            yield w


def _matrices(kernel, plan, weight, *, batch=False):
    tables = staged_tables()
    if (tables is None or kernel.training or weight.requires_grad or type(weight) is not torch.nn.Parameter
            or not weight.is_contiguous() or weight.is_inference() or torch.is_inference_mode_enabled()):
        return _pack(plan, weight)
    # Replay warms and captures a private, frozen model on the same stream.
    stream = torch.cuda.current_stream(weight.device).cuda_stream if weight.is_cuda else None
    key = ("multioutput", kernel, stream, batch)
    stamp = (weight._version, weight.data_ptr(), weight.dtype, weight.device)
    entry = tables.get(key)
    if entry is None or entry[0] is not weight or entry[1] != stamp:
        if weight.is_cuda and torch.cuda.is_current_stream_capturing():
            return
        matrices = _pack(plan, weight)
        if batch:
            matrices = tuple(_batch(plan, weight, matrices))
        tables[key] = entry = (weight, stamp, matrices)
    return entry[2]


def multioutput_linear(kernel, plan, x, weight, bias, *, grouped=True, layouts=None):
    """Return None to retain the original generated call on unsupported inputs."""
    if (plan is None or torch.compiler.is_compiling() or torch.jit.is_tracing()
            or kernel.trace_adapter is not None or kernel._script_forward is not kernel._script.forward
            or not all(can_inline(m) for m in (kernel, kernel._fx, kernel._script))
            or not all(torch.is_tensor(t) for t in (x, weight, bias))
            or x.ndim != 2 or not x.numel() or x.shape[1] != sum(plan.inputs)
            or weight.shape != (sum(plan.weights),) or weight.device != x.device or weight.dtype != x.dtype
            or bias.numel() or x.layout != torch.strided or weight.layout != torch.strided
            or not channel_kernel_enabled(x, kernel.training, planned=True, portable=True)
            or torch.are_deterministic_algorithms_enabled()
            or (x.dtype == torch.float32 and not full_precision_matmul())):
        return
    packed = None
    if (layouts is not None and not layouts.get("unavailable") and staged_tables() is not None
            and not kernel.training and not weight.requires_grad and type(weight) is torch.nn.Parameter
            and weight.is_contiguous() and not weight.is_neg() and not weight.is_inference()
            and x.dtype == torch.float32 and md_cuda_enabled(x)):
        layouts["attempts"] += 1
        try:
            from ._layout_cuda import packed
        except ModuleNotFoundError as error:
            if error.name not in ("triton", "triton.language"):
                raise
    if not grouped and packed is None:
        return
    matrices = _matrices(kernel, plan, weight, batch=packed is not None)
    if matrices is None:
        return
    if packed is not None:
        y = packed(plan, x, weight, matrices, layouts)
        if y is not None or not grouped:
            return y
        matrices = _separate(matrices)
    result = [None] * len(plan.weights)
    for src, block, w in zip(x.split(plan.inputs, -1), plan.blocks, matrices):
        a = src.unflatten(-1, (block.channels, block.dim))
        if block.where == "input":
            a = a * block.scale
        y = a.transpose(1, 2).reshape(-1, block.channels) @ w
        if block.where == "output" and block.scale != 1:
            y = y * block.scale
        y = y.reshape(len(x), block.dim, -1).transpose(1, 2).flatten(1)
        widths = [width for _, _, width in block.paths]
        for (_, k, _), part in zip(block.paths, y.split(widths, 1) if len(widths) > 1 else (y,)):
            result[k] = part
    return torch.cat(result, 1)
