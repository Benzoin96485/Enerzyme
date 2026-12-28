"""Pack e3nn channels into magnetic-component rows for frozen, partitioned GEMMs."""

import torch
import triton
import triton.language as tl

from ...backend_precision import full_precision_matmul
from ...nn.md_kernels import channel_kernel_enabled, staged_tables
from ...ops.triton_support import LAUNCH_ERRORS, requires_tensor_path, toolchain_unavailable
from ._multioutput import _separate


@triton.jit
def _move(X, P, T, S, sx, sy, PACK: tl.constexpr):
    # One tile of an output path. X may have a non-unit last stride when packing.
    tile, row = tl.program_id(0), tl.program_id(1)
    t = T + 5 * tile
    d, count = tl.load(t), tl.load(t + 1)
    f, p, c = tl.load(t + 2), tl.load(t + 3), tl.load(t + 4)
    a = tl.load(S + tile)
    if d == 1:
        idx = tl.arange(0, 512)
        flats = X + (row * sx + (f + idx) * sy)
        blocks = P + (p + row * c + idx)
        oks = idx < count
        if PACK:
            xs = tl.load(flats, oks, 0.0)
            tl.store(blocks, tl.where(a == 1.0, xs, xs * a), oks)
        else:
            xs = tl.load(blocks, oks, 0.0)
            tl.store(flats, tl.where(a == 1.0, xs, xs * a), oks)
    else:
        i, j = tl.arange(0, 32), tl.arange(0, 16)
        flat = X + (row * sx + (f + i[:, None] * d + j[None, :]) * sy)
        block = P + (p + (row * d + j[:, None]) * c + i[None, :])
        ok = (i[:, None] < count) & (j[None, :] < d)
        if PACK:
            x = tl.load(flat, ok, 0.0)
            tl.store(block, tl.trans(tl.where(a == 1.0, x, x * a)), tl.trans(ok))
        else:
            x = tl.load(block, tl.trans(ok), 0.0)
            tl.store(flat, tl.trans(tl.where(a == 1.0, x, x * a)), ok)


def _widths(plan):
    return tuple(w for _, w in sorted((k, w) for b in plan.blocks for _, k, w in b.paths))


def _layout(plan, side, n, device, batches=None):
    widths = plan.inputs if side == "input" else _widths(plan)
    tiles, scales, sizes = [], [], []
    packed = end = 0
    for i, b in enumerate(plan.blocks):
        if i == end:
            end += batches[len(sizes)] if batches else 1
            rows = n * max(block.dim for block in plan.blocks[i:end])
            sizes.append(0)
        d = b.dim
        paths = [(i, plan.inputs[i])] if side == "input" else [(k, w) for _, k, w in b.paths]
        stride = sum(w for _, w in paths)
        size = rows * (stride // d)
        sizes[-1] += size
        start = 0
        step = 512 if d == 1 else 32
        for k, width in paths:
            for channel in range(0, width // d, step):
                tiles.append(
                    [
                        d,
                        min(step, width // d - channel),
                        sum(widths[:k]) + channel * d,
                        packed + start + channel,
                        stride // d,
                    ]
                )
                scales.append(b.scale if b.where == side else 1.0)
            start += width // d
        packed += size
    if packed >= 2**31:
        return
    return (
        torch.tensor(tiles, dtype=torch.int32, device=device),
        torch.tensor(scales, dtype=torch.float32, device=device),
        sizes,
        sum(widths),
    )


def _eligible(x):
    return (
        type(x) is torch.Tensor
        and not requires_tensor_path(x)
        and not x.is_inference()
        and not x.is_neg()
        and not torch.is_inference_mode_enabled()
        and not torch.are_deterministic_algorithms_enabled()
        and x.dtype == torch.float32
        and channel_kernel_enabled(x, False, planned=True)
        and x.device.index == torch.cuda.current_device()
        and 0 < len(x) <= 65535
        and sum(d * s for d, s in zip(x.shape, x.stride())) < 2**31
    )


def _permute(flat, packed, layout, into):
    t, scale = layout[:2]
    _move[(len(t), len(flat))](flat, packed, t, scale, *flat.stride(), into)


def _apply(x, a, b, matrices):
    n = len(x)
    # Only the input tail is read by BMM. The inverse permutation never
    # visits the padded output rows.
    pin = x.new_empty(sum(a[2]))
    if pin.numel() > x.numel():
        pin.zero_()
    pout = x.new_empty(sum(b[2]))
    _permute(x, pin, a, True)
    for u, v, w in zip(pin.split(a[2]), pout.split(b[2]), matrices, strict=True):
        k, c = w.shape[-2:]
        if w.ndim == 3:
            torch.bmm(u.view(len(w), -1, k), w, out=v.view(len(w), -1, c))
        else:
            torch.mm(u.view(-1, k), w, out=v.view(-1, c))
    del pin, u
    out = x.new_empty(n, b[-1])
    _permute(out, pout, b, False)
    return out


def _native_vjp(grad, plan, weights):
    pieces = grad.split(_widths(plan), -1)
    dx = []
    for b, w in zip(plan.blocks, _separate(weights), strict=True):
        # Match the original per-output pullbacks. A change of autocast
        # policy after forward can overflow a single wider contraction
        # before the input scale and the FP32 accumulation are applied.
        cols = w.split([width // b.dim for _, _, width in b.paths], dim=1)
        terms = []
        for (_, k, _), wk in zip(b.paths, cols, strict=True):
            dy = pieces[k].reshape(len(grad), -1, b.dim).transpose(1, 2).reshape(-1, wk.shape[1])
            if b.where == "output" and b.scale != 1:
                dy = dy * b.scale
            x = (dy @ wk.T).to(grad.dtype)
            terms.append(x * b.scale if b.where == "input" else x)
        x = sum(terms[1:], terms[0]).reshape(len(grad), b.dim, -1).transpose(1, 2)
        dx.append(x.reshape(len(grad), -1))
    return torch.cat(dx, dim=1)


def _count(counts, key, n):
    if n:
        counts[key] = counts.get(key, 0) + n


def _event(counts, key, batches):
    counts[key] += 1
    _count(counts, "bmm", batches)
    if torch.cuda.is_current_stream_capturing():
        suffix = "" if key == "forward" else "_vjp"
        _count(counts, "captured" + suffix, 1)
        _count(counts, "captured_bmm" + suffix, batches)


def _unavailable(error, counts):
    if torch.cuda.is_current_stream_capturing() or not toolchain_unavailable(error):
        raise error
    counts["unavailable"] = True


class _Packed(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, layouts, plan, counts, *matrices):
        ctx.save_for_backward(weight, *matrices)
        ctx.layouts, ctx.plan, ctx.counts = layouts, plan, counts
        ctx.batches = sum(w.ndim == 3 for w in matrices)
        _count(counts, "bmm_attempts", ctx.batches)
        y = _apply(x, *layouts, matrices)
        _event(counts, "forward", ctx.batches)
        return y

    @staticmethod
    def backward(ctx, grad):
        _, *matrices = ctx.saved_tensors
        rest = (None,) * (4 + len(matrices))
        _count(ctx.counts, "bmm_attempts", ctx.batches)
        higher = torch.is_grad_enabled()
        # GPU autograd may run on another thread. The explicit trial was
        # checked at the forward, so check the device and arithmetic here.
        if not higher and _eligible(grad) and full_precision_matmul():
            try:
                dx = _apply(grad, *reversed(ctx.layouts), [w.transpose(-2, -1) for w in matrices])
            except LAUNCH_ERRORS as error:
                _unavailable(error, ctx.counts)
            else:
                _event(ctx.counts, "vjp", ctx.batches)
                return dx, *rest
        ctx.counts["higher"] += int(higher)
        return _native_vjp(grad, ctx.plan, matrices), *rest


def packed(plan, x, weight, matrices, counts):
    if (
        not _eligible(x)
        or any(
            not 1 <= b.dim <= 16 or not b.channels or any(not w or w % b.dim for _, _, w in b.paths)
            for b in plan.blocks
        )
        or max(sum(plan.inputs), sum(_widths(plan))) * len(x) >= 2**31
    ):
        return
    # No weights in this entry. Equal plans in one privately staged graph
    # share a small permutation description on their current stream.
    tables = staged_tables()
    batches = tuple(len(w) if w.ndim == 3 else 1 for w in matrices)
    key = ("linear_layout", plan, batches, len(x), x.device, torch.cuda.current_stream(x.device).cuda_stream)
    if key not in tables:
        if torch.cuda.is_current_stream_capturing():
            return
        layouts = tuple(_layout(plan, side, len(x), x.device, batches) for side in ("input", "output"))
        if any(t is None for t in layouts):
            return
        tables[key] = layouts
    try:
        return _Packed.apply(x, weight, tables[key], plan, counts, *matrices)
    except LAUNCH_ERRORS as error:
        _unavailable(error, counts)
