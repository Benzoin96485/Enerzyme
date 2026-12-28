"""Channel-preserving paths with per-edge or segmented receiver accumulation."""

import torch
import triton
import triton.language as tl

from ..nn.guards import recompute_vjp
from ..fusion_cost import BackendTrial
from ..nn.md_kernels import _product_event, product_trial
from ..ops.triton_support import (
    LAUNCH_ERRORS, is_batched, requires_tensor_path, resolve_neg, row_input, toolchain_unavailable,
)


# Runtime graph sizes only bound loops and endpoint checks. Keep one
# specialization across receiver tiles and changes to the edge count.
@triton.jit(do_not_specialize=["edges", "n", "nx"], debug=True)
def _segment_sum(X, H, W, Endpoint, Source, Paths, Out, edges, n, nx, sx, sh, sw, so,
                 C: tl.constexpr, K: tl.constexpr, D: tl.constexpr, ROWS: tl.constexpr):
    # Coalesce a run of equal destinations in registers. A run may
    # straddle tiles, and another path may address the same output slot.
    start = tl.program_id(0).to(tl.int64) * ROWS
    end = tl.minimum(start + ROWS, edges)
    entry = Paths + tl.program_id(1) * 8
    x0 = tl.load(entry)
    h0 = tl.load(entry + 1)
    o0 = tl.load(entry + 2)
    a = tl.load(entry + 3)
    channels = tl.load(entry + 5)
    u = tl.arange(0, C)[:, None]
    k = tl.arange(0, K)[None, :]
    wi = tl.load(entry + 6) + u * tl.load(entry + 7)
    col = o0 + k * channels + u
    mask = (k < D) & (u < channels)
    pending = tl.full((C, K), 0., X.dtype.element_ty)
    for e in range(start, end):
        j = tl.load(Endpoint + e).to(tl.int64)
        source = tl.load(Source + e).to(tl.int64)
        valid = (j >= 0) & (j < n) & (source >= 0) & (source < nx)
        tl.device_assert(valid, "Product reduction endpoint outside output")
        w = tl.load(W + e * sw + wi, u < channels, other=0.)
        total = tl.full((C, K), 0., X.dtype.element_ty)
        for r in range(a):
            x = tl.load(X + source * sx + x0 + r * channels + u, valid & (u < channels), other=0.)
            h = tl.load(H + e * sh + h0 + r * D + k, k < D, other=0.)
            total += x * h
        pending += total * w
        nxt = tl.load(Endpoint + e + 1, e + 1 < end, other=-1)
        if nxt != j:
            tl.atomic_add(Out + j * so + col, pending, mask & valid, sem="relaxed")
            pending = tl.full((C, K), 0., X.dtype.element_ty)


@triton.jit(do_not_specialize=["n", "nx"], debug=True)
def _contract(X, H, W, Endpoint, Source, Paths, Out, DX, DH, DW, P, Q, R, DG,
              n, nx, sx, sh, sw, so, sdx, sdw,
              U: tl.constexpr, C: tl.constexpr, K: tl.constexpr, LAST: tl.constexpr):
    e = tl.program_id(0).to(tl.int64)
    p = tl.program_id(1)
    j = e if Endpoint is None else tl.load(Endpoint + e).to(tl.int64)
    source = e if Source is None else tl.load(Source + e).to(tl.int64)
    valid = (j >= 0) & (j < n) & (source >= 0) & (source < nx)
    tl.device_assert(valid, "Product reduction endpoint outside output")
    entry = Paths + p * 8
    x0 = tl.load(entry)
    h0 = tl.load(entry + 1)
    o0 = tl.load(entry + 2)
    a = tl.load(entry + 3)
    c = LAST if LAST else tl.load(entry + 4)
    channels = tl.load(entry + 5)
    start = tl.load(entry + 6)
    stride = tl.load(entry + 7)
    u = tl.arange(0, C)
    # Keep channel operands rank-two in channels-last launches. A rank
    # change at every multiply can force shared-memory layout conversions.
    lane = u[:, None]
    if LAST:
        u = lane
    wi = start + u * stride
    k = tl.arange(0, K)
    w = tl.load(W + e * sw + wi, u < channels, other=0.)
    if LAST:
        offset = lane + k[None, :] * channels
        column = x0 + u
        step = channels
    else:
        offset = lane * c + k[None, :]
        column = x0 + u * a
        step = 1
    out = Out + j * so + o0 + offset
    mask = valid & (lane < channels) & (k[None, :] < c)
    if Endpoint is None:
        right = (e * U + lane) * sh + h0 + k[None, :]
        hmask = (lane < channels) & (k[None, :] < c)
    if DX is not None:
        g = tl.load(out, mask, other=0.)
        dw = tl.full((C, 1) if LAST else (C,), 0., X.dtype.element_ty)
        if DG is not None:
            r = tl.load(R + e * sdw + wi, u < channels, other=0.)
            dg = tl.full((C, K), 0., X.dtype.element_ty)
        for i in range(a):
            xi = column + i * step
            x = tl.load(X + source * sx + xi, valid & (u < channels), other=0.)
            if Endpoint is None:
                hi = right + i * c
                h = tl.load(H + hi, hmask, other=0.)
            else:
                hi = e * sh + h0 + i * c + k
                h = tl.load(H + hi, k < c, other=0.)[None, :]
            t = tl.sum(g * h, axis=1, keep_dims=LAST != 0)
            if DG is not None:
                # Linearize both x*w and the contraction <g,h> in
                # direction (P,Q,R). The derivative wrt g is the JVP.
                v = tl.load(P + source * sdx + xi, valid & (u < channels), other=0.)
                if Endpoint is None:
                    q = tl.load(Q + hi, hmask, other=0.)
                else:
                    q = tl.load(Q + hi, k < c, other=0.)[None, :]
                dt = tl.sum(g * q, axis=1, keep_dims=LAST != 0)
                dx = t * r + dt * w
                dw += v * t + x * dt
                alpha = v * w + x * r
                xw = x * w
                dg += (alpha if LAST else alpha[:, None]) * h + (xw if LAST else xw[:, None]) * q
            else:
                dx = t * w
                dw += x * t
                alpha = x * w
            tl.atomic_add(DX + source * sdx + xi, dx, valid & (u < channels), sem="relaxed")
            dh = (alpha if LAST else alpha[:, None]) * g
            if Endpoint is None:
                tl.store(DH + hi, dh, hmask)
            else:
                tl.store(DH + hi, tl.sum(dh, axis=0), k < c)
        tl.store(DW + e * sdw + wi, dw, u < channels)
        if DG is not None:
            tl.atomic_add(DG + j * so + o0 + offset, dg, mask, sem="relaxed")
    else:
        total = tl.full((C, K), 0., X.dtype.element_ty)
        for i in range(a):
            x = tl.load(X + source * sx + column + i * step, valid & (u < channels), other=0.)
            if Endpoint is None:
                h = tl.load(H + right + i * c, hmask, other=0.)
            else:
                h = tl.load(H + e * sh + h0 + i * c + k, k < c, other=0.)[None, :]
            total += (x if LAST else x[:, None]) * h
        tl.atomic_add(out, total * (w if LAST else w[:, None]), mask, sem="relaxed")


def _launch(x, h, w, i, source, layout, out, dx=None, dh=None, dw=None, *, probes=(None,) * 4):
    x, h, w = row_input(x), row_input(h), row_input(w)
    i, source = resolve_neg(i, source, contiguous=True)
    if dx is not None:
        out = out.contiguous().resolve_neg()  # upstream derivative
        if probes[0] is not None:
            probes = (*resolve_neg(*probes[:3], contiguous=True), probes[-1])
    with torch.cuda.device(x.device):
        # Reorder node rows once for all incident edges. Keep saved
        # tensors and the higher-derivative PyTorch fallback in native order.
        last = layout.x_order is not None
        if last:
            x = x.index_select(1, layout.x_order)
            if dx is not None:
                out = out.index_select(1, layout.z_order)
            if probes[0] is not None:
                probes = (probes[0].index_select(1, layout.x_order), *probes[1:])
        for start, end, channels, columns in layout.launches:
            c = triton.next_power_of_2(channels)
            k = triton.next_power_of_2(columns)
            # FP64 mixed derivatives retain both channel and output tiles.
            warps = 1
            if x.dtype == torch.float64 and (c > 128 or probes[-1] is not None):
                warps = max(1, c // 128, c * k // 512)
            if layout.segmented and dx is None:
                # The reverse pass reads the same cotangent per edge
                # regardless of how receiver contributions were grouped.
                rows = 4
                _segment_sum[(triton.cdiv(len(w), rows), end - start)](
                    x, h, w, i, source, layout.offsets[start:end], out, len(w), out.shape[0], x.shape[0],
                    x.stride(0), h.stride(0), w.stride(0), out.stride(0), c, k, columns, rows,
                    num_warps=max(warps, c * k // 2048),
                )
                continue
            _contract[(w.shape[0], end - start)](
                x, h, w, i, source, layout.offsets[start:end], out, dx, dh, dw, *probes, out.shape[0], x.shape[0],
                x.stride(0), h.stride(0), w.stride(0), out.stride(0), x.shape[1], w.shape[1],
                layout.channels, c, k, columns if last else 0,
                num_warps=warps if last else min(4, max(1, c * k // 128)),
            )
        if dx is None:
            return out.index_select(1, layout.z_inverse) if last else out
        dg = probes[-1]
        if last:
            dx = dx.index_select(1, layout.x_inverse)
            if dg is not None:
                dg = dg.index_select(1, layout.z_inverse)
        return dx, dg


def _project(y, bank, layout):
    if layout.order is not None:
        y = y.index_select(1, layout.order).reshape(-1, bank.shape[0])
    return y @ bank


def _pullback(x, h, w, index, source, layout, grad):
    """Differentiable VJP for higher derivatives or an unavailable backward compiler."""
    left_rows = x if source is None else x.index_select(0, source)
    dx = x.new_zeros(left_rows.shape)
    dh, dw = [], []
    channel = 0
    for x0, h0, o0, a, c, u, start, stride in layout.paths:
        left = left_rows[:, x0:x0 + u * a].unflatten(1, (u, a))
        right = h[:, h0:h0 + a * c].unflatten(1, (a, c))
        row = w[:, start:start + u * stride:stride, None]
        # A full-width slice can emit an unsupported alias in a batched VJP.
        g = grad.narrow(1, o0, u * c)
        if index is None:
            t = g.reshape(-1, 1, c).bmm(right.transpose(1, 2)).reshape_as(left)
            dh.append((left * row).reshape(-1, a, 1).bmm(g.reshape(-1, 1, c)).reshape(-1, a * c))
        else:
            g = g.index_select(0, index).reshape(-1, u, c)
            t = g.bmm(right.transpose(1, 2))
            dh.append((left * row).transpose(1, 2).bmm(g).reshape(-1, a * c))
        term = (t * row).reshape(-1, u * a)
        if is_batched(term):
            # A legacy batched VJP cannot write into an unbatched slice.
            dx = dx + torch.nn.functional.pad(term, (x0, x.shape[1] - x0 - u * a))
        else:
            dx[:, x0:x0 + u * a] += term
        dw.append((t * left).sum(2))
        if stride > 1 and channel + 1 == stride:
            dw[-stride:] = [torch.stack(dw[-stride:], dim=2).reshape(-1, u * stride)]
        channel = (channel + 1) % stride
    if source is not None:
        dx = x.new_zeros(x.shape).index_add(0, source, dx)
    return dx, torch.cat(dh, 1), torch.cat(dw, 1)


def _unproject(dh, y, bank, layout):
    dy = dh @ bank.T
    if layout.inverse is not None:
        dy = dy.view_as(y).index_select(1, layout.inverse)
    return dy


def _vjp(x, y, w, i, layout, bank, source, grad, trial):
    # Recompute the angular matrix instead of retaining one per layer.
    h = _project(y, bank, layout)
    dx, dh, dw = x.new_zeros(x.shape), torch.empty_like(h), w.new_empty(w.shape)
    try:
        dx, _ = _launch(x, h, w, i, source, layout, grad, dx, dh, dw)
    except LAUNCH_ERRORS as exc:
        if not toolchain_unavailable(exc):
            raise
        trial.decline()
        dx, dh, dw = _pullback(x, h, w, i, source, layout, grad)
    return dx, _unproject(dh, y, bank, layout), dw


class _VJP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, y, w, i, layout, bank, source, grad, trial):
        ctx.trial = trial
        ctx.save_for_backward(x, y, w, i, bank, source, grad)
        ctx.layout = layout
        ctx.set_materialize_grads(False)
        result = _vjp(x, y, w, i, layout, bank, source, grad, trial)
        # With one differentiable operand and a fixed cotangent its VJP is constant.
        if not grad.requires_grad and sum(ctx.needs_input_grad[:3]) == 1:
            ctx.mark_non_differentiable(result[ctx.needs_input_grad.index(True)])
        return result

    @staticmethod
    def backward(ctx, p, q, r):
        if p is q is r is None:
            return (None,) * 9
        x, y, w, i, bank, source, grad = ctx.saved_tensors
        layout = ctx.layout
        if (not torch.is_grad_enabled() and not requires_tensor_path(x, y, w, i, bank, source, grad, p, q, r)
                and not torch.are_deterministic_algorithms_enabled()):
            h = _project(y, bank, layout)
            dx, dh, dw = x.new_zeros(x.shape), torch.empty_like(h), w.new_empty(w.shape)
            dg = grad.new_zeros(grad.shape)
            probes = (x.new_zeros(x.shape) if p is None else p,
                      torch.zeros_like(h) if q is None else _project(q, bank, layout),
                      w.new_zeros(w.shape) if r is None else r, dg)
            try:
                dx, dg = _launch(x, h, w, i, source, layout, grad, dx, dh, dw, probes=probes)
                # The Hessian of a trilinear map has no diagonal blocks.
                # A materialized zero would still enable optimizer updates.
                dx = None if q is r is None else dx
                dy = None if p is r is None else _unproject(dh, y, bank, layout)
                dw = None if p is q is None else dw
                return dx, dy, dw, None, None, None, None, dg, None
            except LAUNCH_ERRORS as exc:
                if not toolchain_unavailable(exc):
                    raise

        if not torch.is_grad_enabled():
            ctx.trial.decline()

        def pullback(a, b, c, g):
            left, right, weights = _pullback(a, _project(b, bank, layout), c, i, source, layout, g)
            return left, _unproject(right, b, bank, layout), weights

        dx, dy, dw, dg = recompute_vjp(pullback, (x, y, w, grad), (p, q, r))
        return dx, dy, dw, None, None, None, None, dg, None


class _ProductSum(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, y, w, i, n, layout, bank, source):
        ctx.trial = BackendTrial("recipe_contractions", counts=product_trial())
        ctx.save_for_backward(x, y, w, i, bank, source)
        ctx.layout = layout
        out = x.new_zeros((n, layout.output))
        result = _launch(x, _project(y, bank, layout), w, i, source, layout, out)
        # A non-reentrant checkpoint can stop after the launch, while
        # autograd packs saved tensors and before apply() returns.
        _product_event(len(layout.launches), reordered=layout.x_order is not None, segmented=layout.segmented)
        return result

    @staticmethod
    def backward(ctx, grad):
        x, y, w, i, bank, source = ctx.saved_tensors
        if torch.are_deterministic_algorithms_enabled() or requires_tensor_path(x, y, w, i, bank, source, grad):
            ctx.trial.decline()
            dx, dh, dw = _pullback(x, _project(y, bank, ctx.layout), w, i, source, ctx.layout, grad)
            return dx, _unproject(dh, y, bank, ctx.layout), dw, None, None, None, None, None
        vjp = _VJP.apply if torch.is_grad_enabled() else _vjp
        return (*vjp(x, y, w, i, ctx.layout, bank, source, grad, ctx.trial), None, None, None, None, None)


def fused(x, y, w, i, n, layout, bank, source):
    if requires_tensor_path(x, y, w, i, bank, source):
        return None
    try:
        return _ProductSum.apply(x, y, w, i, n, layout, bank, source)
    except LAUNCH_ERRORS as exc:
        if not toolchain_unavailable(exc):
            raise
