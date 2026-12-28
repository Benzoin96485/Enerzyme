"""CUDA evaluation of the inner product of two vector rejections on each edge."""
import torch

from ..nn.guards import recompute_vjp
from ..nn.md_kernels import channel_kernel_enabled
from .triton_support import LAUNCH_ERRORS, requires_tensor_path, resolve_neg, toolchain_unavailable
from .rejection import vector_rejection

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None

_unavailable = set()


if triton is not None:
    @triton.jit
    def _rejection_kernel(left, right, direction, result, upstream, dleft, dright, ddirection,
                          L_STRIDE: tl.constexpr, R_STRIDE: tl.constexpr, D_STRIDE: tl.constexpr,
                          ANG: tl.constexpr, WIDTH: tl.constexpr, A: tl.constexpr, C: tl.constexpr,
                          BACKWARD: tl.constexpr):
        edge = tl.program_id(0).to(tl.int64)
        angle = tl.arange(0, A)
        channel = tl.arange(0, C)
        lane = angle[:, None] * WIDTH + channel[None, :]
        valid = (angle[:, None] < ANG) & (channel[None, :] < WIDTH)
        u = tl.load(direction + edge * D_STRIDE + angle, angle < ANG, 0.)[:, None]
        x = tl.load(left + edge * L_STRIDE + lane, valid, 0.)
        y = tl.load(right + edge * R_STRIDE + lane, valid, 0.)
        xu = tl.sum(x * u, 0)[None, :]
        yu = tl.sum(y * u, 0)[None, :]
        # Explicit projections also work for zero and non-unit angular directions.
        px = x - xu * u
        py = y - yu * u
        if BACKWARD:
            g = tl.load(upstream + edge * WIDTH + channel, channel < WIDTH, 0.)[None, :]
            # Differentiate the output dot before the two rejections. Applying
            # a small g after projecting a second time can overflow.
            gx = py * g
            gy = px * g
            gux = tl.sum(gx * u, 0)[None, :]
            guy = tl.sum(gy * u, 0)[None, :]
            output_lane = edge * (ANG * WIDTH) + lane
            if dleft is not None:
                tl.store(dleft + output_lane, gx - u * gux, valid)
            if dright is not None:
                tl.store(dright + output_lane, gy - u * guy, valid)
            if ddirection is not None:
                dx = tl.sum(xu * gx, 1) + tl.sum(gux * x, 1)
                dy = tl.sum(yu * gy, 1) + tl.sum(guy * y, 1)
                tl.store(ddirection + edge * ANG + angle, -(dx + dy), angle < ANG)
        else:
            tl.store(result + edge * WIDTH + channel, tl.sum(px * py, 0), channel < WIDTH)

    @triton.jit
    def _side(x, y, u, xu, yu, px, py, g, p, r):
        # Contribution from varying P(u)x. P(u) = I - u u^T need not
        # be idempotent. Differentiate both occurrences of the direction.
        if p is None:
            da = tl.sum(x * r, 0)[None, :]
            delta = -xu * r
        else:
            da = tl.sum(p * u, 0)[None, :]
            delta = p
            if r is not None:
                da += tl.sum(x * r, 0)[None, :]
                delta -= xu * r
        delta -= da * u
        w = delta * g
        h = tl.sum(w * u, 0)[None, :]
        dy = w
        if r is not None:
            h += tl.sum((px * g) * r, 0)[None, :]
            dy -= tl.sum((px * g) * u, 0)[None, :] * r
        dy -= h * u
        du = tl.sum(da * (py * g), 1)
        if p is not None:
            du += tl.sum(tl.sum((py * g) * u, 0)[None, :] * p, 1)
        du += tl.sum(yu * w, 1) + tl.sum(y * h, 1)
        # The caller sums both positive direction terms, then negates.
        return dy, du, delta * py

    @triton.jit
    def _mixed_kernel(X, Y, U, G, P, Q, R, DX, DY, DU, DG, xs, ys, us, ps, qs, rs,
                      ANG: tl.constexpr, WIDTH: tl.constexpr, A: tl.constexpr, C: tl.constexpr):
        e = tl.program_id(0).to(tl.int64)
        i, j = tl.arange(0, A), tl.arange(0, C)
        lane = i[:, None] * WIDTH + j[None, :]
        mask = (i[:, None] < ANG) & (j[None, :] < WIDTH)
        u = tl.load(U + e * us + i, i < ANG, 0.)[:, None]
        g = tl.load(G + e * WIDTH + j, j < WIDTH, 0.)[None, :]
        x = tl.load(X + e * xs + lane, mask, 0.)
        y = tl.load(Y + e * ys + lane, mask, 0.)
        xu = tl.sum(x * u, 0)[None, :]
        yu = tl.sum(y * u, 0)[None, :]
        px, py = x - xu * u, y - yu * u
        p, q, r = None, None, None
        if P is not None:
            p = tl.load(P + e * ps + lane, mask, 0.)
        if Q is not None:
            q = tl.load(Q + e * qs + lane, mask, 0.)
        if R is not None:
            r = tl.load(R + e * rs + i, i < ANG, 0.)[:, None]
        du = tl.full((A,), 0, X.dtype.element_ty)
        dg = tl.full((A, C), 0, X.dtype.element_ty)
        if P is not None or R is not None:
            dy, du, dg = _side(x, y, u, xu, yu, px, py, g, p, r)
            if DY is not None:
                tl.store(DY + e * (ANG * WIDTH) + lane, dy, mask)
        if Q is not None or R is not None:
            dx, other_u, other_g = _side(y, x, u, yu, xu, py, px, g, q, r)
            if DX is not None:
                tl.store(DX + e * (ANG * WIDTH) + lane, dx, mask)
            du += other_u
            dg += other_g
        if DU is not None:
            tl.store(DU + e * ANG + i, -du, i < ANG)
        if DG is not None:
            # Undo the upstream broadcast after adding both sides. Reducing
            # them separately can overflow even when their sum is zero.
            tl.store(DG + e * WIDTH + j, tl.sum(dg, 0), j < WIDTH)


def _packed(left, right, direction):
    return (left.ndim == 3 and right.shape == left.shape and direction.shape == left.shape[:2]
            and left.device == right.device == direction.device
            and left.dtype == right.dtype == direction.dtype
            and left.stride()[1:] == (left.size(2), 1) and right.stride()[1:] == left.stride()[1:]
            and direction.stride(1) == 1)


def _launch(left, right, direction, result, upstream, dleft, dright, ddirection, backward):
    left, right, direction = resolve_neg(left, right, direction)
    edges, angular, width = left.shape
    with torch.cuda.device(left.device):
        _rejection_kernel[(edges,)](
            left, right, direction, result, upstream, dleft, dright, ddirection,
            left.stride(0), right.stride(0), direction.stride(0), angular, width,
            triton.next_power_of_2(angular), triton.next_power_of_2(width), backward,
            enable_fp_fusion=False,
        )


def _fits(inputs, budget, *, trial=None):
    from ..fusion_cost import BackendTrial

    left = inputs[0]
    size = sum(t.numel() for t in inputs if t is not None and t.is_neg())
    if trial is not None or torch.is_grad_enabled() and any(t.requires_grad for t in inputs):
        size += left.size(0) * left.size(2)  # potentially strided upstream
    size *= left.element_size()
    required = (trial or BackendTrial("recipe_contractions")).workspace(size)
    return required <= budget


def _can_launch(inputs, grad, control, probes=()):
    if requires_tensor_path(*inputs, grad, *probes) or not _packed(*inputs):
        return False
    if control is None:  # Ordinary MD keeps its native higher derivatives.
        return not torch.is_grad_enabled()
    trial, budget, deterministic = control
    x = inputs[0]
    # Per-edge reductions have no atomics. Either policy can be calibrated.
    return (deterministic == torch.are_deterministic_algorithms_enabled()
            and channel_kernel_enabled(x, False, planned=True)
            and grad.device == x.device and grad.dtype == x.dtype
            and grad.shape == (x.size(0), x.size(2))
            and _fits((*inputs, *probes), budget, trial=trial))


def _native_vjp(left, right, direction, upstream):
    def inner(x, y, u):
        return ((vector_rejection(x, u) * vector_rejection(y, -u)).sum(1),)

    return recompute_vjp(inner, (left, right, direction), (upstream,))


def _first(inputs, upstream, needs):
    out = tuple(t.new_empty(t.shape) if need else None for t, need in zip(inputs, needs))
    _launch(*inputs, None, upstream.contiguous().resolve_neg(), *out, True)
    return out


def _mixed(inputs, grad, probes, needs):
    if (triton is None or any(
            p is not None and (p.dtype != x.dtype or p.shape != x.shape or p.device != x.device)
            for p, x in zip(probes, inputs))
            or not _packed(*(p if p is not None else x for p, x in zip(probes, inputs)))):
        return
    p, q, r = probes
    live = (q is not None or r is not None, p is not None or r is not None, True, True)
    edges, angular, width = inputs[0].shape
    a, c = triton.next_power_of_2(angular), triton.next_power_of_2(width)
    # One program must reduce the whole channel plane. Bound per-thread
    # live data rather than selecting a tile for any particular device.
    tile_bytes = a * c * inputs[0].element_size()
    if tile_bytes > 16384:
        return
    out = tuple(t.new_empty(t.shape) if needed and active else None
                for t, needed, active in zip((*inputs, grad), needs, live))
    x, y, u, p, q, r = resolve_neg(*inputs, *probes)
    strides = tuple(0 if t is None else t.stride(0) for t in (x, y, u, p, q, r))
    with torch.cuda.device(x.device):
        _mixed_kernel[(edges,)](
            x, y, u, grad.contiguous().resolve_neg(), p, q, r, *out, *strides, angular, width,
            a, c, num_warps=8 if tile_bytes > 4096 else 4, enable_fp_fusion=False,
        )
    return out


class _RejectionVJP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, left, right, direction, upstream, control):
        ctx.control = control
        ctx.save_for_backward(left, right, direction, upstream)
        ctx.set_materialize_grads(False)
        result = _first((left, right, direction), upstream, ctx.needs_input_grad)
        # The two feature derivatives depend only on the other feature,
        # the direction and the incoming gradient.
        x, y, u, g = ctx.needs_input_grad[:4]
        if not u and not g and x != y:
            ctx.mark_non_differentiable(result[0 if x else 1])
        return result

    @staticmethod
    def backward(ctx, *probes):
        if all(p is None for p in probes):
            return (None,) * 5
        *inputs, grad = ctx.saved_tensors
        if not torch.is_grad_enabled() and _can_launch(inputs, grad, ctx.control, probes):
            try:
                result = _mixed(inputs, grad, probes, ctx.needs_input_grad)
                if result is not None:
                    return (*result, None)
            except LAUNCH_ERRORS as error:
                if not toolchain_unavailable(error):
                    raise
        ctx.control[0].decline()
        return (*recompute_vjp(_native_vjp, (*inputs, grad), probes), None)


class _RejectionInner(torch.autograd.Function):
    @staticmethod
    def forward(ctx, left, right, direction, budget=None):
        ctx.control = None
        if budget is not None:
            from ..fusion_cost import BackendTrial

            ctx.control = BackendTrial("recipe_contractions"), budget, torch.are_deterministic_algorithms_enabled()
        ctx.save_for_backward(left, right, direction)
        result = left.new_empty((left.size(0), left.size(2)))
        _launch(left, right, direction, result, None, None, None, None, False)
        return result

    @staticmethod
    def backward(ctx, upstream):
        inputs = ctx.saved_tensors
        if _can_launch(inputs, upstream, ctx.control):
            try:
                if torch.is_grad_enabled():
                    return (*_RejectionVJP.apply(*inputs, upstream, ctx.control), None)
                return (*_first(inputs, upstream, ctx.needs_input_grad), None)
            except LAUNCH_ERRORS as error:
                if not toolchain_unavailable(error):
                    raise
                left = inputs[0]
                _unavailable.add((left.device, left.dtype, left.shape[1:]))

        if ctx.control is not None:
            ctx.control[0].decline()
        return (*_native_vjp(*inputs, upstream), None)


def supports_rejection(components, width):
    """Channel layout accepted by the CUDA projection."""
    return components in (3, 5, 7, 8) and 0 < width <= 512


def try_rejection_inner(left, right, direction, *, budget):
    """Opt-in projection with a terminal mixed VJP for force losses."""
    if (torch.compiler.is_compiling() or torch.jit.is_tracing()
            or budget is None or not channel_kernel_enabled(left, False, planned=True)):
        return None
    inputs = (left, right, direction)
    if any(type(t) not in (torch.Tensor, torch.nn.Parameter) or t.is_nested or t.layout != torch.strided
           or t.is_inference() or any(getattr(t, "names", ())) for t in inputs):
        return None
    return try_md_rejection_inner(*inputs, budget=budget)


def try_md_rejection_inner(left, right, direction, *, budget=None):
    """Return None for unsupported layouts or unavailable CUDA toolchains."""
    if (triton is None or not left.is_cuda or left.dtype not in (torch.float32, torch.float64)
            or requires_tensor_path(left, right, direction) or not _packed(left, right, direction)
            or not 0 < left.size(0) < 2**31 or not supports_rejection(*left.shape[1:])):
        return None
    key = (left.device, left.dtype, left.shape[1:])
    if key not in _unavailable:
        if budget is not None and not _fits((left, right, direction), budget):
            return None
        try:
            return _RejectionInner.apply(left, right, direction, budget)
        except LAUNCH_ERRORS as error:
            if not toolchain_unavailable(error):
                raise
            _unavailable.add(key)
    return None
