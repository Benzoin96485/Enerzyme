"""CUDA evaluation of the inner product of two vector rejections on each edge."""
import torch

from ..nn.guards import recompute_vjp
from ..nn.md_kernels import channel_kernel_enabled
from .triton_support import LAUNCH_ERRORS, is_batched, resolve_neg, toolchain_unavailable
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


def _packed(left, right, direction):
    return (left.stride()[1:] == (left.size(2), 1) and right.stride()[1:] == left.stride()[1:]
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
    size = sum(t.numel() for t in inputs if t.is_neg())
    if trial is not None or torch.is_grad_enabled() and any(t.requires_grad for t in inputs):
        size += left.size(0) * left.size(2)  # potentially strided upstream
    if trial is not None and torch.is_grad_enabled():
        # The force-loss path rebuilds the projections in native tensors.
        size += 8 * left.numel()
    size *= left.element_size()
    (trial or BackendTrial("recipe_contractions")).workspace(size)
    return size <= budget


class _RejectionInner(torch.autograd.Function):
    @staticmethod
    def forward(ctx, left, right, direction, budget=None):
        ctx.budget = budget
        if budget is not None:
            from ..fusion_cost import BackendTrial

            ctx.trial = BackendTrial("recipe_contractions")
        ctx.save_for_backward(left, right, direction)
        result = left.new_empty((left.size(0), left.size(2)))
        _launch(left, right, direction, result, None, None, None, None, False)
        return result

    @staticmethod
    def backward(ctx, upstream):
        inputs = ctx.saved_tensors
        left, right, direction = inputs
        higher = torch.is_grad_enabled()
        batched = is_batched(upstream, left, right, direction)
        allowed = ctx.budget is None or _fits(inputs, ctx.budget, trial=ctx.trial)
        if allowed and not higher and not batched and _packed(*inputs):
            dx, dy, du = (t.new_empty(t.shape) if need else None for t, need in zip(inputs, ctx.needs_input_grad))
            try:
                _launch(left, right, direction, None, upstream.contiguous().resolve_neg(), dx, dy, du, True)
                return dx, dy, du, None
            except LAUNCH_ERRORS as error:
                if not toolchain_unavailable(error):
                    raise
                _unavailable.add((left.device, left.dtype, left.shape[1:]))

        if ctx.budget is not None and (not allowed or not higher or batched):
            ctx.trial.decline()

        def inner(x, y, u):
            return ((vector_rejection(x, u) * vector_rejection(y, -u)).sum(1),)

        return (*recompute_vjp(inner, (left, right, direction), (upstream,)), None)


def supports_rejection(components, width):
    """Channel layout accepted by the CUDA projection."""
    return components in (3, 5, 7, 8) and 0 < width <= 512


def try_rejection_inner(left, right, direction, *, budget):
    """Opt-in projection. Keep the native differentiable VJP for force losses."""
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
            or left.ndim != 3 or right.shape != left.shape
            or direction.shape != left.shape[:2] or not 0 < left.size(0) < 2**31
            or not supports_rejection(*left.shape[1:])
            or not left.device == right.device == direction.device
            or not left.dtype == right.dtype == direction.dtype
            or is_batched(left, right, direction) or not _packed(left, right, direction)):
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
