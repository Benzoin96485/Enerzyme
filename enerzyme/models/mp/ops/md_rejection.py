"""CUDA evaluation of the inner product of two vector rejections on each edge."""
import torch

from .triton_support import LAUNCH_ERRORS, resolve_neg, toolchain_unavailable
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
            pxu = tl.sum(px * u, 0)[None, :]
            pyu = tl.sum(py * u, 0)[None, :]
            output_lane = edge * (ANG * WIDTH) + lane
            tl.store(dleft + output_lane, (py - u * pyu) * g, valid)
            tl.store(dright + output_lane, (px - u * pxu) * g, valid)
            du = -(xu * py + pyu * x + yu * px + pxu * y) * g
            tl.store(ddirection + edge * ANG + angle, tl.sum(du, 1), angle < ANG)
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


class _RejectionInner(torch.autograd.Function):
    @staticmethod
    def forward(ctx, left, right, direction):
        ctx.save_for_backward(left, right, direction)
        result = left.new_empty((left.size(0), left.size(2)))
        _launch(left, right, direction, result, None, None, None, None, False)
        return result

    @staticmethod
    def backward(ctx, upstream):
        left, right, direction = ctx.saved_tensors
        higher = torch.is_grad_enabled()
        if not higher and _packed(left, right, direction):
            dx, dy, du = (t.new_empty(t.shape) for t in (left, right, direction))
            try:
                _launch(left, right, direction, None, upstream.contiguous().resolve_neg(), dx, dy, du, True)
                return dx, dy, du
            except LAUNCH_ERRORS as error:
                if not toolchain_unavailable(error):
                    raise
                _unavailable.add((left.device, left.dtype, left.shape[1:]))
        with torch.enable_grad():
            # Separate views give the partial derivatives when inputs have a common ancestor.
            x, y, u = (t.view_as(t).requires_grad_(True) for t in (left, right, direction))
            value = (vector_rejection(x, u) * vector_rejection(y, -u)).sum(1)
            return torch.autograd.grad(value, (x, y, u), upstream, create_graph=higher)


def try_md_rejection_inner(left, right, direction):
    """Return None for unsupported layouts or unavailable CUDA toolchains."""
    if (triton is None or not left.is_cuda or left.dtype not in (torch.float32, torch.float64)
            or left.ndim != 3 or right.shape != left.shape
            or direction.shape != left.shape[:2] or left.size(0) == 0
            or left.size(1) not in (3, 5, 7, 8) or not 0 < left.size(2) <= 512
            or not left.device == right.device == direction.device
            or not left.dtype == right.dtype == direction.dtype
            or not _packed(left, right, direction)):
        return None
    key = (left.device, left.dtype, left.shape[1:])
    if key not in _unavailable:
        try:
            return _RejectionInner.apply(left, right, direction)
        except LAUNCH_ERRORS as error:
            if not toolchain_unavailable(error):
                raise
            _unavailable.add(key)
    return None
