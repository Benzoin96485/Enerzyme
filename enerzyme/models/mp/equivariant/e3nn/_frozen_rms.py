"""Experimental flat RMS normalization on a private, frozen CUDA graph."""

import torch
import triton
import triton.language as tl

from ...nn.guards import can_inline, recompute_grad
from ...nn.md_kernels import channel_kernel_enabled, md_cuda_enabled, staged_tables
from ...nn.norm import flat_rms_scale
from ...ops.triton_support import LAUNCH_ERRORS, requires_tensor_path, toolchain_unavailable


@triton.jit
def _row(
    X,
    B,
    A,
    Bias,
    G,
    Stats,
    Out,
    sx,
    eps,
    D: tl.constexpr,
    K: tl.constexpr,
    DIV: tl.constexpr,
    ORDER: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0).to(tl.int64)
    j = tl.arange(0, BLOCK)
    keep = j < D
    x = tl.load(X + i * sx + j, keep, 0.0)
    b = tl.load(B + j, keep, 0.0)
    a = tl.load(A + j, keep, 0.0)
    # Subtracting the residual mean applies the same projector twice
    # (P² = P) and protects nearly constant scalar channels in FP32.
    if K > 0:
        if G is None:
            mean = tl.sum(tl.where(j < K, x, 0.0), 0) / K
            correction = tl.sum(tl.where(j < K, x - mean, 0.0), 0) / K
            tl.store(Stats + i * 3, mean)
            tl.store(Stats + i * 3 + 2, correction)
        else:
            mean = tl.load(Stats + i * 3)
            correction = tl.load(Stats + i * 3 + 2)
        x = tl.where(j < K, (x - mean) - correction, x)
    # For z = P x and s = (eps + sum(b * z²) / DIV)^(-1/2), the
    # three source modules differ in the multiplication order of z, s, a.
    if G is None:
        s = tl.rsqrt(tl.sum(x * x * b.to(tl.float32), 0) / DIV + eps)
        tl.store(Stats + i * 3 + 1, s)
        if ORDER == 0:
            y = x * (s * a)
        elif ORDER == 1:
            y = (x * a) * s
        else:
            y = (x * s) * a
        if K > 0:
            y = tl.where(j < K, y + tl.load(Bias + j, j < K, 0.0), y)
    else:
        s = tl.load(Stats + i * 3 + 1)
        g = tl.load(G + i * D + j, keep, 0.0)
        if K == 0:
            # A nearly radial upstream derivative subtracts two terms of
            # size 1/sqrt(eps). Project before scaling and compute just
            # that subtraction and its two reductions at higher precision.
            v = x.to(tl.float64)
            h = g.to(tl.float64) * a
            bv = b * v
            dot = tl.sum(h * v, 0)
            norm2 = tl.sum(bv * v, 0) + DIV * eps
            y = ((h - bv * (dot / norm2)) * s).to(tl.float32)
        else:
            if ORDER == 0:
                y = g * (s * a)
                ds = (g * x) * a
            elif ORDER == 1:
                y = (g * s) * a
                ds = g * (x * a)
            else:
                y = (g * a) * s
                ds = (g * a) * x
            # Pull the scale derivative back through the weighted second moment.
            dm = (-0.5 * tl.sum(ds, 0)) * (s * s * s) / DIV
            y = y + (dm * b) * (2.0 * x)
            y = tl.where(j < K, y - tl.sum(tl.where(j < K, y, 0.0), 0) / K, y)
            y = tl.where(j < K, y - tl.sum(tl.where(j < K, y, 0.0), 0) / K, y)
    tl.store(Out + i * D + j, y, keep)


def _run(x, b, a, bias, grad, stats, args):
    out = x.new_empty(x.shape)
    _row[(len(x),)](x, b, a, bias, grad, stats, out, x.stride(0), *args)
    return out


class _FrozenRMS(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, b, a, bias, eps, order, divisor, counts):
        stats = x.new_empty((len(x), 3))
        ctx.args = (eps, x.shape[1], bias.numel(), divisor, order, triton.next_power_of_2(x.shape[1]))
        out = _run(x, b, a, bias, None, stats, ctx.args)
        ctx.save_for_backward(x, b, a, bias, stats)
        ctx.counts = counts
        counts["forward"] += 1
        if _scope(x)[1]:
            counts["captured"] = counts.get("captured", 0) + 1
        return out

    @staticmethod
    def backward(ctx, grad):
        x, b, a, bias, stats = ctx.saved_tensors
        higher = torch.is_grad_enabled()
        if (not higher and channel_kernel_enabled(grad, False, planned=True)
                and not requires_tensor_path(x, b, a, bias, stats, grad)):
            try:
                dx = _run(x, b, a, bias, grad.resolve_neg().contiguous(), stats, ctx.args)
            except LAUNCH_ERRORS as ex:
                if _scope(x)[1] or not toolchain_unavailable(ex):
                    raise
                ctx.counts["unavailable"] = True
            else:
                ctx.counts["vjp"] += 1
                if _scope(x)[1]:
                    ctx.counts["captured_vjp"] = ctx.counts.get("captured_vjp", 0) + 1
                return dx, None, None, None, None, None, None, None
        with recompute_grad():
            # Saved statistics are detached. Rebuild their derivatives for a Hessian.
            eps, d, k, divisor, order, _ = ctx.args
            # Widen only the differentiable reconstruction, including the scalar shift.
            z = x.double() if higher else x.detach().requires_grad_()
            if k:
                v, t = z.split((k, d - k), -1)
                if not higher:
                    v = v - v.mean(-1, keepdim=True)
                v = torch.cat((v - v.mean(-1, keepdim=True), t), -1)
            else:
                v = z
            s = flat_rms_scale(v, b, eps, divisor)
            y = v * (s * a) if order == 0 else (v * a) * s if order == 1 else (v * s) * a
        (dx,) = torch.autograd.grad(y, z, grad.to(z.dtype), create_graph=higher)
        dx = dx.to(x.dtype)
        ctx.counts["higher"] += int(higher)
        return dx, None, None, None, None, None, None, None


def _prepare(m, x, kind):
    # Read actual buffers. Scalar prefix verification runs once, before capture.
    a = m.affine_weight
    bias = m.affine_bias
    divisor = 1
    if kind == 0:
        k = m.scalar_index.numel() if m.centering else 0
        if k and (m.scalar_index.dtype != torch.long or k > m.feature_width
                  or not torch.equal(m.scalar_index, torch.arange(k, device=x.device))):
            return
        b = m.balance_weight
        a = a[m.affine_index]
    else:
        a = torch.cat(list(a)).index_select(0, m.affine_index)
        if kind == 1:
            if m.centering and m.scalar_slices:
                if (len(m.scalar_slices) != 1 or m.scalar_slices[0].start != 0
                        or m.scalar_slices[0].step not in (None, 1) or bias is None):
                    return
                k, bias = m.scalar_slices[0].stop, next((v for v in bias if v is not None), None)
            elif bias is None:
                k = 0
            else:
                return
            b = m.component_divisors.reciprocal()
        else:
            k = m.slices[1] if m.centering else 0
            b = m.balance_weight.flatten().index_select(0, m.balance_index)
            divisor = m.max_dim
    if bias is None:
        bias = a[:0]
    if (
        # Smaller centered epsilons amplify roundoff on near-constant rows.
        # Outside these tested regimes keep the source implementation.
        m.eps < (1e-5 if k else 1e-12)
        or requires_tensor_path(a, b, bias)
        or any(t.dtype != torch.float32 for t in (a, b, bias))
        or not 0 <= k <= m.feature_width
        or bias.shape != (k,)
        or b.shape != a.shape
        or b.shape != (m.feature_width,)
        or not 1 <= divisor <= m.feature_width
    ):
        return
    if not k and kind == 1:
        b = m.component_divisors.double().reciprocal()
    return b.contiguous(), a.contiguous(), bias.contiguous(), m.eps, kind, divisor


def _scope(x):
    return torch.cuda.current_stream(x.device).cuda_stream, torch.cuda.is_current_stream_capturing()


def attempt(m, x, owner, kind, counts):
    tables = staged_tables()
    counts["attempts"] += 1
    if (
        tables is None
        or type(m) is not owner
        or m.training
        or not can_inline(m)
        or not m.affine
        or m.affine_weight is None
        or counts.get("unavailable")
        or torch.is_inference_mode_enabled()
        or type(m.eps) is not float or not 0 < m.eps <= torch.finfo(torch.float32).max
        or type(x) is not torch.Tensor
        or requires_tensor_path(x)
        or x.ndim != 2
        or not x.numel()
        or x.shape[1] != m.feature_width
        or m.feature_width > 16384
        or x.dtype != torch.float32
        or x.stride(1) != 1
        or x.is_neg()
        or x.is_inference()
        or not md_cuda_enabled(x)
        or (x.is_cuda and x.device.index != torch.cuda.current_device())
        or torch.are_deterministic_algorithms_enabled()
    ):
        return
    # The centered EQNorm branch discards the tail when lmax is zero.
    # Check the live metadata before reusing any packed scalar prefix.
    if kind == 2 and m.centering and (
        type(m.slices) is not tuple or len(m.slices) < 2 or m.slices[0] != 0
        or (m.lmax == 0) != (m.slices[1] == m.feature_width)
    ):
        return
    if kind == 1 and type(m.scalar_slices) is not tuple:
        return
    # Keep every position of tied weights, even when the set of live tensors is unchanged.
    bound = (*m.named_parameters(remove_duplicate=False), *m.named_buffers(remove_duplicate=False))
    tensors = tuple(t for _, t in bound)
    if any(
        type(t) not in (torch.Tensor, torch.nn.Parameter)
        or t.requires_grad
        or t.is_inference()
        or t.device != x.device
        or t.layout != torch.strided
        or t.is_neg()
        or t.dtype not in (torch.float32, torch.int64)
        for t in tensors
    ):
        return
    stream, capturing = _scope(x)
    key = ("frozen_rms", m, stream)
    stamp = (
        m.feature_width,
        m.eps,
        m.centering,
        getattr(m, "max_dim", None),
        getattr(m, "slices", None),
        getattr(m, "scalar_slices", None),
        tuple((n, id(t), t._version, t.data_ptr(), t.shape, t.stride()) for n, t in bound),
    )
    entry = tables.get(key)
    if entry is None or entry[0] != stamp:
        if capturing:
            return
        packed = _prepare(m, x, kind)
        if packed is None:
            return
        tables[key] = (stamp, packed, tensors)
    else:
        packed = entry[1]
    try:
        return _FrozenRMS.apply(x, *packed, counts)
    except LAUNCH_ERRORS as ex:
        if capturing or not toolchain_unavailable(ex):
            raise
        counts["unavailable"] = True
