"""Degree-0/1/2 bilinear Q/K invariants and their coordinate-force derivatives.

For each degree we sum (L + bias [degree = 0]) * R over m. Its adjoint
swaps the projected halves and scales by the upstream gradient. Applying
the swap again without the bias gives the second adjoint for L and R.
The derivative with respect to the upstream gradient is a dual inner
product, evaluated by the same degree reduction as the forward pass.
"""

import torch
import triton
import triton.language as tl

from .triton_support import LAUNCH_ERRORS, requires_tensor_path, resolve_neg, toolchain_unavailable


@triton.jit
def _dot(Z, B, D, OUT, N, H: tl.constexpr, WIDTH: tl.constexpr, DUAL: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * WIDTH + tl.arange(0, WIDTH)
    for degree in tl.static_range(3):
        total = 0.0
        for m in tl.static_range(degree * degree, (degree + 1) * (degree + 1)):
            idx = (m * N + row) * 2 * H + col
            left = tl.load(Z + idx)
            r = tl.load(Z + idx + H)
            if m == 0:
                left = left + tl.load(B + col)
            if DUAL:
                total = total + (left * tl.load(D + idx + H) + r * tl.load(D + idx))
            else:
                total = total + left * r
        tl.store(OUT + row * 3 * H + degree * H + col, total)


@triton.jit
def _vjp(Z, B, G, OUT, N, H: tl.constexpr, WIDTH: tl.constexpr, BIAS: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * WIDTH + tl.arange(0, WIDTH)
    for degree in tl.static_range(3):
        g = tl.load(G + row * 3 * H + degree * H + col)
        for m in tl.static_range(degree * degree, (degree + 1) * (degree + 1)):
            idx = (m * N + row) * 2 * H + col
            left = tl.load(Z + idx)
            if m == 0 and BIAS:
                left = left + tl.load(B + col)
            tl.store(OUT + idx, g * tl.load(Z + idx + H))
            tl.store(OUT + idx + H, g * left)


def _contract(z, b, d=None):
    z, b, d = resolve_neg(z, b, d, contiguous=True)
    n, h = z.shape[1], b.numel()
    out = z.new_empty((n, 3 * h))
    _dot[(n, h // 64)](
        z, b, z if d is None else d, out, n, h, 64, d is not None, num_warps=2, enable_fp_fusion=False
    )
    return out


def _grad(z, b, g, bias):
    z, b, g = resolve_neg(z, b, g, contiguous=True)
    n, h = z.shape[1], b.numel()
    dz = torch.empty_like(z)
    _vjp[(n, h // 64)](z, b, g, dz, n, h, 64, bias, num_warps=2, enable_fp_fusion=False)
    return dz


def _halves(z, b):
    a, r = z.chunk(2, dim=-1)
    return torch.cat((a[:1] + b, a[1:])), r


def _native_vjp(z, b, g):
    a, r = _halves(z, b)
    scales = torch.cat([v.expand(2 * ell + 1, -1, -1) for ell, v in enumerate(g.chunk(3, -1))])
    return torch.cat((r * scales, a * scales), -1)


def _native_db(z, g):
    h = z.shape[-1] // 2
    return (z[:1, :, h:] * g[:, :h]).sum(1, keepdim=True)


def _db(dz):
    return dz[0, :, : dz.shape[-1] // 2].sum(0).view(1, 1, -1)


class _DegreeVJP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z, b, g):
        ctx.save_for_backward(z, b, g)
        ctx.set_materialize_grads(False)
        try:
            dz = _grad(z, b, g, True)
        except LAUNCH_ERRORS as error:
            if not toolchain_unavailable(error):
                raise
            dz = _native_vjp(z, b, g)
        db = _db(dz)
        if not z.requires_grad and not g.requires_grad:
            ctx.mark_non_differentiable(db)
        return dz, db

    @staticmethod
    def backward(ctx, u, v):
        z, b, g = ctx.saved_tensors
        h = b.numel()
        # db = sum_n g_0 * R_0 has no path back to b.
        if u is None:
            pad = torch.nn.functional.pad
            return pad(v * g[:, :h], (h, 0, 0, 0, 0, 8)), None, pad(v[0] * z[0, :, h:], (0, 2 * h))
        if not torch.is_grad_enabled() and not requires_tensor_path(z, b, g, u, v):
            # Add the bias probe to degree zero only. Force loss uses u alone.
            probe = u if v is None else torch.cat((u[:1] + torch.nn.functional.pad(v, (0, h)), u[1:]))
            try:
                dz = _grad(probe, b, g, False)
                return dz, _db(dz), _contract(z, b, probe)
            except LAUNCH_ERRORS as error:
                if not toolchain_unavailable(error):
                    raise
        # Native transpose and JVP share the same bilinear formulas.
        v = 0.0 if v is None else v
        a, r = _halves(z, b)
        da, dr = _halves(u, v)
        blocks = (a * dr + r * da).split((1, 3, 5))
        return _native_vjp(u, v, g), _native_db(u, g), torch.cat([part.sum(0) for part in blocks], -1)


class _DegreeDot(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z, b):
        ctx.save_for_backward(z, b)
        return _contract(z, b)

    @staticmethod
    def backward(ctx, g):
        z, b = ctx.saved_tensors
        if requires_tensor_path(z, b, g):
            return _native_vjp(z, b, g), _native_db(z, g)
        return _DegreeVJP.apply(z, b, g)


_unavailable = set()


def fused_degree_dot(z, b):
    if (
        not z.is_cuda
        or z.dtype not in (torch.float32, torch.float64)
        or z.ndim != 3
        or z.numel() >= 2**31
        or b.shape != (1, 1, b.numel())
        or z.shape[0] != 9
        or not z.shape[1]
        or z.shape[2] != 2 * b.numel()
        or not 64 <= b.numel() <= 64 * 65535
        or b.numel() % 64
        or b.device != z.device
        or b.dtype != z.dtype
        or not b.is_contiguous()
        or not z.is_contiguous()
        or torch.is_autocast_enabled()
        or torch.are_deterministic_algorithms_enabled()
        or requires_tensor_path(z, b)
        or torch.autograd.forward_ad._current_level >= 0
    ):
        return None
    key = (z.device, z.dtype, b.numel())
    if key in _unavailable:
        return None
    try:
        with torch.cuda.device(z.device):
            return _DegreeDot.apply(z, b)
    except LAUNCH_ERRORS as error:
        if not toolchain_unavailable(error):
            raise
        _unavailable.add(key)
        return None
