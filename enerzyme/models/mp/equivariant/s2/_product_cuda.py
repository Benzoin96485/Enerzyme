"""Bilinear S² grid product. Project, multiply and project back in one tile."""

import torch
import triton
import triton.language as tl

from ...ops.triton_support import LAUNCH_ERRORS, resolve_neg, row_input, toolchain_unavailable


@triton.jit
def _product(
    X,
    Y,
    A,
    B,
    P,
    OUT,
    sx0,
    sx1,
    sy0,
    sy1,
    sa0,
    sa1,
    sb0,
    sb1,
    sp0,
    sp1,
    D: tl.constexpr,
    G: tl.constexpr,
    C: tl.constexpr,
    TILE_D: tl.constexpr,
    TILE_G: tl.constexpr,
    TILE_C: tl.constexpr,
):
    # Each edge/channel tile fits on chip. A and B project to the grid,
    # P projects back. These can be different in the pullback.
    e = tl.program_id(0).to(tl.int64)
    d = tl.arange(0, TILE_D)
    g = tl.arange(0, TILE_G)
    c = tl.program_id(1) * TILE_C + tl.arange(0, TILE_C)
    features = (d[:, None] < D) & (c[None, :] < C)
    coeffs = (g[:, None] < G) & (d[None, :] < D)
    x = tl.load(X + e * sx0 + d[:, None] * sx1 + c[None, :], features, 0.0)
    y = tl.load(Y + e * sy0 + d[:, None] * sy1 + c[None, :], features, 0.0)
    a = tl.load(A + g[:, None] * sa0 + d[None, :] * sa1, coeffs, 0.0)
    b = tl.load(B + g[:, None] * sb0 + d[None, :] * sb1, coeffs, 0.0)
    p = tl.load(P + d[:, None] * sp0 + g[None, :] * sp1, tl.trans(coeffs), 0.0)
    ax = tl.dot(a, x, input_precision="ieee")
    by = tl.dot(b, y, input_precision="ieee")
    result = tl.dot(p, ax * by, input_precision="ieee")
    tl.store(OUT + (e * D + d[:, None]) * C + c[None, :], result, features)


class _Product(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, y, a, b, p):
        edges, coeff, channels = x.shape
        grid = a.shape[0]
        out = torch.empty_like(x, memory_format=torch.contiguous_format)
        ctx.save_for_backward(x, y, a, b, p)
        x, y = row_input(x), row_input(y)
        a, b, p = resolve_neg(a, b, p)
        with torch.cuda.device(x.device):
            _product[(edges, triton.cdiv(channels, 32))](
                x,
                y,
                a,
                b,
                p,
                out,
                *x.stride()[:2],
                *y.stride()[:2],
                *a.stride(),
                *b.stride(),
                *p.stride(),
                coeff,
                grid,
                channels,
                16,
                max(16, triton.next_power_of_2(grid)),
                32,
                num_warps=2,
            )
        return out

    @staticmethod
    def backward(ctx, grad):
        # The two adjoints are grid products with transposed transforms.
        # Recursive use keeps mixed second derivatives in coefficient space.
        x, y, a, b, p = ctx.saved_tensors
        dx = _Product.apply(grad, y, p.T, b, a.T) if ctx.needs_input_grad[0] else None
        dy = _Product.apply(x, grad, a, p.T, b.T) if ctx.needs_input_grad[1] else None
        return dx, dy, None, None, None


_unavailable = set()


def fused_product(inputs, grid):
    a, p = grid.to_grid_mat, grid.from_grid_mat
    if (
        inputs.dtype != torch.float32
        or inputs.ndim != 3
        or inputs.shape[-1] % 2
        or inputs.shape[1] > 16
        or a.shape[0] > 64
        or inputs.stride(-1) != 1
        or inputs.numel() < 65536
        or a.shape[1] != inputs.shape[1]
        or a.shape != p.T.shape
        or any(m.device != inputs.device or m.dtype != inputs.dtype or m.requires_grad for m in (a, p))
        or torch.is_autocast_enabled()
        or torch.are_deterministic_algorithms_enabled()
        or torch._C._are_functorch_transforms_active()
        or torch.autograd.forward_ad._current_level >= 0
    ):
        return None
    key = (inputs.device, inputs.shape[1:], a.shape[0])
    if key in _unavailable:
        return None
    try:
        x, y = inputs.chunk(2, dim=-1)
        return _Product.apply(x, y, a, a, p)
    except LAUNCH_ERRORS as error:
        if not toolchain_unavailable(error):
            raise
        _unavailable.add(key)
        return None
