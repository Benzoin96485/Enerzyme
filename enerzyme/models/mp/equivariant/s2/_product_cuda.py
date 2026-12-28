"""Bilinear S² grid product. Project, multiply and project back in one tile."""

import torch
import triton
import triton.language as tl

from .grid import SO3Grid
from ...nn.guards import can_inline
from ...ops.triton_support import LAUNCH_ERRORS, requires_tensor_path, resolve_neg, row_input, toolchain_unavailable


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
    # Accumulate over grid rows, retaining only one slab for broad grids.
    # A and B project to the grid,
    # P projects back. These can be different in the pullback.
    e = tl.program_id(0).to(tl.int64)
    # Non-dense inputs, cotangents and grid views can span over 2**31 elements.
    d = tl.arange(0, TILE_D).to(tl.int64)
    c = tl.program_id(1) * TILE_C + tl.arange(0, TILE_C)
    features = (d[:, None] < D) & (c[None, :] < C)
    x = tl.load(X + e * sx0 + d[:, None] * sx1 + c[None, :], features, 0.0)
    y = tl.load(Y + e * sy0 + d[:, None] * sy1 + c[None, :], features, 0.0)
    result = tl.zeros((TILE_D, TILE_C), tl.float32)
    for start in range(0, G, TILE_G):
        g = (start + tl.arange(0, TILE_G)).to(tl.int64)
        coeffs = (g[:, None] < G) & (d[None, :] < D)
        a = tl.load(A + g[:, None] * sa0 + d[None, :] * sa1, coeffs, 0.0)
        b = tl.load(B + g[:, None] * sb0 + d[None, :] * sb1, coeffs, 0.0)
        p = tl.load(P + d[:, None] * sp0 + g[None, :] * sp1, tl.trans(coeffs), 0.0)
        ax = tl.dot(a, x, input_precision="ieee")
        by = tl.dot(b, y, input_precision="ieee")
        result = tl.dot(p, ax * by, acc=result, input_precision="ieee")
    tl.store(OUT + (e * D + d[:, None]) * C + c[None, :], result, features)


def _tensor_product(x, y, a, b, p):
    return p @ ((a @ x) * (b @ y))


class _Product(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, y, a, b, p):
        edges, coeff, channels = x.shape
        grid = a.shape[0]
        wide = coeff > 16 or grid > 64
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
                32 if coeff > 16 else 16,
                32 if wide else max(16, triton.next_power_of_2(grid)),
                32,
                num_warps=4 if wide else 2,
            )
        return out

    @staticmethod
    def backward(ctx, grad):
        # The two adjoints are grid products with transposed transforms.
        # Recursive use keeps mixed second derivatives in coefficient space.
        x, y, a, b, p = ctx.saved_tensors
        product = _tensor_product if requires_tensor_path(x, y, a, b, p, grad) else _Product.apply
        dx = product(grad, y, p.T, b, a.T) if ctx.needs_input_grad[0] else None
        dy = product(x, grad, a, p.T, b.T) if ctx.needs_input_grad[1] else None
        return dx, dy, None, None, None


_unavailable = set()


def fused_product(inputs, grid):
    # Reading the tables directly is equivalent only for the standard transforms.
    if (type(grid) is not SO3Grid or not can_inline(grid)
            or "to_grid" in vars(grid) or "from_grid" in vars(grid)):
        return None
    a, p = grid.to_grid_mat, grid.from_grid_mat
    if (
        not inputs.is_cuda
        or inputs.dtype != torch.float32
        or inputs.layout != torch.strided
        or inputs.ndim != 3
        or a.ndim != 2 or p.ndim != 2
        # One block per edge and per 32 channels of the half-width result.
        or inputs.shape[0] >= 2**31 or inputs.shape[2] > 2 * 32 * 65535
        or inputs.shape[-1] % 2
        or not 0 < inputs.shape[1] <= 32
        or not 0 < a.shape[0] <= 128
        or inputs.stride(-1) != 1
        or inputs.numel() < 65536
        or a.shape[1] != inputs.shape[1]
        or a.shape != p.T.shape
        or any(m.layout != torch.strided or m.device != inputs.device
               or m.dtype != inputs.dtype or m.requires_grad for m in (a, p))
        or torch.is_autocast_enabled()
        or torch.are_deterministic_algorithms_enabled()
        or requires_tensor_path(inputs, a, p)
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
