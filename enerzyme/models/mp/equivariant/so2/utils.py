"""SO(2) layout helpers for TECE / TACE SO(2) paths.

Adapted from https://github.com/xvzemin/tace (MIT).
"""

from __future__ import annotations

import math
from typing import Tuple

import torch

from ...backend_precision import full_precision_matmul
from ...nn.guards import can_inline
from ...nn.md_kernels import allow_eager_kernels


def order_permutation(signed_orders: torch.Tensor):
    """Indices for 0, +1, -1, +2, -2, ... and the inverse permutation.

    Stable ordering keeps resolutions and degrees in their original order
    within each signed group.
    """
    key = 2 * signed_orders.abs() + (signed_orders < 0).long()
    order = torch.argsort(key, stable=True)
    return order, order.argsort()


def order_block_sizes(order_sizes):
    """Order zero is real, higher orders each occupy two consecutive degree groups."""
    return (order_sizes[0], *(2 * n for n in order_sizes[1:]))


def combine_complex_pair(real, imag):
    """Combine independently filtered real and imaginary paths as A + iB."""
    ax, ay = real.unbind(1)
    bx, by = imag.unbind(1)
    return torch.stack((ax - by, ay + bx), dim=1)


def complex_pair(projected, concat_outputs=True):
    """Apply the real 2 × 2 block of a complex weight to (+m, -m).

    A linear with rows [A, B] applied to both input components gives
    [Ax, Bx, Ay, By]. Unbind the four rows together to join their gradients
    once, avoiding four independent slice backwards.
    """
    ax, bx, ay, by = projected.reshape(projected.shape[0], 4, projected.shape[2] // 2).unbind(1)
    if concat_outputs:
        return torch.stack((ax - by, ay + bx), dim=1)
    return (ax - by).unsqueeze(1), (ay + bx).unsqueeze(1)


def can_pack_pair(linear, x):
    """Pack only measured large FP32 orders with ordinary unhooked linears."""
    return (
        not torch.compiler.is_compiling()
        and not torch.jit.is_tracing() and allow_eager_kernels()
        and x.is_cuda
        and x.dtype == torch.float32
        and x.shape[0] >= 512
        and not torch.is_autocast_enabled()
        and not torch.are_deterministic_algorithms_enabled()
        and type(linear) is torch.nn.Linear
        and linear.bias is None
        and 32 <= linear.in_features <= 256
        and 64 <= linear.out_features <= 512
        and full_precision_matmul()
        and can_inline(linear)
    )


def can_pack_order_view(x, inputs):
    """Check layout and packing storage for [..., E, coefficients, channels].

    With I inputs and O outputs, forming the block matrix plus its second
    column takes 6*I*O elements per focus. Limit it to the volume of two
    E*O intermediate products even for the widest nonzero order. This is
    a storage bound, independent of the device's matrix throughput.
    """
    return (
        not torch.compiler.is_compiling() and not torch.jit.is_tracing()
        and x.device.type in ("cpu", "cuda")
        and x.dtype in (torch.float32, torch.float64)
        and x.layout == torch.strided
        and x.shape[-3] >= 3 * inputs
        and x.stride()[-2:] == (x.shape[-1], 1)
        and x.stride(-3) >= x.shape[-2] * x.shape[-1]
        and not torch.is_autocast_enabled(x.device.type)
        and not torch.are_deterministic_algorithms_enabled()
        and (x.dtype != torch.float32 or full_precision_matmul())
        and allow_eager_kernels()
    )


def can_pack_frozen_pair(linear, x):
    """The two signs form one row in memory, even with gaps between edges."""
    return (
        not torch.compiler.is_compiling()
        and type(linear) is torch.nn.Linear
        and linear.bias is None and not linear.weight.requires_grad
        and x.ndim == 3 and x.shape[1:] == (2, linear.in_features)
        and can_pack_order_view(x, linear.in_features) and can_inline(linear)
    )


def frozen_order_input(linear, x, *, allow_small_cuda=True):
    """Keep a sliced sign pair on the single-matrix linear path.

    A frozen weight and a gap between edges cause PyTorch to dispatch a
    batch of two-row matmuls. A contiguous pair folds the signs into the
    edge dimension, as PyTorch already does for trainable weights.
    """
    if (
        not torch.compiler.is_compiling() and not torch.jit.is_tracing()
        and type(linear) is torch.nn.Linear and not linear.weight.requires_grad
        and type(x) is torch.Tensor and x.layout == torch.strided
        and x.device.type in ("cpu", "cuda") and x.dtype in (torch.float32, torch.float64)
        and x.ndim == 3 and x.shape[1:] == (2, linear.in_features)
        and not x.is_contiguous() and x.stride(0) != 2 * x.stride(1)
        # Fold only substantial batches on the unpacked CUDA path. Count
        # a logical weight read per two-row product, including dtype and
        # both matrix dimensions. This is a work estimate, not an allocation.
        and (allow_small_cuda or not x.is_cuda
             or (x.shape[0] >= 1024 and x.shape[0] * linear.weight.numel() * x.element_size() >= 1 << 30))
        and not torch.is_autocast_enabled(x.device.type)
        and not torch.are_deterministic_algorithms_enabled()
        and allow_eager_kernels() and (x.dtype != torch.float32 or full_precision_matmul())
        and can_inline(linear)
    ):
        return x.contiguous()
    return x


def packed_complex_pair(x, weight):
    """Realify (A + iB)(x + iy) with one two-dimensional matrix multiply.

    Stack the two signs in the input instead of computing four intermediate
    edge products. An explicit focus axis batches independent weight matrices.
    Shapes are [..., E, 2, I] and [..., 2*O, I], with zero or one batch axis.
    Packing the weights is differentiable and per invocation.
    """
    real, imag = weight.chunk(2, dim=-2)
    matrix = torch.cat((weight, torch.cat((-imag, real), dim=-2)), dim=-1)
    pair = x.flatten(-2)
    if weight.ndim == 3:
        result = torch.bmm(pair, matrix.transpose(-2, -1))
    else:
        result = torch.nn.functional.linear(pair, matrix)
    return result.unflatten(-1, (2, real.shape[-2]))


def so2_expand_index(mmax: int, lmax: int, start: int = 0) -> Tuple[int, torch.Tensor]:
    expand_index = []
    offset = 0
    for m in range(start, mmax + 1):
        index = torch.arange(lmax + 1 - m)
        index = index + offset
        expand_index.append(index)
        if m > 0:
            expand_index.append(index)
        offset = offset + len(index)
    expand_index = torch.cat(expand_index, dim=0).long()
    return offset, expand_index


def so3_expand_index(mmax: int, lmax: int) -> Tuple[int, torch.Tensor]:
    assert mmax == lmax
    expand_index = torch.zeros([(lmax + 1) ** 2]).long()
    start_idx = 0
    for degree in range(lmax + 1):
        length = 2 * degree + 1
        expand_index[start_idx : start_idx + length] = degree
        start_idx = start_idx + length
    return lmax + 1, expand_index


def num_so2_components(lmax: int, mmax: int) -> int:
    total = lmax + 1
    for m in range(1, mmax + 1):
        total += 2 * (lmax + 1 - m)
    return total


def rotate_real_irrep(x: torch.Tensor, theta: float, m: int) -> torch.Tensor:
    # x: [B, 2, n, C]
    c = math.cos(m * theta)
    s = math.sin(m * theta)
    xr = x[:, 0]
    xi = x[:, 1]
    yr = c * xr - s * xi
    yi = s * xr + c * xi
    return torch.stack([yr, yi], dim=1)
