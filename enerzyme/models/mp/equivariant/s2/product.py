"""Bilinear product in coefficient space via a fixed spherical grid."""

from functools import lru_cache

import torch

from ...backend_precision import full_precision_matmul
from ...nn.md_kernels import allow_eager_kernels


@lru_cache(maxsize=1)
def _cuda_backend():
    try:
        from ._product_cuda import fused_product
    except ImportError:
        return None
    return fused_product


def try_grid_product(inputs, grid):
    """Return coefficients only if the adjoint can stay in coefficient space."""
    if (inputs.is_cuda and not torch.compiler.is_compiling() and torch.version.cuda is not None
            and allow_eager_kernels() and full_precision_matmul()):
        backend = _cuda_backend()
        if backend is not None:
            return backend(inputs, grid)
    return None


def grid_product(inputs, grid, *, optimize=True):
    """Multiply the two equal channel groups on S² and return coefficients."""
    if optimize:
        out = try_grid_product(inputs, grid)
        if out is not None:
            return out
    left, right = grid.to_grid(inputs).chunk(2, dim=-1)
    return grid.from_grid(left * right)


@lru_cache(maxsize=1)
def _merge_backend():
    try:
        from ._gate_merge_cuda import fused_merge
    except ImportError:
        return None
    return fused_merge


def gate_merge(x, scalars, *, optimize=True):
    """Gate [E,K,C] coefficients and add a SwiGLU residual to l=0 only."""
    if optimize and x.is_cuda and not torch.compiler.is_compiling() and allow_eager_kernels():
        backend = _merge_backend()
        if backend is not None:
            result = backend(x, scalars)
            if result is not None:
                return result
    a, b, c = scalars.chunk(3, dim=-1)
    out = x * c.sigmoid()
    out[:, :1] = out[:, :1] + torch.nn.functional.silu(a) * b
    return out
