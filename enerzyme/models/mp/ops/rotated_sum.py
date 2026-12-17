"""Receiver reduction of weighted local-frame attention values."""

from functools import lru_cache

import torch
from torch import Tensor

from .attention import _check_index, _check_weights, head_mul, weighted_sum
from .scatter import scatter_sum

# Small one-off calls avoid JIT setup. The CUDA sweep covers degrees of 48
# from 16 nodes upward (test/fixtures/validation/rotated_sum.json).
MIN_ROTATED_EDGES = 768


@lru_cache(maxsize=1)
def _cuda_backend():
    try:
        from ._rotated_sum_cuda import fused
    except ImportError:
        return None
    return fused


def rotated_sum(weights: Tensor, local: Tensor, inverse: Tensor, receiver: Tensor, num_nodes: int,
                *, optimize: bool = True) -> Tensor:
    """Weight [E,K,H*D] values, apply [E,R,K] matrices, and sum into [N,R,H*D].

    The inverse acts on components, independently of the channel axis carrying
    the H weights. Rectangular and dense matrices need no special structure.
    Set optimize=False for the literal weight, rotate, scatter reference.
    """
    if local.ndim != 3 or inverse.ndim != 3 or inverse.shape[0] != local.shape[0] or inverse.shape[2] != local.shape[1]:
        raise ValueError("Expected local [E,K,C] and inverse [E,R,K] with matching E and K")
    _check_weights(weights, local, local.shape[0])
    _check_index(receiver, local.shape[0])
    if inverse.device != local.device or receiver.device != local.device:
        raise ValueError("Expected inverse, receiver and local values on the same device")
    if (optimize and local.is_cuda and not torch.jit.is_scripting() and not torch.compiler.is_compiling()
            and local.shape[0] >= MIN_ROTATED_EDGES):
        backend = _cuda_backend()
        if backend is not None:
            result = backend(weights, local, inverse, receiver, num_nodes)
            if result is not None:
                return result
    if (optimize and local.shape[1] == inverse.shape[1] and weights.dtype == local.dtype == inverse.dtype
            and not torch.is_autocast_enabled(local.device.type)):
        return weighted_sum(weights, torch.bmm(inverse, local), receiver, num_nodes)
    return scatter_sum(torch.bmm(inverse, head_mul(weights, local)), receiver, num_nodes)
