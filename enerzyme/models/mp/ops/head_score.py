"""Per-head scores from the scalar channels of an SO(2) projection."""

from functools import lru_cache

import torch
from torch import nn

from ..nn.activation import SmoothLeakyReLU
from ..nn.guards import can_inline
from ..nn.md_kernels import allow_eager_kernels


@lru_cache(maxsize=1)
def _cuda_backend():
    try:
        from ._head_score_cuda import fused_score
    except ImportError:
        return None
    return fused_score


def activation_head_score(x, weight, activation, *, dropout=None, optimize=True):
    """Apply activation, optional dropout and a learned vector per head.

    Accept flat [E,H*D] or split [E,H,D] inputs, with weights [H,D].
    Keep the activation's original shape for hooks and native execution.
    """
    if (optimize and x.is_cuda and not torch.compiler.is_compiling() and not torch.jit.is_scripting()
            and (type(activation) is SmoothLeakyReLU or (type(activation) is nn.SiLU and not activation.inplace))
            and allow_eager_kernels() and can_inline(activation)
            and (dropout is None or (type(dropout) is nn.Identity and can_inline(dropout)))):
        backend = _cuda_backend()
        if backend is not None:
            slope = activation.alpha if type(activation) is SmoothLeakyReLU else 0.0
            result = backend(x.unflatten(-1, weight.shape) if x.ndim == 2 else x, weight, slope)
            if result is not None:
                return result
    y = activation(x)
    if dropout is not None:
        y = dropout(y)
    if y.ndim == 2:
        y = y.unflatten(-1, weight.shape)
    return torch.einsum("ehd,hd->eh", y, weight)
