"""Receiver sum of gated Cartesian sender vectors and bond directions."""
from functools import lru_cache

import torch
from torch import Tensor

from ..nn.md_kernels import md_cuda_enabled
from .scatter import gather_sender, scatter_sum

MIN_EDGE_FEATURES = 65536


def _eager_sum(vector, direction, direction_gate, vector_gate, receiver, sender, num_nodes):
    message = direction_gate.unsqueeze(1) * direction.unsqueeze(-1)
    message = message + vector_gate.unsqueeze(1) * gather_sender(vector, sender)
    return scatter_sum(message, receiver, num_nodes)


@lru_cache(maxsize=1)
def _cuda_backend():
    try:
        from ._gated_vector_cuda import fused_sum
    except ImportError:
        return None
    return fused_sum


def gated_vector_sum(vector: Tensor, direction: Tensor, direction_gate: Tensor, vector_gate: Tensor,
                     receiver: Tensor, sender: Tensor, num_nodes: int, *, training: bool) -> Tensor:
    """Sum direction_gate * direction + vector_gate * vector[sender] at each receiver."""
    if not torch.jit.is_scripting() and not torch.compiler.is_compiling() and not training:
        if (md_cuda_enabled(vector) and not torch.are_deterministic_algorithms_enabled()
                and direction_gate.numel() >= MIN_EDGE_FEATURES):
            backend = _cuda_backend()
            if backend is not None:
                result = backend(vector, direction, direction_gate, vector_gate, receiver, sender, num_nodes)
                if result is not None:
                    return result
    return _eager_sum(vector, direction, direction_gate, vector_gate, receiver, sender, num_nodes)
