"""Gated transport of node features and bond directions in a shared angular basis."""
from functools import lru_cache

import torch
from torch import Tensor

from ..nn.md_kernels import md_cuda_enabled
from .scatter import gather_sender, scatter_sum

MIN_EDGE_FEATURES = 65536
# Smaller split FP32 gates were slower on the ET moving-frame benchmark.
# Three MiB per gate corresponds to 6144 edges at the default width of 128.
MIN_FP32_HEAD_FEATURES = (3 << 20) // 4


def gated_vector_message(vector: Tensor, direction: Tensor, direction_gate: Tensor,
                         vector_gate: Tensor, sender: Tensor) -> Tensor:
    """Materialize [edges, components, channels] messages for edge-wise consumers."""
    source = gather_sender(vector, sender)
    if vector_gate.ndim == 3:
        # ET splits a [heads, 3 * head_dim] projection. Keep its interleaving
        # intact instead of copying both strided gates to flatten the heads.
        source = source.unflatten(-1, (vector_gate.shape[1], vector_gate.shape[2]))
        message = source * vector_gate.unsqueeze(1) + direction_gate.unsqueeze(1) * direction[:, :, None, None]
        return message.flatten(2)
    return source * vector_gate.unsqueeze(1) + direction_gate.unsqueeze(1) * direction.unsqueeze(-1)


@lru_cache(maxsize=1)
def _cuda_backend():
    try:
        from ._gated_vector_cuda import fused_sum
    except ImportError:
        return None
    return fused_sum


def gated_vector_sum(vector: Tensor, direction: Tensor, direction_gate: Tensor, vector_gate: Tensor,
                     receiver: Tensor, sender: Tensor, num_nodes: int, *, training: bool) -> Tensor:
    """Sum direction_gate * direction + vector_gate * vector[sender] at each receiver.

    The vector field has shape [nodes, components, channels] and directions
    [edges, components]. Gates can be [edges, channels] or [edges, heads, head_dim]
    with heads * head_dim = channels. The output always has flat channels.
    """
    if not torch.jit.is_scripting() and not torch.compiler.is_compiling() and not training:
        minimum = (MIN_FP32_HEAD_FEATURES if direction_gate.ndim == 3 and vector.dtype == torch.float32
                   else MIN_EDGE_FEATURES)
        if (direction_gate.numel() >= minimum and md_cuda_enabled(vector)
                and not torch.are_deterministic_algorithms_enabled()):
            backend = _cuda_backend()
            if backend is not None:
                result = backend(vector, direction, direction_gate, vector_gate, receiver, sender, num_nodes)
                if result is not None:
                    return result
    message = gated_vector_message(vector, direction, direction_gate, vector_gate, sender)
    return scatter_sum(message, receiver, num_nodes)
