# Adapted from liyy2/E2Former (MIT) https://github.com/liyy2/E2Former
"""Invariant degree-wise products of two projected spherical arrays."""

import math

import torch
from torch import nn

from ...nn.md_kernels import allow_eager_kernels
from ...nn.norm import degree_index


class DegreeBilinear(nn.Module):
    """Project each degree twice and contract over its magnetic components.

    Maps ``[..., (lmax+1)**2, C]`` to ``[..., (lmax+1) * width]``, ordered
    by increasing degree. Only the left degree-zero map has a bias.
    """

    def __init__(self, in_features: int, width: int, lmax: int) -> None:
        super().__init__()
        self.in_features = in_features
        self.lmax = lmax
        self.weight = nn.Parameter(torch.randn((lmax + 1), width, in_features))
        bound = 1 / math.sqrt(in_features)
        torch.nn.init.uniform_(self.weight, -bound, bound)
        self.bias = nn.Parameter(torch.zeros(1, 1, width))
        self.weight2 = nn.Parameter(torch.randn((lmax + 1), width, in_features))
        torch.nn.init.uniform_(self.weight2, -bound, bound)
        self.register_buffer("expand_index", degree_index(lmax))

    def forward(self, input_embedding: torch.Tensor) -> torch.Tensor:
        products = self._project(input_embedding)
        return products.reshape(input_embedding.shape[:-2] + (products.shape[-1],))

    def _project(self, input_embedding: torch.Tensor) -> torch.Tensor:
        # Flatten leading axes for the projections and any following readout.
        shape = input_embedding.shape
        x = input_embedding.reshape(shape[:-2].numel(), shape[-2], shape[-1])
        packed = torch.cat((self.weight, self.weight2), dim=1)
        widths = [2 * ell + 1 for ell in range(self.lmax + 1)]
        if x.device.type == "cpu" and self.lmax == 2 and self.in_features >= 128 and self.bias.shape[-1] >= 128:
            # For wide CPU projections avoid replicating each weight 2l+1
            # times. A single transpose makes all three GEMMs contiguous.
            parts = x.transpose(0, 1).contiguous().split(widths)
            chunks = []
            for degree, (part, matrix) in enumerate(zip(parts, packed.unbind(0))):
                a, b = nn.functional.linear(part, matrix).chunk(2, dim=-1)
                if degree == 0:
                    chunks.append(((a + self.bias).to(a.dtype) * b).squeeze(0))
                else:
                    chunks.append((a * b).sum(0))
            return torch.cat(chunks, dim=-1)
        weights = packed.index_select(0, self.expand_index)
        projections = torch.bmm(x.transpose(0, 1), weights.transpose(1, 2))
        return _contract(projections, self.bias, widths)


def _contract(projections, bias, widths):
    if projections.is_cuda and len(widths) == 3 and not torch.compiler.is_compiling() and allow_eager_kernels():
        try:
            from ...ops._degree_cuda import fused_degree_dot
        except ImportError:
            pass
        else:
            result = fused_degree_dot(projections, bias)
            if result is not None:
                return result
    first, second = projections.transpose(0, 1).chunk(2, dim=-1)
    left, right = first.split(widths, dim=1), second.split(widths, dim=1)
    scalar = (left[0] + bias).to(first.dtype)
    chunks = [(scalar * right[0]).squeeze(1)]
    chunks.extend((a * b).sum(dim=1) for a, b in zip(left[1:], right[1:]))
    return torch.cat(chunks, dim=-1)
