"""Scalar contractions for directed edges and their line graph."""

from dataclasses import replace

import torch
from torch import nn

from ..nn.pair import bilinear
from .ir import _positive, _require, _width


LITERAL = {"bilinear": 2, "divide_offset": 2}


def infer(kind, args, opt, channels):
    a, b = args
    _require(
        a.irrep == b.irrep == "0e" and a.domain == b.domain and a.coefficients is None and b.coefficients is None,
        f"{kind} needs scalar channels on one domain",
    )
    if kind == "divide_offset":
        _require(a == b and _positive(opt), "divide_offset needs matching channels and a positive offset")
        return [a], opt
    width = _width(opt, channels)
    return [replace(a, width=width)], (a.width, b.width, width)


def bound_bilinear(left, right, owner):
    # BOTNet owns the contraction, DimeNet lends its bare weight.
    if isinstance(owner, nn.Module):
        return owner(left, right)
    return bilinear(left, right, owner)


class _Bilinear(nn.Module):
    """A learned output matrix for each pair of input channels."""

    def __init__(self, left, right, width):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(width, left, right))
        nn.init.normal_(self.weight, std=2.0 / right)

    def forward(self, left, right):
        return bilinear(left, right, self.weight)


def emit(graph, module, op, inputs):
    if op.kind == "divide_offset":
        shifted = graph.call_function(torch.add, (inputs[1], op.literal))
        return graph.call_function(torch.div, (inputs[0], shifted))
    return module(lambda: _Bilinear(*op.literal), *inputs)


def bilinear_sum(layer, left, right, index, count):
    """Project once per destination after summing pairwise channel products."""
    from ..ops import scatter_sum

    # DimeNet lends its live W parameter directly. Standalone programs and
    # other bindings retain the module that owns the same [out, left, right] layout.
    weight = layer.weight if isinstance(layer, nn.Module) else layer
    if not left.shape[0]:
        # Match scatter_sum's disconnected empty result, including the weight.
        return left.new_zeros((count, weight.shape[0]))
    pairs = (left.unsqueeze(-1) * right.unsqueeze(-2)).flatten(1)
    pooled = scatter_sum(pairs, index, count)
    return nn.functional.linear(pooled, weight.flatten(1))
