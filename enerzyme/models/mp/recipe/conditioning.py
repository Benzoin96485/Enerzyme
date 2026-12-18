"""Graph-normalized allocations and smooth coordination-dependent gates."""

import torch
from torch import nn

from ..nn.drop import GraphDropPath
from ..ops import segment_softmax
from ..ops.coordination import coordination, coordination_scale
from .ir import Port, _positive, _require, _width


PLAIN = {"asinh": 1, "graph_softmax": 1}
LITERAL = {"coordination": 1, "coordination_scale": 1, "graph_drop_path": 1}


def infer(kind, args, opt, channels):
    a, = args
    if kind == "graph_drop_path":
        _require(a.domain == "node" and type(opt) in (int, float) and 0 <= opt < 1,
                 "graph_drop_path needs node features and a probability in [0, 1)")
        return [a], opt
    if kind == "asinh":
        _require(a.irrep == "0e", "asinh requires scalar features")
        return [a], None
    _require(a == Port("node", "0e", a.width), f"{kind} requires scalar node features")
    if kind == "graph_softmax":
        return [a], None
    _require(a.width == 1, f"{kind} needs a coordination number for each atom")
    if kind == "coordination":
        _require(_positive(opt), "coordination needs a positive reference")
        return [Port("node", "0e", 2)], opt
    _require(isinstance(opt, dict) and set(opt) == {"reference", "width"} and _positive(opt["reference"]),
             "coordination_scale requires a positive reference and width")
    width = _width(opt["width"], channels)
    return [Port("node", "0e", width)], dict(width=width, reference=opt["reference"])


class _CoordinationScale(nn.Module):
    def __init__(self, reference, width):
        super().__init__()
        self.reference = reference
        self.weight = nn.Parameter(torch.zeros(width))

    def forward(self, degree):
        return coordination_scale(degree, self.weight, self.reference)


def _softmax(logits, batch, count):
    return segment_softmax(logits, batch, count if count is not None else logits.shape[0], detach_max=True)


def emit(graph, module, op, inputs, batch, num_graphs):
    if op.kind == "graph_drop_path":
        return module(lambda: GraphDropPath(op.literal), *inputs, batch, num_graphs)
    if op.kind == "asinh":
        return graph.call_function(torch.asinh, inputs)
    if op.kind == "graph_softmax":
        return graph.call_function(_softmax, (*inputs, batch, num_graphs))
    if op.kind == "coordination":
        degree = graph.call_method("squeeze", (*inputs, -1))
        return graph.call_function(coordination, (degree, op.literal))
    return module(lambda: _CoordinationScale(**op.literal), *inputs)
