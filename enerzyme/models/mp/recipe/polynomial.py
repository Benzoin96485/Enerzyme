"""Packed polynomial harmonics, vector contractions and scalar path mixing."""

import operator

import torch
from torch import nn

from ..basis.angular import angular_dim, polynomial_spherical_harmonics, split_degrees
from ..nn.field_norm import TensorLayerNorm
from ..ops.rejection import vector_rejection
from .ir import Port, _positive, _require


PLAIN = {"channel_max": 1, "split_degrees": 1, "vector_rejection": 2, "learned_sum": None}
LITERAL = {"polynomial_harmonics": 1, "tensor_rms": 2, "group_sparse_cg": 2, "roll_channels": 1}


def infer(kind, args, opt):
    a = args[0]
    angular = a.irrep in ("1o", "1e") or a.irrep.startswith(("polynomial:", "polynomial_degree:"))
    if kind == "channel_max":
        _require(a.domain in ("node", "edge") and a.irrep == "0e", "channel_max needs invariant node or edge channels")
        return [Port(a.domain, "0e", 1)], None
    if kind == "learned_sum":
        _require(
            len(args) >= 2 and a.irrep == "0e" and all(p == a for p in args),
            "learned_sum needs at least two matching scalar features",
        )
        return [a], len(args)
    if kind == "vector_rejection":
        _require(
            a == args[1] and angular,
            "vector_rejection needs matching vectors or polynomial features",
        )
        return [a], None
    if kind == "group_sparse_cg":
        _require(
            a == args[1] == Port("node", "polynomial:2", a.width, angular_dim(2))
            and type(opt) is int
            and opt > 0
            and a.width % opt == 0,
            "group_sparse_cg needs matching polynomial:2 nodes and a positive group count dividing the width",
        )
        return [a], (a.width, opt)
    if kind == "roll_channels":
        _require(
            type(opt) is int and (a.irrep == "0e" or angular),
            "roll_channels needs scalars, vectors or polynomial features and an integer shift",
        )
        return [a], opt
    if kind == "polynomial_harmonics":
        _require(
            a == Port("edge", "1o", 1) and type(opt) is int and 1 <= opt <= 4,
            "polynomial_harmonics needs polar edge directions and lmax in 1..4",
        )
        return [Port("edge", f"polynomial:{opt}", 1, angular_dim(opt))], opt
    packed = args[-1]
    _require(packed.irrep.startswith("polynomial:"), f"{kind} requires packed polynomial harmonics")
    lmax = int(packed.irrep.split(":")[1])
    if kind == "tensor_rms":
        _require(
            a == Port(packed.domain, "0e", packed.width) and _positive(opt),
            "tensor_rms needs matching scalar and polynomial channels and positive epsilon",
        )
        return args, (lmax, packed.width, opt)
    # Degree one is xyz. Keep higher degrees distinct from Cartesian STF
    # and e3nn layouts so coupling rules cannot silently change basis.
    ports = [Port(a.domain, "1o", a.width)]
    ports.extend(Port(a.domain, f"polynomial_degree:{d}", a.width, 2 * d + 1) for d in range(2, lmax + 1))
    return ports, lmax


def weighted_sum(weight, *terms):
    values = torch.stack(terms)
    return (values * weight.to(values.dtype)[:, None, None]).sum(dim=0)


class LearnedSum(nn.Module):
    """One trainable scalar per input, shared by all rows and channels."""

    def __init__(self, count):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(count))

    def forward(self, *terms):
        return weighted_sum(self.weight, *terms)


def emit(graph, module, op, inputs):
    call = graph.call_function
    if op.kind == "channel_max":
        return call(torch.amax, (*inputs, -1, True))
    if op.kind == "learned_sum":
        return module(lambda: LearnedSum(op.literal), *inputs)
    if op.kind == "vector_rejection":
        return call(vector_rejection, inputs)
    if op.kind == "group_sparse_cg":
        from ...freecg.cg import GroupSparseCG

        return module(lambda: GroupSparseCG(*op.literal, shuffle_scale=0), *inputs)
    if op.kind == "roll_channels":
        return call(torch.roll, (*inputs, op.literal, -1))
    if op.kind == "polynomial_harmonics":
        direction = graph.call_method("squeeze", (inputs[0], -1))
        values = call(polynomial_spherical_harmonics, (direction, op.literal))
        return graph.call_method("unsqueeze", (values, -1))
    if op.kind == "tensor_rms":
        result = module(lambda: TensorLayerNorm(*op.literal), *inputs)
    else:
        result = call(split_degrees, (*inputs, op.literal))
    fields = tuple(call(operator.getitem, (result, k)) for k in range(len(op.outputs)))
    return fields[0] if len(fields) == 1 else fields
