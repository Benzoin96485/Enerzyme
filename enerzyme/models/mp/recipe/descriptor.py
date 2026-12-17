"""Cartesian harmonic moments and invariant contractions for schema 2.

The signed real Cartesian basis coincides with ordinary polar vectors at
degree one. Above it, the packed symmetric traceless tensors have their
own port type so e3nn couplings cannot consume them by accident.
"""

import math
import operator
from dataclasses import replace

import torch
from torch import nn

from ..basis.angular import cartesian_harmonics
from ..equivariant.body_order import bispectrum_contraction, vector_tensor_invariants
from ..equivariant.cg import gaunt
from ..equivariant.gaunt import enumerate_degree_triples, probe_entries, probe_feature_count
from ..nn.descriptor import DescriptorCalibration, channel_gram, orthonormal_probe
from ..ops.geometry import smooth_norm
from .ir import Port, _positive, _require, _width

PLAIN = {
    "mix_modes": 2,
    "normalize_moment": 2,
    "sqrt": 1,
    "channel_gram": 1,
    "cross_gram": 2,
    "vector_tensor_invariants": 2,
    "gaunt_bispectrum": 3,
}
LITERAL = {
    "cartesian_harmonics": 1,
    "sqrt_offset": 1,
    "orthonormal_probe": 1,
    "descriptor_calibration": 1,
}


def _harmonic(degree):
    if degree == 1:
        return Port("edge", "1o", 1)
    return Port("edge", f"stf:{degree}", 1, 2 * degree + 1)


def _degree(port, domain="node"):
    for degree in range(1, 5):
        if port == replace(_harmonic(degree), domain=domain, width=port.width):
            return degree
    raise ValueError(f"expected a polar vector or a Cartesian harmonic moment on {domain}s")


def infer(kind, args, opt, channels, sphere):
    a = args[0]
    if kind == "cartesian_harmonics":
        _require(
            a == Port("edge", "1o", 1)
            and isinstance(opt, dict)
            and set(opt) == {"lmax", "epsilon"}
            and type(opt["lmax"]) is int
            and 1 <= opt["lmax"] <= 4
            and _positive(opt["epsilon"]),
            "cartesian_harmonics needs one polar edge vector, lmax in 1..4 and positive epsilon",
        )
        return [_harmonic(d) for d in range(1, opt["lmax"] + 1)], opt
    if kind in ("sqrt", "sqrt_offset"):
        _require(a.irrep == "0e", f"{kind} needs scalar features")
        if kind == "sqrt_offset":
            _require(_positive(opt), "sqrt_offset needs a positive offset")
        return [a], opt
    if kind == "mix_modes":
        b = args[1]
        _require(
            a.domain == b.domain and a.irrep == b.irrep == "0e" and a.width % b.width == 0,
            "mix_modes needs scalar weights and profiles whose width divides the weight width",
        )
        return [replace(a, width=a.width // b.width)], b.width
    if kind == "normalize_moment":
        _require(
            a.domain in ("node", "edge", "triplet")
            and args[1] in (Port(a.domain, "0e", 1), Port(a.domain, "0e", a.width)),
            "normalize_moment needs one normalizer per moment or channel on the same domain",
        )
        if a.irrep.startswith("irreps:"):
            # Independent scales on magnetic components would break equivariance.
            _require(args[1].width == 1, "normalize_moment needs one normalizer per packed row")
        elif a.irrep not in ("0e", "matrix", "stf_matrix") and not a.irrep.startswith(("polynomial:", "polynomial_degree:")):
            _degree(a, a.domain)
        return [a], None
    if kind == "cross_gram":
        b = args[1]
        _require(
            a.domain in ("node", "edge", "triplet") and a.domain == b.domain,
            "cross_gram needs moments on the same domain",
        )
        _require(_degree(a, a.domain) == _degree(b, b.domain), "cross_gram needs moments of the same degree")
        return [Port(a.domain, "0e", a.width * b.width)], None
    if kind == "descriptor_calibration":
        width = _width(opt, channels)
        _require(
            a == Port("node", "0e", a.width) and a.width >= width + 2,
            "descriptor_calibration needs node scalars ending with two masses and an embedding",
        )
        return [a], width

    degrees = tuple(_degree(p) for p in args)
    if kind == "orthonormal_probe":
        rank = _width(opt, channels)
        _require(rank <= a.width, "orthonormal_probe rank exceeds input width")
        return [replace(a, width=rank)], rank
    if kind == "channel_gram":
        return [Port("node", "0e", a.width * (a.width + 1) // 2)], None
    if kind == "vector_tensor_invariants":
        _require(degrees == (1, 2), "vector_tensor_invariants needs degrees one and two in that order")
        ranks = (a.width, args[1].width)
        return [
            Port("node", "0e", probe_feature_count((1, 1, 2), ranks)),
            Port("node", "0e", math.prod(ranks)),
        ], ranks
    if kind == "gaunt_bispectrum":
        _require(degrees in enumerate_degree_triples(4), "gaunt_bispectrum needs an ordered, even degree triple")
        widths = {degree: p.width for degree, p in zip(degrees, args)}
        _require(
            all(widths[d] == p.width for d, p in zip(degrees, args)),
            "gaunt_bispectrum needs a common probe per degree",
        )
        ranks = tuple(widths.get(d, 0) for d in range(1, max(degrees) + 1))
        return [Port("node", "0e", probe_feature_count(degrees, ranks))], (degrees, ranks)
    raise AssertionError(kind)


class _Gram(nn.Module):
    def __init__(self, width):
        super().__init__()
        row, col = torch.triu_indices(width, width)
        self.register_buffer("index", row * width + col, persistent=False)
        self.register_buffer("offdiag", row != col, persistent=False)

    def forward(self, value):
        scale = torch.ones_like(self.offdiag, dtype=value.dtype).masked_fill_(self.offdiag, math.sqrt(2.0))
        return channel_gram(value, self.index, scale)


class _Cubic(nn.Module):
    """Gather the independent probe orbits with their isometric scales."""

    def __init__(self, degrees, ranks):
        super().__init__()
        index, scale = probe_entries(degrees, ranks)
        self.register_buffer("index", torch.as_tensor(index), persistent=False)
        self.register_buffer("scale", torch.as_tensor(scale), persistent=False)

    def pack(self, full):
        return full.index_select(1, self.index) * self.scale.to(full)


class _VectorTensor(_Cubic):
    def forward(self, vector, tensor):
        cubic, quartic = vector_tensor_invariants(vector, tensor)
        return self.pack(cubic), quartic


class _Gaunt(_Cubic):
    def __init__(self, degrees, ranks):
        super().__init__(degrees, ranks)
        coupling = gaunt(*degrees, dtype=torch.float64, convention="dpa4c")
        self.register_buffer("coupling", coupling, persistent=False)

    def forward(self, a, b, c):
        return self.pack(bispectrum_contraction(self.coupling.to(a), a, b, c))


def _harmonics(vector, lmax, epsilon):
    displacement = vector.squeeze(-1)
    direction = displacement / smooth_norm(displacement, epsilon)
    return cartesian_harmonics(direction, lmax)


def emit(graph, module, op, inputs, args, sphere, n, i):
    kind, opt = op.kind, op.literal
    call = graph.call_function
    a = inputs[0]
    if kind == "cartesian_harmonics":
        if opt.get("pre_normalized"):
            # A native descriptor can borrow the radial layer's smooth direction.
            table = call(cartesian_harmonics, (graph.call_method("squeeze", (a, -1)), opt["lmax"]))
        else:
            table = call(_harmonics, (a, opt["lmax"], opt["epsilon"]))
        values = [
            call(operator.getitem, (table, (slice(None), slice(d**2, (d + 1) ** 2), None)))
            for d in range(1, opt["lmax"] + 1)
        ]
        return values if len(values) > 1 else values[0]
    if kind == "mix_modes":
        mixing = graph.call_method("unflatten", (a, -1, (args[0].width // opt, opt)))
        modes = graph.call_method("unsqueeze", (inputs[1], -2))
        return graph.call_method("sum", (call(operator.mul, (mixing, modes)), -1))
    if kind in ("sqrt", "sqrt_offset"):
        return call(torch.sqrt, (a if opt is None else call(operator.add, (a, opt)),))
    if kind == "normalize_moment":
        flat = args[0].irrep == "0e" or args[0].irrep.startswith("irreps:")
        mass = inputs[1] if flat else graph.call_method("unsqueeze", (inputs[1], 1))
        return call(operator.truediv, (a, mass))
    if kind == "orthonormal_probe":
        return module(lambda: orthonormal_probe(args[0].width, opt), a)
    if kind == "channel_gram":
        return module(lambda: _Gram(args[0].width), a)
    if kind == "cross_gram":
        transposed = graph.call_method("transpose", (a, 1, 2))
        return graph.call_method("flatten", (call(torch.matmul, (transposed, inputs[1])), 1))
    if kind == "vector_tensor_invariants":
        pair = module(lambda: _VectorTensor((1, 1, 2), opt), *inputs)
        return [call(operator.getitem, (pair, k)) for k in range(2)]
    if kind == "gaunt_bispectrum":
        degrees, ranks = opt
        return module(lambda: _Gaunt(degrees, ranks), *inputs)
    if kind == "descriptor_calibration":
        return module(lambda: DescriptorCalibration(args[0].width, opt), a)
    raise AssertionError(kind)
