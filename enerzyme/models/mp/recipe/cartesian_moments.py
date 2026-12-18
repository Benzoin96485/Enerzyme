"""Ordered Cartesian tensor powers, partial contractions and rank-wise maps.

A rank-r tensor has shape [items, 3**r, channels] with the scalar spatial
axis omitted. The last channel of a geometric dyad is a singleton, so the
same contraction works for edge messages and for products of node moments.
"""

from dataclasses import replace

import torch
from torch import nn

from ..basis.cartesian import cartesian_dyads
from ..ops.contraction import project_first
from ..equivariant.body_order import PathMix
from ..equivariant.cartesian_rank import ElementRankLinear, InterEinsum, RankLinear, project_rank as project_channels
from .ir import Port, _require, _width

PLAIN = {"cartesian_contract": 2, "cartesian_project": 1}
LITERAL = {
    "cartesian_dyad": 1,
    "cartesian_path_mix": 1,
    "cartesian_couple": 2,
    "cartesian_linear": 1,
    "cartesian_conditioned": 2,
    "cartesian_zeros": 1,
}


def _port(domain, rank, width):
    if rank < 2:
        return Port(domain, "0e" if rank == 0 else "1o", width)
    return Port(domain, f"cartesian:{rank}", width, 3**rank)


def _rank(port):
    if port.irrep == "0e":
        return 0
    if port.irrep == "1o":
        return 1
    _require(port.irrep.startswith("cartesian:"), "expected an ordered Cartesian tensor, polar vector or scalar")
    return int(port.irrep.split(":")[1])


def infer(kind, args, opt, channels, sphere):
    a = args[0]
    if kind == "cartesian_dyad":
        _require(
            a == Port("edge", "1o", 1) and type(opt) is int and 0 <= opt <= 6,
            "cartesian_dyad needs one polar vector per edge and a rank in 0..6",
        )
        return [_port("edge", opt, 1)], opt
    ra = _rank(a)
    if kind == "cartesian_project":
        _require(1 <= ra <= 6, "cartesian_project requires a non-scalar Cartesian tensor")
        return [a], None
    if kind == "cartesian_zeros":
        _require(type(opt) is int and 0 <= opt <= 6, "cartesian_zeros needs a rank in 0..6")
        return [_port(a.domain, opt, a.width)], opt
    if kind in ("cartesian_linear", "cartesian_conditioned"):
        if not isinstance(opt, dict):
            opt = {"width": opt}
        bias = opt.get("bias", False)
        _require(
            "width" in opt and set(opt) <= {"width", "bias"} and type(bias) is bool and (not bias or not ra),
            f"{kind} needs a width and permits a bias only on scalars",
        )
        if kind == "cartesian_conditioned":
            _require(
                args[1].irrep == "0e" and args[1].domain == a.domain,
                "cartesian_conditioned requires scalar attributes on the same domain",
            )
        width = _width(opt["width"], channels)
        return [replace(a, width=width)], dict(width=width, bias=bias, rank=ra)
    if kind == "cartesian_path_mix":
        _require(
            type(opt) is int and opt > 0 and a.width % opt == 0,
            "cartesian_path_mix needs a positive path count dividing the channel width",
        )
        return [replace(a, width=a.width // opt)], opt

    b = args[1]
    rb = _rank(b)
    _require(a.domain == b.domain, f"{kind} needs tensors on the same domain")
    _require(a.width == b.width or 1 in (a.width, b.width), "incompatible Cartesian channel widths")
    if kind == "cartesian_couple":
        _require(
            type(opt) is int and abs(ra - rb) <= opt <= min(6, ra + rb) and (ra + rb - opt) % 2 == 0,
            f"invalid Cartesian coupling of ranks {ra} and {rb} to {opt}",
        )
        return [_port(a.domain, opt, max(a.width, b.width))], opt
    _require(ra <= rb, "cartesian_contract needs the smaller rank first")
    return [_port(a.domain, rb - ra, max(a.width, b.width))], None


def _dyad(vectors, rank):
    dyad = cartesian_dyads(vectors.squeeze(-1), rank)[rank]
    return dyad.reshape(vectors.shape[0], 3**rank, 1) if rank else dyad.unsqueeze(-1)


def pack_rank(value):
    """Convert [N, C, 3, ...] into the shared [N, 3**rank, C] layout."""
    return value.flatten(2).transpose(1, 2) if value.ndim > 2 else value


def unpack_rank(value, rank):
    return value.transpose(1, 2).unflatten(-1, (3,) * rank) if rank else value


def _zeros(reference, rank):
    n, width = reference.shape[0], reference.shape[-1]
    return reference.new_zeros((n, 3**rank, width) if rank else (n, width))


def project_rank(value, matrix):
    return project_channels(value.transpose(1, 2), matrix).transpose(1, 2)


class _Traceless(nn.Module):
    def __init__(self, rank):
        super().__init__()
        from ...tace.cartnn import ICTD

        self.register_buffer("matrix", ICTD(rank, rank)[1][0].to(torch.get_default_dtype()))

    def forward(self, value):
        return project_rank(value, self.matrix)


def contract(feature, sink, feature_rank, sink_rank):
    """Contract all feature indices into the leading spatial indices of sink."""
    if feature_rank == 0:
        return (feature.unsqueeze(1) if sink_rank else feature) * sink
    if feature_rank == 1 and sink_rank == 2:
        return project_first(feature, sink.unflatten(1, (3, 3)))
    out_rank = sink_rank - feature_rank
    spatial = sink.unflatten(1, (3**feature_rank, 3**out_rank))
    product = torch.einsum("eac,eabc->ebc", feature, spatial)
    return product if out_rank else product.squeeze(1)


class _PackedPathMix(PathMix):
    def forward(self, features):
        paths = features.unflatten(-1, self.weight.shape).movedim((-2, -1), (0, 1))
        return super().forward(paths).movedim(0, -1)


def emit(graph, module, op, inputs, args, sphere, n, i):
    call = graph.call_function
    if op.kind == "cartesian_zeros":
        return call(_zeros, (*inputs, op.literal))
    if op.kind == "cartesian_project":
        return module(lambda: _Traceless(_rank(args[0])), *inputs)
    if op.kind == "cartesian_couple":
        left, right = map(_rank, args)
        out = op.literal
        comb = (left, right, out, (left + right - out) // 2)
        x, y = (call(unpack_rank, (v, rank)) for v, rank in zip(inputs, (left, right)))
        value = module(lambda: InterEinsum(comb), x, y)
        return call(pack_rank, (value,))
    if op.kind in ("cartesian_linear", "cartesian_conditioned"):
        width, rank, bias = (op.literal[k] for k in ("width", "rank", "bias"))

        def factory():
            if op.kind == "cartesian_linear":
                return RankLinear(args[0].width, width, rank, bias=bias)
            return ElementRankLinear(args[0].width, width, rank, args[1].width, bias=bias)

        value = call(unpack_rank, (inputs[0], rank))
        return call(pack_rank, (module(factory, value, *inputs[1:]),))
    if op.kind == "cartesian_dyad":
        return graph.call_function(_dyad, (*inputs, op.literal))
    if op.kind == "cartesian_contract":
        return graph.call_function(contract, (*inputs, _rank(args[0]), _rank(args[1])))
    return module(lambda: _PackedPathMix(op.literal, args[0].width // op.literal), *inputs)
