"""Deterministic polar frames and degree-wise maps for spherical transport."""

from dataclasses import dataclass, replace

import torch
from torch import nn

from ..graph import RotationRequest
from .ir import Port, _positive, _require, _width

PLAIN = {"channel_bias": 1, "lebedev_product": 2}
LITERAL = {"degree_projection": 1}


def infer(kind, args, opt, channels, sphere):
    a = args[0]
    if kind == "channel_bias":
        _require(a.irrep == "0e", "channel_bias requires scalar features")
        return [a], a.width
    _require(sphere is not None and a.irrep == "sphere", f"{kind} requires a global sphere")
    if kind == "lebedev_product":
        shift = args[1]
        _require(shift == Port(a.domain, "0e", shift.width) and a.width == 2 * shift.width,
                 "lebedev_product requires two equal fields and a matching scalar shift")
        return [replace(a, width=shift.width)], sphere.lmax
    _require(
        isinstance(opt, dict) and {"width"} <= opt.keys() <= {"width", "scale", "eps"}
        and _positive(opt.get("scale", 1.0)) and _positive(opt.get("eps", 1.0)),
        "degree_projection requires width and optional positive scale and RMS epsilon",
    )
    width = _width(opt["width"], channels)
    return [replace(a, width=width)], dict(
        inputs=a.width, outputs=width, scale=opt.get("scale", 1.0), eps=opt.get("eps"),
    )


@dataclass(frozen=True)
class PolarRequest(RotationRequest):
    """The inverse uses the unscaled adjoint of the retained Wigner rows."""

    def prepare(self, ctx):
        def build():
            from ..equivariant.sph.polar import polar_rotation

            unit = ctx.unit()
            matrix = polar_rotation(-unit if self.edge_sign < 0 else unit, self.lmax, self.backend.rows)
            return matrix, matrix.transpose(1, 2)

        return ctx.cached(("recipe_polar", self.backend, self.edge_sign), build)


def polar_request(sphere):
    from ..equivariant.sph.polar import order_rows

    backend = nn.Module()
    rows, _ = order_rows(sphere.lmax, sphere.mmax)
    backend.register_buffer("rows", rows, persistent=False)
    return PolarRequest(sphere.lmax, backend, sphere.mmax, sphere.edge_sign)


class _ChannelBias(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(width))

    def forward(self, x):
        return x + self.weight


class _LebedevProduct(nn.Module):
    """Exact bilinear projection using antipodal pairs on the Lebedev grid."""

    def __init__(self, lmax):
        super().__init__()
        from ..equivariant.sph.polar import quadrature

        even, odd, weights, restore = quadrature(lmax)
        for key, table in (("even", even), ("odd", odd), ("weights", weights),
                           ("order", restore.argsort()), ("restore", restore)):
            self.register_buffer(key, table, persistent=False)

    def forward(self, x, shift):
        from ..equivariant.sph.polar import grid_product

        return grid_product(x, shift, (self.even.to(x), self.odd.to(x), self.weights.to(x), self.order, self.restore))


def emit(module, op, inputs, sphere):
    if op.kind == "channel_bias":
        return module(lambda: _ChannelBias(op.literal), *inputs)
    if op.kind == "lebedev_product":
        return module(lambda: _LebedevProduct(op.literal), *inputs)
    from ..equivariant.sph.polar import DegreeLinear

    return module(lambda: DegreeLinear(sphere.lmax, **op.literal), *inputs)
