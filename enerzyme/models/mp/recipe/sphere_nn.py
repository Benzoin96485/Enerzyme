"""Channel mixing, normalization and invariant contractions of spherical arrays."""

import torch

from .ir import Port, _require, _width

PLAIN = {"replace_scalar": 2, "sphere_gate": 2}
LITERAL = {"degree_bilinear": 1, "sphere_norm": 1}


def infer(kind, args, opt, channels, sphere):
    a = args[0]
    allow_local = kind in ("replace_scalar", "sphere_gate")
    _require(
        sphere is not None
        and (
            a == Port(a.domain, "sphere", a.width, sphere.global_size)
            or (allow_local and a == Port("edge", "local", a.width, sphere.local_size))
        ),
        f"{kind} requires a global sphere" + (" or local edge coefficients" if allow_local else ""),
    )
    if kind == "sphere_gate":
        _require(
            args[1] == Port(a.domain, "0e", sphere.lmax * a.width),
            "sphere_gate needs one scalar per nonzero degree and channel on the same domain",
        )
        return [a], a.edge_local
    if kind == "replace_scalar":
        _require(
            args[1] == Port(a.domain, "0e", a.width),
            "replace_scalar needs scalar features of the same width and domain",
        )
        return [a], None
    if kind == "sphere_norm":
        from ..equivariant.sph.layer_norm import SPHERE_NORMS

        _require(opt in SPHERE_NORMS, f"sphere_norm needs one of {SPHERE_NORMS}")
        return [a], dict(norm_type=opt, num_channels=a.width)
    if kind == "degree_bilinear":
        width = _width(opt, channels)
        return [Port(a.domain, "0e", width * (sphere.lmax + 1))], dict(in_features=a.width, width=width)
    raise AssertionError(kind)


def _replace_scalar(x, scalar):
    return torch.cat((scalar.unsqueeze(1), x[:, 1:]), dim=1)


def emit(graph, module, op, inputs, sphere):
    if op.kind == "sphere_gate":
        from ..equivariant.s2grid import SphericalGate

        # Edges stay in signed order-major layout between the two SO(2)
        # convolutions. Node coefficients already use the global degree order.
        limit = sphere.mmax if op.literal else sphere.lmax
        return module(lambda: SphericalGate(sphere.lmax, limit, use_m_primary=op.literal), *inputs)
    if op.kind == "replace_scalar":
        return graph.call_function(_replace_scalar, inputs)
    if op.kind == "sphere_norm":
        from ..equivariant.sph.layer_norm import get_normalization_layer

        return module(lambda: get_normalization_layer(lmax=sphere.lmax, **op.literal), *inputs)
    if op.kind == "degree_bilinear":
        from ..equivariant.sph.bilinear import DegreeBilinear

        return module(lambda: DegreeBilinear(lmax=sphere.lmax, **op.literal), *inputs)
    raise AssertionError(op.kind)
