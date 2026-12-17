"""Weighted sums of relative solid-harmonic tensor products on padded neighbors."""

from .ir import Port, _require, _width
from .neighbors import DOMAINS

LITERAL = {"wigner_sum": 5}


def infer(kind, args, opt, channels, sphere):
    _require(
        sphere is not None
        and isinstance(opt, dict)
        and set(opt) == {"width", "order"}
        and type(opt["order"]) is int
        and 1 <= opt["order"] <= sphere.lmax,
        "wigner_sum needs a sphere, width and integer order in 1..lmax",
    )
    outgoing = _width(opt["width"], channels)
    receiver, source, values, weights, index = args
    domain = "fragment" if index.domain == "fragment_neighbor" else "node"
    _require(
        index.domain in DOMAINS
        and index == Port(index.domain, "index", 1)
        and receiver == Port("node", "1o", 1)
        and source == Port(domain, "1o", 1)
        and values == Port(domain, "sphere", values.width, sphere.global_size)
        and weights == Port(index.domain, "0e", weights.width)
        and weights.width > 0
        and values.width % weights.width == 0,
        "wigner_sum needs node positions, matching source positions and spherical values, "
        "scalar neighbor coefficients whose width divides the value width, and matching source indices",
    )
    return [Port("node", "sphere", outgoing, sphere.global_size)], dict(
        incoming=values.width,
        outgoing=outgoing,
        heads=weights.width,
        order=opt["order"],
    )


def _product(lmax, incoming, outgoing, heads, order):
    from e3nn import o3

    from ..._e3nn_codegen import traceable_e3nn_kernels
    from ..equivariant.e3nn.dispatch import preserve_buffer_keys
    from ..equivariant.sph.wigner6j import WignerTensorProduct

    def layout(width):
        # SO(3) coefficients include every degree, irrespective of inversion parity.
        return o3.Irreps([(width, (degree, 1)) for degree in range(lmax + 1)])

    with traceable_e3nn_kernels():
        product = WignerTensorProduct(layout(incoming), layout(outgoing), heads, order)
    return preserve_buffer_keys(product)


def _rows(flat, receiver):
    n = receiver.shape[0]
    return flat.unflatten(0, (n, flat.shape[0] // max(1, n)))


def emit(graph, module, op, inputs, sphere):
    receiver, source, values, weights, index = inputs
    return module(
        lambda: _product(sphere.lmax, **op.literal),
        graph.call_method("squeeze", (receiver, -1)),
        graph.call_method("squeeze", (source, -1)),
        values,
        graph.call_function(_rows, (weights, receiver)),
        graph.call_function(_rows, (index, receiver)),
    )
