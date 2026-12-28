"""Radial and degree-wise operations for recursive equivariant products.

The block IR uses the same flat, channel-before-magnetic direct sums as
``irreps_linear``. DegreeMix and SparseCGProduct consume views of those sums,
one per degree. The recursion and which branches share a mix live in YAML.
"""

import operator
import re

from e3nn import o3

from ..equivariant.degree_blocks import modulate_harmonics, pack_features, split_spherical_harmonics
from ..equivariant.product_ladder import DegreeMix, SparseCGProduct
from ..nn.species_linear import SpeciesChannelLinear
from .ir import Port, _positive, _require, _width
from .irreps import _layout, _output

PLAIN = {"degree_modulate": 3, "degree_scalars": 1}
LITERAL = {"degree_mix": 1, "sparse_cg": 2, "species_linear": 1}


def _tower(width, lmax):
    return o3.Irreps([(width, (degree, (-1) ** degree)) for degree in range(lmax + 1)])


def _dimensions(port):
    layout = _layout(port)
    width, lmax = layout[0].mul, len(layout) - 1
    _require(
        port.domain in ("node", "edge") and layout == _tower(width, lmax),
        "expected a complete natural-parity tower of uniform width",
    )
    return width, lmax


def infer(kind, args, opt, channels, sphere):
    a = args[0]
    if kind == "species_linear":
        _require(
            a.domain == "node"
            and re.fullmatch("[0-5][eo]", a.irrep)
            and isinstance(opt, dict)
            and {"elements", "width"} <= set(opt) <= {"elements", "width", "bias"}
            and type(opt["elements"]) is int
            and opt["elements"] > 0
            and type(opt.get("bias", False)) is bool,
            "species_linear needs one node irrep, elements, width and optional boolean bias",
        )
        _require(not opt.get("bias") or a.irrep == "0e", "species_linear bias requires 0e")
        width = _width(opt["width"], channels)
        return [Port("node", a.irrep, width)], dict(opt, width=width)
    if kind == "degree_modulate":
        gate, sh = args[1:]
        copies, lmax = _dimensions(sh)
        _require(
            copies == 1
            and sh.domain == "edge"
            and gate == Port("edge", "0e", gate.width)
            and a == Port("edge", "0e", gate.width * (lmax + 1)),
            "degree_modulate needs C*(lmax+1) radial channels, C gates and one harmonic tower per edge",
        )
        return [_output("edge", _tower(gate.width, lmax))], lmax

    width, lmax = _dimensions(a)
    if kind == "degree_scalars":
        return [Port(a.domain, "0e", width)], width
    if kind == "degree_mix":
        _require(
            isinstance(opt, dict)
            and "width" in opt
            and set(opt) <= {"width", "lmax", "normalize", "epsilon"}
            and type(opt.get("normalize", True)) is bool
            and _positive(opt.get("epsilon", 1e-6)),
            "degree_mix needs width, optional lmax, boolean normalize and positive epsilon",
        )
        limit = opt.get("lmax", lmax)
        _require(type(limit) is int and 0 <= limit <= min(5, lmax), "invalid degree_mix lmax for input tower")
        out = _width(opt["width"], channels)
        return [_output(a.domain, _tower(out, limit))], dict(opt, width=out, lmax=limit)

    right, other = _dimensions(args[1])
    _require(a.domain == args[1].domain and right == width, "sparse_cg requires equal channel widths and domains")
    _require(type(opt) is int and 0 <= opt <= min(5, lmax + other), "unreachable sparse_cg output lmax")
    return [_output(a.domain, _tower(width, opt))], opt


def _blocks(x, width, lmax):
    return [
        x[:, width * degree**2 : width * (degree + 1) ** 2].unflatten(-1, (width, 2 * degree + 1))
        for degree in range(lmax + 1)
    ]


def _modulate_blocks(radial, sender, harmonics, lmax):
    radial = radial.unflatten(-1, (sender.shape[1], lmax + 1))
    return modulate_harmonics(radial, split_spherical_harmonics(harmonics, lmax), sender)


def _modulate(radial, sender, harmonics, lmax):
    return pack_features(_modulate_blocks(radial, sender, harmonics, lmax))


def _unpack(graph, value, width, lmax):
    # Consecutive degree operations can exchange their original list. Going
    # through cat and slice would give unused degrees zero gradients in place
    # of None, even when no Clebsch–Gordan path connects them to the loss.
    if value.op == "call_function" and value.target is pack_features:
        return value.args[0]
    return graph.call_function(_blocks, (value, width, lmax))


def trim_unused_packs(graph):
    """Materialize flat tensors only at a consumer that needs that layout."""
    for node in graph.nodes:
        if node.op == "call_function" and node.target is pack_features and not node.users:
            graph.erase_node(node)


def emit(graph, module, op, inputs, args, sphere, n, i):
    kind, opt = op.kind, op.literal
    call = graph.call_function
    if kind == "species_linear":
        features, species = inputs
        if args[0].degree:
            # A single irrep in the IR carries channels last. The native
            # species map shares one weight matrix over the magnetic axis.
            features = graph.call_method("transpose", (features, 1, 2))
        result = module(
            lambda: SpeciesChannelLinear(opt["elements"], args[0].width, opt["width"], opt.get("bias", False)),
            features, species,
        )
        return graph.call_method("transpose", (result, 1, 2)) if args[0].degree else result
    if kind == "degree_modulate":
        return call(_modulate, (*inputs, opt))
    width, left = _dimensions(args[0])
    a = _unpack(graph, inputs[0], width, left)
    if kind == "degree_scalars":
        return graph.call_method("squeeze", (call(operator.getitem, (a, 0)), -1))
    if kind == "degree_mix":
        mixed = module(
            lambda: DegreeMix(
                opt["lmax"],
                width,
                opt["width"],
                normalize=opt.get("normalize", True),
                epsilon=opt.get("epsilon", 1e-6),
            ),
            a,
        )
        return call(pack_features, (mixed,))
    right = _dimensions(args[1])[1]
    b = a if inputs[1] is inputs[0] else _unpack(graph, inputs[1], width, right)
    options = (True,) if kind == "exchange_cg" else ()
    if kind == "shared_cg":
        options = (opt["exchange"], True)
        opt = opt["lmax"]
    product = module(lambda: SparseCGProduct(width, left, right, opt), a, b, *options)
    if kind == "sparse_cg" and left == right and 2 <= left <= 5 and opt <= left:
        product.meta["packed_cg"] = args[0].domain
    return call(pack_features, (product,))
