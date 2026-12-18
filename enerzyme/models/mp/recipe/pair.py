"""Channel-diagonal operations on flat direct sums of irreps."""

import re

from ..._e3nn_codegen import traceable_e3nn_kernels
from .ir import _require, _width

PLAIN = {}
LITERAL = {"weighted_channels": 2, "channel_product": 2}


def infer(kind, args, opt, channels, sphere):
    from e3nn import o3

    from .irreps import _layout, _output

    first, second = args
    domain = first.domain
    _require(second.domain == domain, f"{kind} needs inputs on the same domain")
    left = _layout(first)
    if kind == "weighted_channels":
        width = _width(opt, channels)
        _require(
            all(mul == 1 for mul, _ in left),
            "weighted_channels needs a basis with multiplicity one per term",
        )
        _require(
            second.irrep == "0e" and second.width in (width, width * len(left)),
            f"weighted_channels needs {width} or {width * len(left)} scalar weights",
        )
        target = o3.Irreps([(width, ir) for _, ir in left])
        return [_output(domain, target)], width

    if isinstance(opt, dict):
        _require(
            "out" in opt and set(opt) <= {"out", "path_channel_coupling"}
            and type(opt.get("path_channel_coupling", True)) is bool,
            "channel_product expects out and optional boolean path_channel_coupling",
        )
    types = opt["out"] if isinstance(opt, dict) else opt
    _require(
        isinstance(types, list)
        and types
        and all(isinstance(t, str) and re.fullmatch("[0-5][eo]", t) for t in types)
        and len(set(types)) == len(types),
        "channel_product needs a list of distinct output types",
    )
    right = _layout(second)
    width = left[0].mul
    _require(
        all(mul == width for mul, _ in left + right),
        "channel_product requires equal multiplicities in both inputs",
    )
    target = o3.Irreps([(width, ir) for ir in types])
    reachable = {ir for _, a in left for _, b in right for ir in a * b}
    _require(all(ir in reachable for _, ir in target), "channel_product requests an unreachable type")
    return [_output(domain, target)], opt


def emit(graph, module, op, inputs, args, sphere, n, i):
    from ..equivariant.e3nn.channel_product import ChannelTensorProduct, WeightedSphericalChannels
    from .irreps import _flatten, _layout

    left = _layout(args[0])
    values = tuple(_flatten(graph, x, p) for x, p in zip(inputs, args))
    if op.kind in ("weighted_channels", "weighted_channels_sum"):
        reduce = op.kind == "weighted_channels_sum"
        width = op.literal["width"] if reduce else op.literal

        def lift():
            return WeightedSphericalChannels(left, width, args[1].width != width)

        if reduce:
            return module(lift, *values, i, n, name=op.literal["name"])
        return module(lift, *values)

    def product():
        # Inputs and output share the same channel multiplicity. Path order
        # follows the explicit output list, then the two input layouts.
        options = op.literal if isinstance(op.literal, dict) else {"out": op.literal}
        return ChannelTensorProduct(
            [(1, ir) for _, ir in left],
            [(1, ir) for _, ir in _layout(args[1])],
            [(1, ir) for ir in options["out"]],
            left[0].mul,
            path_channel_coupling=options.get("path_channel_coupling", True),
        )

    with traceable_e3nn_kernels():
        return module(product, *values)
