"""Typed direct sums in e3nn order, with explicit mixing, products and gates.

Single-degree ports store magnetic components before channels. A direct sum
is flat, with channels before magnetic components within each term. Keep its
ordered layout (including parity) in the type until a gate unpacks it.
"""

import operator
import re

import torch
from e3nn import o3
from e3nn.nn import Gate, NormActivation

from ..._e3nn_codegen import traceable_e3nn_kernels
from ..equivariant.cg import coupling_paths
from ..equivariant.e3nn import (
    ElementIrrepsLinear,
    EquivariantLayerNormV2,
    EquivariantRMSNormSH,
    FullyConnectedTensorProductRescale,
    Gate as SigmoidGate,
    IrrepsLinear,
    LinearRS,
    UUUTensorProduct,
    irreps2gate,
    tp_out_irreps_with_instructions,
)
from ..equivariant.e3nn.channelwise import (
    IrrepsEmbed,
    bilinear_factors,
    embedding_pairs,
    separate_paths,
    uuu_instructions,
    uvu_instructions,
)
from ..equivariant.e3nn.rms_norm import EqnormRMSNorm, RMSLayerNorm, one_irrep_per_degree
from ..equivariant.e3nn.tensor_product import depthwise_paths, depthwise_tensor_product, external_tensor_product
from ..equivariant.e3nn.tools import generate_paths
from ..equivariant.layout import LayoutTransform
from ..nn.activation import resolve_scalar_activation
from ..ops import attention
from .ir import Port, _positive, _require, _width


def _layout(port):
    if port.irrep.startswith("irreps:"):
        return o3.Irreps(port.irrep.removeprefix("irreps:"))
    _require(re.fullmatch("[0-5][eo]", port.irrep), "expected single or direct-sum irreps")
    return o3.Irreps([(port.width, port.irrep)])


def _packed(domain, layout):
    return Port(domain, "irreps:" + str(layout.simplify()), layout.dim)


def _uuu_layout(layout, width):
    """Recover per-path channel groups merged by packing, without moving data."""
    if width is None:
        return layout
    _require(all(mul % width == 0 for mul, _ in layout), "irreps_uuu width must divide each multiplicity")
    return o3.Irreps([(width, ir) for mul, ir in layout for _ in range(mul // width)])


def _explicit_paths(kind, left, right, target, triples):
    """Validate the slot graph independently of its channel connection mode."""
    _require(isinstance(triples, list) and triples, f"{kind} needs a nonempty paths list")
    paths = []
    for path in triples:
        _require(
            isinstance(path, list) and len(path) == 3
            and all(type(idx) is int and 0 <= idx < len(layout)
                    for idx, layout in zip(path, (left, right, target))),
            f"{kind} path needs three in-range slot indices",
        )
        i, j, k = path
        _require(target[k].ir in left[i].ir * right[j].ir, f"{kind} path violates angular momentum or parity")
        paths.append((i, j, k))
    _require(len({k for _, _, k in paths}) == len(target), f"{kind} paths must populate every output slot")
    _require(len(set(paths)) == len(paths), f"duplicate {kind} path")
    return tuple(paths)


def _fc_paths(left, right, target, options):
    if "paths" in options:
        return _explicit_paths("irreps_fc", left, right, target, options["paths"])
    return coupling_paths(*(tuple(term.ir for term in layout) for layout in (left, right, target)))


def _tp_paths(left, right, target, options):
    """Keep uvu radial weight ordering identical in inference and lowering."""
    if "paths" in options:
        # One radial matrix per instruction, in the order written. Output
        # slots may receive several compatible contributions.
        widths = [None] * len(target)
        instructions = []
        for i, j, k in _explicit_paths("irreps_tp", left, right, target, options["paths"]):
            _require(widths[k] in (None, left[i].mul), "irreps_tp paths to one output need equal left widths")
            widths[k] = left[i].mul
            instructions.append((i, j, k, "uvu", True))
        return o3.Irreps([(width, term.ir) for width, term in zip(widths, target)]), instructions
    by_input = options.get("order") == "input"
    if "l1l2" not in options:
        return tp_out_irreps_with_instructions(left, right, target, sort_by_output=not by_input)
    paths, mid = generate_paths(target.sort().irreps, left, right, l1l2=options["l1l2"])
    if by_input:
        paths.sort()
    return mid, paths


def _check_projection(kind, left, target, options):
    if options.get("allow_missing", False):
        # A residual projection can have zero rows where the tensor
        # product creates an irrep that the input does not yet contain.
        _require(any(ir in left for _, ir in target), f"{kind} has no matching terms")
    else:
        _require(all(ir in left for _, ir in target), f"{kind} cannot introduce a new type")


def sphere_layout(kind, port, sphere):
    """Convert only a complete natural-parity tower with one common width."""
    to_sphere = kind == "irreps_to_sphere"
    width = _layout(port)[0].mul if to_sphere else port.width
    layout = o3.Irreps([(width, (degree, (-1) ** degree)) for degree in range(sphere.lmax + 1)])
    spectrum = Port(port.domain, "sphere", width, sphere.global_size)
    flat = _packed(port.domain, layout)
    _require(port == (flat if to_sphere else spectrum), f"{kind} needs a sphere or its complete layout {layout}")
    return [spectrum if to_sphere else flat], str(layout)


class _FlatLayout(LayoutTransform):
    def forward(self, x):
        return self.inverse(x)


def layout_transform(kind, layout):
    return (LayoutTransform if kind == "irreps_to_sphere" else _FlatLayout)(layout)


def _output(domain, layout):
    # Pure scalar outputs can feed ordinary scores and scalar readouts.
    if layout == o3.Irreps([(layout.dim, "0e")]):
        return Port(domain, "0e", layout.dim)
    return _packed(domain, layout)


def active_terms(op, ports):
    """Output terms that can receive a tensor product or a learned scalar bias."""
    left = _layout(ports[op.inputs[0]])
    right = o3.Irreps("1x0e") if len(op.inputs) == 1 else _layout(ports[op.inputs[1]])
    reachable = {ir for _, a in left for _, b in right for ir in a * b}
    if op.kind != "irreps_fc" and op.literal.get("bias", True):
        reachable.add(o3.Irrep("0e"))
    return tuple(ir in reachable for _, ir in _layout(ports[op.name]))


def _target(opt, channels):
    _require(isinstance(opt, str), "expected an irreps layout such as Cx0e + 2Cx1o")
    terms = []
    for term in opt.split("+"):
        match = re.fullmatch(r"(C|[1-9][0-9]*C?)x([0-4][eo])", term.strip())
        _require(match, f"invalid irreps term {term!r}")
        width = _width(match[1], channels) if match[1].endswith("C") else int(match[1])
        terms.append((width, match[2]))
    return o3.Irreps(terms)


def _gate_parts(layout):
    scalars = o3.Irreps([(mul, ir) for mul, ir in layout if ir.l == 0])
    tensors = o3.Irreps([(mul, ir) for mul, ir in layout if ir.l > 0])
    _require(scalars + tensors == layout, "irreps_gate outputs must place scalars first")
    gates = o3.Irreps([(mul, "0e") for mul, _ in tensors])
    return scalars, gates, tensors


def _channelwise_paths(left, right, target, opt):
    if opt["mode"] == "uvu":
        paths, actual = uvu_instructions(left, right, target)
    else:
        paths, actual = uuu_instructions(left, right, target, min_dim=opt.get("min_dim", False))
        _require(actual, "irreps_channelwise needs a uuu path for each output multiplicity")
    if not opt.get("merge", True):
        return separate_paths(paths, actual)
    _require(actual == target, "irreps_channelwise needs a uuu path for each output multiplicity")
    return paths, actual


def infer(kind, args, opt, channels):
    """Check allowed paths and radial weight counts before allocating modules."""
    if kind in ("irreps_harmonics", "irreps_so3_harmonics"):
        _require(type(opt) is int and 1 <= opt <= 5, "irreps_harmonics needs lmax from 1 to 5")
        parity = 1 if kind == "irreps_so3_harmonics" else -1
        return [_packed("edge", o3.Irreps.spherical_harmonics(opt, p=parity))], opt
    domain = args[0].domain
    _require(all(p.domain == domain for p in args), f"{kind} needs operands on the same domain")
    left = _layout(args[0])
    if kind in ("irreps_affine", "irreps_conditioned"):
        if isinstance(opt, str):
            opt = {"out": opt}
        _require(
            isinstance(opt, dict)
            and "out" in opt
            and set(opt) <= {"out", "bias", "init", "allow_missing"}
            and type(opt.get("bias", True)) is bool
            and type(opt.get("allow_missing", False)) is bool
            and opt.get("init", "normal") in ("normal", "small_uniform"),
            f"{kind} needs an output layout, optional boolean bias and allow_missing, and normal or small_uniform init",
        )
        target = _target(opt["out"], channels).simplify()
        _check_projection(kind, left, target, opt)
        if kind == "irreps_conditioned":
            _require(args[1].irrep == "0e", "irreps_conditioned requires scalar attributes")
        return [_output(domain, target)], {**opt, "out": str(target)}
    if kind in ("irreps_layer_norm", "irreps_rms_norm"):
        _require(args[0].irrep == "0e" or args[0].irrep.startswith("irreps:"), f"{kind} needs flat features")
        if kind == "irreps_rms_norm" and opt is not None:
            _require(
                isinstance(opt, dict) and "balance" in opt and set(opt) <= {"balance", "centering", "eps"}
                and opt["balance"] in ("block", "channel") and type(opt.get("centering", False)) is bool
                and _positive(opt.get("eps", 1e-12)),
                "irreps_rms_norm needs block or channel balance, optional boolean centering and positive eps",
            )
            if opt.get("centering", False):
                # Both centered forms learn a shift on every scalar block.
                _require("0o" not in left, "centered irreps_rms_norm cannot shift odd scalars")
            if opt["balance"] == "channel":
                one_irrep_per_degree(left)
            return [args[0]], opt
        return [args[0]], None
    if kind == "irreps_head_mul":
        weights, value = args
        _require(
            weights == Port("edge", "0e", weights.width)
            and value.irrep.startswith("irreps:")
            and all(mul % weights.width == 0 for mul, _ in _layout(value)),
            "irreps_head_mul needs scalar edge weights and heads dividing each irrep multiplicity",
        )
        return [value], None
    if kind == "irreps_pack":
        return [_packed(domain, left + _layout(args[1]))], None
    if kind == "irreps_unpack":
        _require(args[0].irrep.startswith("irreps:"), "irreps_unpack needs a packed direct sum")
        return [Port(domain, str(ir), mul) for mul, ir in left], str(left)
    if kind == "irreps_embed":
        target = _target(opt, channels).simplify()
        _require(embedding_pairs(left.simplify(), target), "irreps_embed has no matching terms")
        return [_packed(domain, target)], str(target)
    if kind == "irreps_symmetric":
        _require(
            isinstance(opt, dict)
            and set(opt) == {"out", "correlation"}
            and type(opt["correlation"]) is int
            and 1 <= opt["correlation"] <= 4,
            "irreps_symmetric needs out and integer correlation from 1 to 4",
        )
        _require(args[1].irrep == "0e", "irreps_symmetric needs scalar conditioning features")
        # The shared U matrices act on one channel at a time. Each order
        # contributes to the result, including the linear (order one) term.
        width = left.count("0e")
        _require(
            width > 0 and all(mul == width for mul, _ in left),
            "irreps_symmetric needs scalars (0e) and a common multiplicity across degrees",
        )
        target = _target(opt["out"], channels).simplify()
        _require(
            all(mul == width and ir in left for mul, ir in target),
            f"irreps_symmetric outputs must select input types with multiplicity {width}",
        )
        return [_packed(domain, target)], {**opt, "out": str(target)}
    if kind == "irreps_bilinear_split":
        _require(
            isinstance(opt, dict)
            and "out" in opt
            and set(opt) <= {"out", "copy_major"}
            and opt.get("copy_major", True) is True,
            "irreps_bilinear_split needs an output layout and requires copy_major: true if specified",
        )
        target = _target(opt["out"], channels).simplify()
        scalar, higher = target[0], target[1:]
        _require(
            scalar.ir == o3.Irrep("0e") and higher and all(ir.l for _, ir in higher),
            "irreps_bilinear_split needs leading 0e scalars followed by higher degrees",
        )
        gates = left[0].mul - scalar.mul
        _require(
            left[0].ir == scalar.ir and gates > 0 and left[1:] == (higher + higher).simplify(),
            "irreps_bilinear_split needs extra 0e weights and two copies of the higher degrees",
        )
        return [
            Port(domain, "0e", scalar.mul),
            Port(domain, "0e", gates),
            _packed(domain, higher),
            _packed(domain, target),
        ], {**opt, "out": str(target)}
    if kind == "irreps_channelwise":
        _require(
            isinstance(opt, dict)
            and {"out", "mode"} <= set(opt) <= {"out", "mode", "min_dim", "merge"}
            and type(opt.get("merge", True)) is bool
            and opt["mode"] in ("uvu", "uuu")
            and ("min_dim" not in opt or (opt["mode"] == "uuu" and type(opt["min_dim"]) is bool)),
            "irreps_channelwise needs an output layout and mode uvu or uuu (optional boolean min_dim for uuu)",
        )
        target = _target(opt["out"], channels).simplify()
        right = _layout(args[1])
        paths, result = _channelwise_paths(left, right, target, opt)
        # uvu uses a weight matrix per path, uuu one diagonal per path.
        count = sum(left[i].mul * (right[j].mul if mode == "uvu" else 1) for i, j, _, mode, _ in paths)
        _require(args[2] == Port(domain, "0e", count), f"{kind} needs {count} scalar weights")
        return [_packed(domain, result)], {**opt, "out": str(target)}
    if kind in ("irreps_tp", "irreps_depthwise", "irreps_depthwise_shared", "irreps_square", "irreps_uuu"):
        options = {}
        if kind == "irreps_tp" and isinstance(opt, dict):
            _require(opt.get("order", "output") in ("input", "output"),
                     "irreps_tp expects input or output order for its radial weights")
            _require(
                "out" in opt and set(opt) <= {"out", "merge", "order", "l1l2", "paths"}
                and type(opt.get("merge", True)) is bool
                and ("paths" not in opt or not {"order", "l1l2"}.intersection(opt)),
                "irreps_tp needs out types, optional boolean merge and either explicit paths or order/l1l2",
            )
            options, opt = opt, opt["out"]
        elif kind in ("irreps_uuu", "irreps_square") and isinstance(opt, dict):
            _require(
                "out" in opt and set(opt) <= {"out", "width", "l1l2"},
                f"{kind} needs out types and optional width or l1l2",
            )
            options, opt = opt, opt["out"]
            if "width" in options:
                options = {**options, "width": _width(options["width"], channels)}
        if "l1l2" in options:
            _require(options["l1l2"] in ("<", "<=", ">", ">=", "==", "!="), f"{kind} needs a valid l1l2 comparison")
        _require(
            isinstance(opt, list)
            and opt
            and all(isinstance(t, str) and re.fullmatch("[0-4][eo]", t) for t in opt)
            and ("paths" in options or len(set(opt)) == len(opt)),
            f"{kind} needs a list of distinct output types unless paths are explicit",
        )
        target = o3.Irreps([(1, ir) for ir in opt])
        if kind in ("irreps_square", "irreps_uuu"):
            square = kind == "irreps_square"
            left = _uuu_layout(left, options.get("width"))
            right = left if square else _uuu_layout(_layout(args[1]), options.get("width"))
            paths, mid = generate_paths(
                target, left, right, e3nn_mode="uuu", identical_inputs=square, l1l2=options.get("l1l2")
            )
            _require(all(ir in mid for _, ir in target), f"{kind} requests an unreachable term")
            _require(
                all(left[i].mul == right[j].mul for i, j, *_ in paths),
                f"{kind} needs matching path multiplicities",
            )
            return [_packed(domain, mid)], {**options, "out": str(target)} if options else str(target)
        right = _layout(args[1])
        if kind == "irreps_tp":
            mid, paths = _tp_paths(left, right, target, options)
        else:
            mid, paths = depthwise_paths(left, right, target)
        _require(all(ir in mid for _, ir in target), f"{kind} requests an unreachable type")
        # Each uvu path preserves the left multiplicity and contracts over
        # the right one with a separate weight per pair of channels.
        count = sum(left[i].mul * right[j].mul for i, j, *_ in paths)
        if kind != "irreps_depthwise_shared":
            _require(args[2] == Port(domain, "0e", count), f"{kind} needs {count} scalar weights")
        # A path-specific projection may have a different initialization
        # from one over merged multiplicities. Preserve this choice.
        merge = kind == "irreps_tp" and options.get("merge", True)
        result = _packed(domain, mid) if merge else Port(domain, "irreps:" + str(mid), mid.dim)
        return [result], {**options, "out": str(target)} if options else str(target)
    if kind in ("irreps_linear_rs", "irreps_fc_rs"):
        if isinstance(opt, str):
            opt = {"out": opt}
        _require(
            isinstance(opt, dict)
            and "out" in opt
            and set(opt) <= {"out", "bias", "merge"}
            and type(opt.get("bias", True)) is bool
            and type(opt.get("merge", True)) is bool,
            f"{kind} needs an output layout and optional boolean bias and merge",
        )
        target = _target(opt["out"], channels).simplify()
        right = _layout(args[1]) if kind == "irreps_fc_rs" else o3.Irreps("1x0e")
        _require(
            any(ir in target for _, a in left for _, b in right for ir in a * b),
            f"{kind} has no tensor-product paths",
        )
        return [_output(domain, target)], {**opt, "out": str(target)}
    if kind == "irreps_linear":
        if isinstance(opt, str):
            opt = {"out": opt}
        _require(
            isinstance(opt, dict) and "out" in opt and set(opt) <= {"out", "allow_missing", "bias"}
            and type(opt.get("allow_missing", False)) is bool and type(opt.get("bias", False)) is bool,
            "irreps_linear requires out and optional boolean allow_missing and bias",
        )
        target = _target(opt["out"], channels)
        _check_projection(kind, left, target, opt)
        options = {"out": str(target), "bias": True} if opt.get("bias", False) else str(target)
        return [_packed(domain, target)], options
    if kind == "irreps_gate" and isinstance(opt, dict):
        # Keep the direct sum in e3nn order between two convolutions. The
        # original string form continues to expose each parity separately.
        _require("out" in opt and set(opt) <= {"out", "mode", "even", "odd", "gate"}
                 and opt.get("mode", "gate") in ("gate", "norm"),
                 "irreps_gate requires a packed output and a gate or norm activation")
        target = _target(opt["out"], channels)
        norm = opt.get("mode") == "norm"
        _require(not norm or not ({"odd", "gate"} & opt.keys()), "norm accepts only an even activation")
        for key in ("even", "gate"):
            if key in opt:
                _require(isinstance(opt[key], str), "expected an activation name")
                try:
                    resolve_scalar_activation(opt[key])
                except (ValueError, KeyError) as error:
                    raise ValueError(f"unknown {key} activation {opt[key]!r}") from error
        _require(opt.get("odd", "tanh") == "tanh", "odd scalars require a parity-preserving activation")
        if norm:
            expected = target
        else:
            scalars, gates, tensors = _gate_parts(target)
            expected = (scalars + gates + tensors).sort().irreps.simplify()
        _require(left == expected, f"irreps_gate needs input {expected}, got {left}")
        return [_packed(domain, target)], {**opt, "out": str(target)}
    if kind == "irreps_fc":
        # The implicit full product also permits structurally zero skip
        # terms. An explicit list declares every receiving slot.
        options = opt if isinstance(opt, dict) else {"out": opt}
        _require("out" in options and set(options) <= {"out", "paths"}, "irreps_fc needs out and optional paths")
        right, target = _layout(args[1]), _target(options["out"], channels)
        paths = _fc_paths(left, right, target, options)
        _require(paths, "irreps_fc has no tensor-product paths")
        if len(args) == 3:
            count = sum(left[i].mul * right[j].mul * target[k].mul for i, j, k in paths)
            _require(args[2] == Port(domain, "0e", count), f"irreps_fc needs {count} scalar weights")
        literal = {**options, "out": str(target)} if "paths" in options else str(target)
        return [_packed(domain, target)], literal
    if kind == "irreps_sigmoid_gate" and isinstance(opt, dict):
        _require(
            set(opt) == {"out", "scalar"} and opt["scalar"] in ("silu", "sigmoid"),
            "irreps_sigmoid_gate needs out and scalar silu or sigmoid",
        )
        target = _target(opt["out"], channels)
    else:
        target = _target(opt, channels)
    if kind == "irreps_sigmoid_gate":
        scalars, gates, tensors = irreps2gate(target)
        _require(
            scalars and tensors and scalars + tensors == target,
            "irreps_sigmoid_gate needs leading 0e scalars and gated terms",
        )
        expected = (scalars + gates + tensors).simplify()
        _require(left == expected, f"irreps_sigmoid_gate needs input {expected}, got {left}")
        return [_packed(domain, target)], {**opt, "out": str(target)} if isinstance(opt, dict) else str(target)
    if kind == "irreps_gate":
        scalars, gates, tensors = _gate_parts(target)
        expected = (scalars + gates + tensors).sort().irreps.simplify()
        _require(left == expected, f"irreps_gate needs input {expected}, got {left}")
        return [Port(domain, str(ir), mul) for mul, ir in target], str(target)
    raise AssertionError(kind)


class _SymmetricProduct(torch.nn.Module):
    """Group a flat direct sum by channel before the shared U-matrix contraction."""

    def __init__(self, left, target, correlation, attributes):
        super().__init__()
        from ..equivariant.body_order import SymmetricContraction
        from ..equivariant.e3nn import reshape_irreps

        self.reshape = reshape_irreps(left)
        self.product = SymmetricContraction(left, target, correlation, num_elements=attributes)

    def forward(self, features, attributes, species=None):
        return self.product(self.reshape(features), attributes, species)


def _gate(target, options=None):
    options = options or {}
    even = resolve_scalar_activation(options.get("even", "silu"))
    if options.get("mode") == "norm":
        return NormActivation(target, even, normalize=True, epsilon=1e-8, bias=False)
    scalars, gates, tensors = _gate_parts(target)
    gate = resolve_scalar_activation(options.get("gate", "silu"))
    return Gate(
        scalars,
        [even if ir.p == 1 else torch.tanh for _, ir in scalars],
        gates,
        [gate] * len(gates),
        tensors,
    )


def _weighted_sum(weights, values, widths, receiver, size, active=None):
    """Pack by head once so the existing COO kernel handles the whole direct sum."""
    heads = weights.shape[1]
    terms = values.split([heads * w for w in widths], -1)
    active = active or (True,) * len(widths)
    kept = [width for width, live in zip(widths, active) if live]
    parts = [x.unflatten(-1, (heads, width)) for x, width, live in zip(terms, widths, active) if live]
    packed = torch.cat(parts, -1).flatten(1)
    pooled = attention.weighted_sum(weights, packed, receiver, size)
    by_head = pooled.unflatten(-1, (heads, sum(kept)))
    results = iter(by_head.split(kept, -1))
    # Restore the declared node layout for all downstream consumers.
    return torch.cat(
        [
            next(results).flatten(1) if live else pooled.new_zeros((size, heads * width))
            for width, live in zip(widths, active)
        ],
        -1,
    )


def _head_mul(weights, values, widths):
    parts = values.split([weights.shape[1] * width for width in widths], -1)
    return torch.cat([attention.head_mul(weights, part) for part in parts], -1)


def _unpack(graph, result, target):
    if len(target) == 1 and target[0].ir.l == 0:
        return result
    parts = graph.call_function(torch.split, (result, [term.dim for term in target], -1))
    outputs = []
    for index, (width, ir) in enumerate(target):
        part = graph.call_function(operator.getitem, (parts, index))
        if ir.l:
            part = graph.call_method("unflatten", (part, -1, (width, ir.dim)))
            part = graph.call_method("transpose", (part, -1, -2))
        outputs.append(part)
    return outputs[0] if len(outputs) == 1 else tuple(outputs)


def _flatten(graph, x, port):
    """Use flat e3nn order for a packed port or one magnetic term."""
    if port.irrep.startswith("irreps:") or not port.degree:
        return x
    transposed = graph.call_method("transpose", (x, -1, -2))
    return graph.call_method("flatten", (transposed, -2))


def emit(graph, module, op, inputs, args, receiver, size):
    """Emit one generated kernel per learned map, keeping gather and sum explicit."""

    kind = op.kind
    values = tuple(_flatten(graph, x, p) for x, p in zip(inputs, args))
    if kind == "irreps_pack":
        return graph.call_function(torch.cat, (values, -1))
    if kind in ("irreps_head_mul", "irreps_weighted_sum"):
        widths = tuple(term.dim // args[0].width for term in _layout(args[1]))
        if kind == "irreps_head_mul":
            return graph.call_function(_head_mul, (*values, widths))
        return graph.call_function(_weighted_sum, (*values, widths, receiver, size, op.literal))
    left = _layout(args[0])
    if kind == "irreps_layer_norm":
        return module(lambda: EquivariantLayerNormV2(left), *values)
    if kind == "irreps_rms_norm":
        if op.literal is None:
            return module(lambda: EquivariantRMSNormSH(left), *values)
        norm = RMSLayerNorm if op.literal["balance"] == "block" else EqnormRMSNorm
        return module(
            lambda: norm(left, centering=op.literal.get("centering", False), eps=op.literal.get("eps", 1e-12)),
            *values,
        )
    target = o3.Irreps(op.literal["out"] if isinstance(op.literal, dict) else op.literal)
    if kind == "irreps_unpack":
        from ..equivariant.degree_blocks import pack_features

        value = values[0]
        if value.op == "call_function" and value.target is pack_features:
            blocks = value.args[0]
            parts = []
            for degree in range(len(target)):
                item = graph.call_function(operator.getitem, (blocks, degree))
                if degree:
                    parts.append(graph.call_method("transpose", (item, 1, 2)))
                else:
                    parts.append(graph.call_method("squeeze", (item, -1)))
            return tuple(parts)
        return _unpack(graph, value, target)
    if kind == "irreps_embed":
        # A scalar residual may only need a type change to a packed slot.
        if left == target:
            return values[0]
        return module(lambda: IrrepsEmbed(left, target), *values)
    if kind in ("irreps_symmetric", "irreps_symmetric_indexed"):
        # The indexed rewrite supplies labels as an additional fixed input.
        return module(lambda: _SymmetricProduct(left, target, op.literal["correlation"], args[1].width), *inputs)
    if kind == "irreps_bilinear_split":
        scalar, higher = target[0].mul, target[1:]
        sizes = (left[0].mul - scalar, scalar, 2 * higher.dim)
        parts = graph.call_function(torch.split, (values[0], sizes, -1))
        gate, act, rest = (graph.call_function(operator.getitem, (parts, k)) for k in range(3))
        layout = tuple((mul, ir.dim) for mul, ir in higher)
        factors = graph.call_function(bilinear_factors, (rest, scalar, layout, True))
        a, b = (graph.call_function(operator.getitem, (factors, k)) for k in range(2))
        return act, gate, a, b
    # The same lowering also serves standalone recipes outside build_model.
    with traceable_e3nn_kernels():
        if kind in ("irreps_affine", "irreps_conditioned"):

            def affine():
                bias = op.literal.get("bias", True)
                layer = (
                    ElementIrrepsLinear(left, target, num_elements=args[1].width, bias=bias)
                    if kind == "irreps_conditioned"
                    else IrrepsLinear(left, target, bias=bias)
                )
                if op.literal.get("init") == "small_uniform":
                    torch.nn.init.uniform_(layer.weight, -0.001, 0.001)
                return layer

            return module(affine, *values)
        if kind in ("irreps_square", "irreps_uuu"):
            options = op.literal if isinstance(op.literal, dict) else {}
            square = kind == "irreps_square"
            a = _uuu_layout(left, options.get("width"))
            b = a if square else _uuu_layout(_layout(args[1]), options.get("width"))
            return module(
                lambda: UUUTensorProduct(a, b, target, identical_inputs=square, l1l2=options.get("l1l2")),
                values[0], values[0] if square else values[1],
            )
        if kind in ("irreps_linear_rs", "irreps_fc_rs"):
            bias = op.literal.get("bias", True)
            operands = [_layout(p) for p in args]
            if op.literal.get("merge", True):
                operands = [layout.simplify() for layout in operands]
            factory = LinearRS if kind == "irreps_linear_rs" else FullyConnectedTensorProductRescale
            return module(lambda: factory(*operands, target, bias=bias), *values)
        if kind in ("irreps_depthwise", "irreps_depthwise_shared"):
            right = _layout(args[1])
            return module(
                lambda: depthwise_tensor_product(
                    left, right, target, internal_weights=kind == "irreps_depthwise_shared"
                ),
                *values,
            )
        if kind == "irreps_sigmoid_gate":
            scalars, gates, tensors = irreps2gate(target)
            sigmoid = isinstance(op.literal, dict) and op.literal["scalar"] == "sigmoid"
            act = torch.nn.Sigmoid if sigmoid else torch.nn.SiLU
            return module(
                lambda: SigmoidGate(scalars, [act()], gates, [torch.sigmoid] * len(gates), tensors), *values
            )
        if kind == "irreps_linear":
            bias = isinstance(op.literal, dict) and op.literal.get("bias", False)
            return module(lambda: o3.Linear(left, target, biases=bias), *values)
        if kind == "irreps_fc":
            right = _layout(args[1])
            options = op.literal if isinstance(op.literal, dict) else {}
            if len(args) == 2 and not options:
                return module(lambda: o3.FullyConnectedTensorProduct(left, right, target), *values)
            instructions = [(*path, "uvw", True) for path in _fc_paths(left, right, target, options)]
            factory = external_tensor_product if len(args) == 3 else o3.TensorProduct
            return module(lambda: factory(left, right, target, instructions), *values)
        if kind in ("irreps_tp", "irreps_channelwise"):
            right = _layout(args[1])
            if kind == "irreps_channelwise":
                paths, mid = _channelwise_paths(left, right, target, op.literal)
            else:
                options = op.literal if isinstance(op.literal, dict) else {}
                mid, paths = _tp_paths(left, right, target, options)
            return module(lambda: external_tensor_product(left, right, mid, paths), *values)
        if kind != "irreps_gate":
            raise AssertionError(kind)
        if isinstance(op.literal, dict):
            return module(lambda: _gate(target, op.literal), *values)
        result = module(lambda: _gate(target), *values)
    return _unpack(graph, result, target)
