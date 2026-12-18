"""Signed SO(2) projections, order products and rotary attention scores."""

import math
import operator

import torch
from torch import nn

from .ir import Port, _positive, _require, _width

PLAIN = {"tanh": 1, "mish": 1, "so2_modulate": 2}
LITERAL = {
    "so2_uv": 1,
    "so2_gate": 2,
    "so2_product": 3,
    "scaled_activation": 1,
    "rotary_dot": 3,
    "bounded_scale": 1,
}


def _uniform_size(sphere):
    # Every signed order, including zero, carries lmax + 1 rows.
    return (2 * sphere.mmax + 1) * (sphere.lmax + 1)


def _gate_rows(sphere, uniform, include_zero):
    size = _uniform_size(sphere) if uniform else sphere.local_size
    rows = sphere.lmax + 1
    return (size - rows) // 2 + (rows if include_zero else 0)


def _uv(args, opt, channels, sphere):
    a = args[0]
    _require(
        isinstance(opt, dict)
        and set(opt) <= {"width", "layout", "weight_type", "gates"}
        and opt.get("layout") in ("uniform", "local")
        and opt.get("weight_type") in ("w1", "w1_w1", "w1_w2"),
        "so2_uv needs a width, local or uniform layout and w1, w1_w1 or w1_w2 weights",
    )
    width = _width(opt.get("width"), channels)
    uniform = opt["layout"] == "uniform"
    irrep = "local_uniform" if uniform else "local"
    output = [Port("edge", irrep, width, _uniform_size(sphere) if uniform else sphere.local_size)]
    extra = 0
    if "gates" in opt:
        _require(opt["gates"] in ("positive", "all"), "so2_uv gates must cover positive or all orders")
        extra = _gate_rows(sphere, uniform, opt["gates"] == "all")
        _require(extra > 0, "positive-order gates require mmax > 0")
        output.append(Port("edge", "0e", extra * width))
    return output, dict(
        incoming=a.width,
        outgoing=width,
        uniform_in=a.irrep == "local_uniform",
        uniform_out=uniform,
        weight_type=opt["weight_type"],
        extra=extra,
    )


def infer(kind, args, opt, channels, sphere):
    a = args[0]
    if kind in ("tanh", "mish", "scaled_activation"):
        # With only m=0, each edge-frame coefficient is an SO(2) scalar.
        local_scalars = (
            kind == "scaled_activation" and sphere is not None and sphere.mmax == 0
            and a.domain == "edge" and a.irrep in ("local", "local_uniform")
        )
        _require(a.irrep == "0e" or local_scalars, f"{kind} needs scalar features")
        if kind == "scaled_activation":
            _require(opt in ("silu", "sigmoid"), "scaled_activation needs silu or sigmoid")
        return [a], opt
    if kind == "bounded_scale":
        _require(
            a.irrep == "0e"
            and isinstance(opt, dict)
            and set(opt) == {"lower", "upper", "initial"}
            and all(_positive(v) for v in opt.values())
            and opt["lower"] < opt["initial"] < opt["upper"],
            "bounded_scale needs scalar features and 0 < lower < initial < upper",
        )
        return [a], dict(width=a.width, **opt)
    _require(sphere is not None, f"{kind} requires sphere")
    _require(a.domain == "edge" and a.irrep in ("local", "local_uniform"), f"{kind} needs edge-local orders")
    uniform = a.irrep == "local_uniform"
    if kind == "so2_uv":
        return _uv(args, opt, channels, sphere)
    if kind == "so2_modulate":
        rows = _gate_rows(sphere, False, True)
        _require(
            not uniform and args[1] == Port("edge", "0e", rows * a.width),
            f"so2_modulate needs local coefficients and {rows * a.width} radial weights",
        )
        return [a], a.width
    if kind == "so2_gate":
        gates = args[1]
        gate_m0 = gates.width == _gate_rows(sphere, uniform, True) * a.width
        _require(
            gates == Port("edge", "0e", _gate_rows(sphere, uniform, gate_m0) * a.width)
            and isinstance(opt, dict)
            and set(opt) == {"scalar", "tensor"}
            and all(act in ("silu", "sigmoid") for act in opt.values()),
            "so2_gate needs scalar gates for positive or all orders and scaled silu or sigmoid activations",
        )
        return [a], dict(width=a.width, uniform=uniform, gate_m0=gate_m0, **opt)
    if kind == "so2_product":
        from ..equivariant.so2.product import ComplexProductBasis

        _require(
            uniform
            and args[1] == a
            and isinstance(opt, dict)
            and set(opt) == {"m1m2"}
            and opt["m1m2"] in (">=", "all"),
            "so2_product needs two matching uniform layouts and m1m2 set to >= or all",
        )
        order = None if opt["m1m2"] == "all" else ">="
        count = ComplexProductBasis(sphere.mmax, sphere.lmax, a.width, m1m2=order).weight_numel
        _require(args[2] == Port("edge", "0e", count), f"so2_product needs {count} scalar coefficients")
        return [a], dict(width=a.width, order=order)
    if kind == "rotary_dot":
        phase = args[2]
        _require(
            not uniform
            and args[1] == a
            and phase == Port("edge", "0e", phase.width)
            and a.width % phase.width == 0,
            "rotary_dot needs matching local queries and keys and one angle per head dividing the channel width",
        )
        _require(
            isinstance(opt, dict)
            and set(opt) == {"normalization"}
            and opt["normalization"] in ("uniform", "local", "none"),
            "rotary_dot normalization must be uniform, local or none",
        )
        # Some value projections expand every order before weighting. The
        # attention scale follows that choice, independently of the Q/K rows.
        count = _uniform_size(sphere) if opt["normalization"] == "uniform" else sphere.local_size
        scale = 1 / math.sqrt(count * (a.width // phase.width)) if opt["normalization"] != "none" else None
        return [phase], dict(heads=phase.width, scale=scale)
    raise AssertionError(kind)


class _OrderModulation(nn.Module):
    """Reuse each weight on the two signed components of an order."""

    def __init__(self, sphere, width):
        super().__init__()
        from ..equivariant.so2.utils import so2_expand_index

        self.rows, index = so2_expand_index(sphere.mmax, sphere.lmax)
        self.width = width
        self.register_buffer("index", index, persistent=False)

    def forward(self, features, weights):
        weights = weights.unflatten(-1, (self.rows, self.width))
        return weights.index_select(1, self.index) * features


class _BoundedScale(nn.Module):
    def __init__(self, width, lower, upper, initial):
        super().__init__()
        self.lower = lower
        self.span = upper - lower
        logit = math.log((initial - lower) / (upper - initial))
        self.logit = nn.Parameter(torch.full((width,), logit))

    def forward(self, values):
        return values * (self.lower + self.span * self.logit.sigmoid())


def _projection(sphere, incoming, outgoing, uniform_in, uniform_out, weight_type, extra):
    from ..equivariant.so2.ops import uvSO2Linear

    def counts(uniform):
        return [sphere.lmax + 1 - (0 if uniform else m) for m in range(sphere.mmax + 1)]

    rows = counts(uniform_out)
    rows[0] += extra
    return uvSO2Linear(
        sphere.mmax,
        sphere.lmax,
        incoming,
        outgoing,
        num_components_in=counts(uniform_in),
        num_components_out=rows,
        weight_type=weight_type,
    )


def emit(graph, module, op, inputs, sphere):
    from ..nn.activation import get_scaled_activation

    kind, opt = op.kind, op.literal
    call = graph.call_function
    if kind == "tanh":
        return call(torch.tanh, inputs)
    if kind == "mish":
        return call(torch.nn.functional.mish, inputs)
    if kind == "scaled_activation":
        return module(lambda: get_scaled_activation(opt), *inputs)
    if kind == "bounded_scale":
        return module(lambda: _BoundedScale(**opt), *inputs)
    if kind == "so2_uv":
        projected = module(lambda: _projection(sphere, **opt), *inputs)
        if not opt["extra"]:
            return projected
        rows = opt["extra"]
        gates = call(operator.getitem, (projected, (slice(None), slice(rows))))
        local = call(operator.getitem, (projected, (slice(None), slice(rows, None))))
        return local, graph.call_method("flatten", (gates, 1))
    if kind == "so2_modulate":
        return module(lambda: _OrderModulation(sphere, opt), *inputs)
    if kind == "so2_gate":
        from ..equivariant.so2.gate import SO2Gate

        return module(
            lambda: SO2Gate(
                sphere.mmax,
                sphere.lmax,
                opt["width"],
                get_scaled_activation(opt["scalar"]),
                get_scaled_activation(opt["tensor"]),
                channel_wise=opt["uniform"],
                gate_m0=opt["gate_m0"],
            ),
            *inputs,
        )
    if kind == "so2_product":
        from ..equivariant.so2.product import ComplexProductBasis

        return module(
            lambda: ComplexProductBasis(sphere.mmax, sphere.lmax, opt["width"], m1m2=opt["order"]), *inputs
        )
    if kind == "rotary_dot":
        from ..equivariant.so2.rotary import rotary_score

        score = call(rotary_score, (*inputs, sphere.lmax, sphere.mmax, opt["heads"]))
        return score if opt["scale"] is None else call(operator.mul, (score, opt["scale"]))
    raise AssertionError(kind)
