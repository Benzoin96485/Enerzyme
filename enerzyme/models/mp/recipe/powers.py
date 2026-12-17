"""Ordered Cartesian powers, shell-shared channel maps and invariant norms."""

from dataclasses import replace
from math import comb, isfinite

import torch
from torch import nn

from ..basis.cartesian import CartesianAngularBasis, cartesian_powers, multi_indices
from ..equivariant.body_order import multinomial
from ..nn.activation import get_activation_fn
from ..nn.tempered import tempered_activation
from ..ops.powers import packed_power_density, power_density, project_power
from .ir import Port, _name, _require, _width


PLAIN = {"power_norm": 1}
LITERAL = {"cartesian_powers": 2, "power_filter": 1, "power_mix": 2, "tempered": 1}


def _widths(port):
    layout, degree = port.irrep.split(":")
    return tuple(comb(d + 2, 2) if layout == "symmetric" else 3**d for d in range(int(degree) + 1))


def activation_params(params, width):
    _require(
        isinstance(params, dict)
        and set(params) <= {"initial_alpha", "initial_beta", "dim_feature", "learnable"}
        and type(params.get("dim_feature", 1)) is int
        and params.get("dim_feature", 1) in (1, width)
        and type(params.get("learnable", False)) is bool
        and all(type(v) in (int, float) and isfinite(v) for k, v in params.items()
                if k in ("initial_alpha", "initial_beta")),
        "tempered needs scalar features and shared or channel-wise activation parameters",
    )
    return {k: float(v) if k in ("initial_alpha", "initial_beta") else v for k, v in params.items()}


def infer(kind, args, opt, channels):
    a = args[0]
    if kind == "tempered":
        if isinstance(opt, dict) and set(opt) == {"share"}:
            _require(a.irrep == "0e" and _name(opt["share"]), "tempered needs a shared activation name")
            return [a], opt
        if isinstance(opt, dict) and set(opt) == {"kind", "params"}:
            _require(
                a.irrep == "0e" and opt["kind"] in ("relu_like", "tanh_like", "swish", "shifted_softplus"),
                "tempered needs scalar features and shared or channel-wise activation parameters",
            )
            return [a], dict(kind=opt["kind"], params=activation_params(opt["params"], a.width))
        _require(
            a.irrep == "0e"
            and isinstance(opt, dict)
            and set(opt) == {"kind", "fan"}
            and opt["kind"] in ("relu_like", "tanh_like", "swish")
            and type(opt["fan"]) is int
            and opt["fan"] > 0,
            "tempered needs scalar features, an activation kind and a positive integer fan",
        )
        return [a], opt
    if kind == "cartesian_powers":
        _require(
            a == Port("edge", "1o", 1) and args[1] == Port("edge", "0e", 1) and type(opt) is int and 0 <= opt <= 6,
            "cartesian_powers needs a polar edge vector, scalar edge weight and degree 0..6",
        )
        return [Port("edge", f"powers:{opt}", 1, (3 ** (opt + 1) - 1) // 2)], opt
    _require(a.domain == "node" and a.irrep.startswith("powers:"), f"{kind} needs node Cartesian powers")
    degree = int(a.irrep.split(":")[1])
    if kind == "power_filter":
        _require(
            isinstance(opt, dict)
            and set(opt) == {"width", "count"}
            and type(opt["count"]) is int
            and opt["count"] > 0,
            "power_filter needs width and a positive matrix count",
        )
        width = _width(opt["width"], channels)
        count = opt["count"]
        port = Port("parameter", f"power_filter:{degree}:{a.width}:{count}", width, count * (degree + 1) * a.width)
        return [port], (count, degree + 1, a.width, width)
    if kind == "power_mix":
        bank = args[1]
        _require(
            bank.domain == "parameter" and bank.irrep.startswith(f"power_filter:{degree}:{a.width}:"),
            "power_mix needs a bank matching degree and channel width",
        )
        _require(type(opt) is int and 0 <= opt < int(bank.irrep.split(":")[-1]), "invalid power_mix slot")
        return [replace(a, width=bank.width)], opt
    if kind == "power_norm":
        return [Port("node", "0e", a.width)], None
    raise AssertionError(kind)


class _Powers(nn.Module):
    def __init__(self, degree):
        super().__init__()
        self.degree = degree
        counts = [multinomial(*powers) for powers in multi_indices(degree)]
        self.register_buffer("counts", torch.tensor(counts), persistent=False)
        # Reuse the same monomials as the Cartesian density basis without
        # adding any learned parameters to the replay graph.
        self.register_buffer("powers", CartesianAngularBasis(degree).powers, persistent=False)

    def forward(self, vector, weight, symmetric=False):
        from ..basis.cartesian import cartesian_monomials

        v = vector.squeeze(-1)
        if symmetric:
            basis = cartesian_monomials(v, self.powers, self.degree)
            return (weight * basis * self.counts.to(v).sqrt()).unsqueeze(-1)
        parts = cartesian_powers(v, self.degree, weight)
        return torch.cat([p.reshape(v.shape[0], 3**d) for d, p in parts.items()], dim=1).unsqueeze(-1)


class _PowerFilter(nn.Module):
    def __init__(self, count, degrees, width, output):
        super().__init__()
        base = nn.init.xavier_uniform_(torch.empty(width, output))
        self.weight = nn.Parameter(base.repeat(count, degrees, 1, 1))

    def forward(self):
        return self.weight


def _mix(x, bank, slot, widths, receiver, reduce):
    shell = None
    if isinstance(bank, tuple):
        # A native embedding may already have packed the permutation-
        # equivalent Cartesian powers and carries its shell map with it.
        bank, shell = bank
    # With no contributing edges, retain an independent zero rather than
    # turning unused parameters into zero gradients in force training.
    if not receiver.numel():
        shape = () if reduce else (x.shape[1],)
        return x.new_zeros((x.shape[0], *shape, bank.shape[-1]))
    weight = bank[slot]
    if reduce:
        if shell is not None:
            return packed_power_density(x, weight, shell)
        return power_density(x, weight, widths)
    if shell is not None:
        widths = tuple(comb(d + 2, 2) for d in range(len(widths)))
    return torch.cat([project_power(p, weight[d]) for d, p in enumerate(x.split(widths, 1))], dim=1)


def emit(graph, module, op, inputs, args, receiver):
    kind, opt = op.kind, op.literal
    if kind == "tempered":
        if "params" in opt:
            return module(lambda: get_activation_fn(opt["kind"], opt["params"]), *inputs, name=opt.get("share"))
        return module(lambda: tempered_activation(opt["kind"], args[0].width, opt["fan"]), *inputs, name=opt.get("share"))
    if kind in ("cartesian_powers", "symmetric_powers"):
        return module(lambda: _Powers(opt), *inputs, kind == "symmetric_powers")
    if kind == "power_filter":
        return module(lambda: _PowerFilter(*opt))
    if kind in ("power_mix", "power_density"):
        return graph.call_function(_mix, (*inputs, opt, _widths(args[0]), receiver, kind == "power_density"))
    if kind == "power_norm":
        squared = graph.call_method("square", inputs)
        return graph.call_method("sum", (squared, 1))
    raise AssertionError(kind)
