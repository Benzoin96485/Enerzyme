"""Neighbor normalization, Cartesian densities, shell filters and invariant contractions."""

from dataclasses import replace
from math import comb, isfinite

from torch import nn

from ..basis.cartesian import CartesianAngularBasis
from ..equivariant.body_order import InvariantSymmetrizer, invariant_keys
from ..nn.norm import DensityNormalize
from ..nn.shell import ShellDecay, ShellFilter, ShellScale, angular_shells, decay_shells, mix_shells, scale_shells
from .ir import Port, _positive, _require, _width


PLAIN = {"channel_outer": 2, "density_product": 3, "shell_mix": 2, "shell_gate": 2}
LITERAL = {"cartesian_basis": 1, "shell_filter": 1, "shell_scale": 1, "shell_decay": 3, "density_invariants": 1,
           "density_normalize": 2}


def _density(domain, lmax, radial, channels):
    # Join the radial and angular axes so ordinary gathers, sums and channel
    # maps can operate on the same layout as other coefficient arrays.
    return Port(domain, f"density:{lmax}:{radial}", channels, radial * comb(lmax + 3, 3))


def _filter(lmax, radial, channels, width):
    return Port("parameter", f"shell_filter:{lmax}:{radial}:{channels}", width, (lmax + 1) * radial * channels)


def infer(kind, args, opt, channels, sphere):
    a = args[0]
    if kind == "density_normalize":
        _require(
            a.domain == "node" and (a.irrep == "0e" or a.irrep.startswith("irreps:"))
            and args[1] == Port("node", "0e", 1),
            "density_normalize needs scalar or packed atom features and one scalar per atom",
        )
        _require(
            isinstance(opt, dict) and set(opt) == {"alpha", "beta"}
            and all(type(value) in (float, int) and isfinite(value) for value in opt.values()),
            "density_normalize needs finite initial values for alpha and beta",
        )
        return [a], opt
    if kind == "channel_outer":
        b = args[1]
        _require(
            a.irrep == b.irrep == "0e" and a.domain == b.domain,
            "channel_outer needs two scalar arrays in the same domain",
        )
        return [replace(a, width=a.width * b.width)], None
    if kind == "cartesian_basis":
        _require(
            a == Port("edge", "1o", 1) and type(opt) is int and opt >= 0,
            "cartesian_basis needs a polar edge vector and nonnegative lmax",
        )
        return [Port("edge", f"monomials:{opt}", 1, comb(opt + 3, 3))], opt
    if kind == "density_product":
        angular, pair = args[1:]
        _require(
            a == Port("edge", "0e", a.width)
            and angular.domain == "edge"
            and angular.irrep.startswith("monomials:")
            and angular.width == 1
            and pair == Port("edge", "0e", pair.width),
            "density_product needs scalar radial channels, Cartesian monomials and scalar edge features",
        )
        lmax = int(angular.irrep.split(":")[1])
        return [_density("edge", lmax, a.width, pair.width)], None
    _require(
        a.domain in ("node", "edge") and a.irrep.startswith("density:"),
        f"{kind} needs a Cartesian density",
    )
    _, degree, count = a.irrep.split(":")
    lmax, radial = int(degree), int(count)
    if kind == "shell_filter":
        width = _width(opt, channels)
        return [_filter(lmax, radial, a.width, width)], (lmax, radial, width)
    if kind == "shell_mix":
        kernel = args[1]
        _require(
            kernel == _filter(lmax, radial, a.width, kernel.width),
            "shell_mix needs a filter with the same degree, radial count and channels",
        )
        return [_density(a.domain, lmax, kernel.width, a.width)], radial
    if kind == "shell_gate":
        _require(
            args[1] == Port(a.domain, "0e", (lmax + 1) * a.width),
            "shell_gate needs one scalar per degree and channel in the same domain",
        )
        return [a], (lmax, radial)
    if kind == "shell_scale":
        _require(type(opt) in (int, float) and isfinite(opt), "shell_scale needs a finite initial coefficient")
        return [a], (lmax, radial, float(opt))
    if kind == "shell_decay":
        _require(
            a.domain == "edge" and args[1] == args[2] == Port("edge", "0e", 1) and _positive(opt),
            "shell_decay needs edge densities, scalar distances and windows, and a positive length",
        )
        return [a], (lmax, radial, float(opt))
    if kind == "density_invariants":
        _require(type(opt) is int and 1 <= opt <= 4, "density_invariants needs body order in 1..4")
        width = len(invariant_keys(lmax, opt)) * radial * a.width
        return [Port(a.domain, "0e", width)], (lmax, radial, opt)
    raise AssertionError(kind)


def _outer(a, b):
    return (a.unsqueeze(-1) * b.unsqueeze(-2)).flatten(1)


def _density_product(radial, angular, pair):
    basis = radial[:, :, None, None] * angular[:, None, :, :]
    return (basis * pair[:, None, None, :]).flatten(1, 2)


def _mix(raw, bank, radial, receiver):
    weight, shells = bank
    if not receiver.numel():
        # No edge contributed to the density. Preserve absent gradients for
        # both the message branch and the shared shell weights.
        return raw.new_zeros(raw.shape[0], (raw.shape[1] // radial) * weight.shape[2], raw.shape[2])
    return mix_shells(raw.unflatten(1, (radial, -1)), weight, shells).flatten(1, 2)


def _gate(density, gates, shell, radial):
    scale = gates.unflatten(1, (-1, density.shape[-1])).index_select(1, shell)
    return (density.unflatten(1, (radial, -1)) * scale.unsqueeze(1)).flatten(1, 2)


class _ShellGate(nn.Module):
    def __init__(self, lmax, radial):
        super().__init__()
        self.radial = radial
        self.register_buffer("shell", CartesianAngularBasis(lmax).l_index, persistent=False)

    def forward(self, density, gates):
        return _gate(density, gates, self.shell, self.radial)

    def before_product(self, radial, angular, pair, gates):
        # Save the small [edge, degree, channel] factors for backward.
        # A single scatter still handles all angular degrees at once.
        scale = pair[:, None, :] * gates.unflatten(1, (-1, pair.shape[-1]))
        basis = radial[:, :, None, None] * angular[:, None, :, :]
        return (basis * scale.index_select(1, self.shell).unsqueeze(1)).flatten(1, 2)


def emit_bound(graph, native, op, inputs):
    """Use the preset's shared mixer, gate indices and per-shell parameters."""
    if op.kind == "shell_filter":
        return native(op.name)
    if op.kind == "shell_gate":
        return graph.call_function(_gate, (*inputs, native(op.name), op.literal[1]))
    if op.kind == "shell_mix":
        raw = graph.call_method("unflatten", (inputs[0], 1, (op.literal, -1)))
        result = graph.call_method("__call__", (inputs[1], raw))
    else:
        lmax, radial, _ = op.literal
        size = comb(lmax + 3, 3)
        density = graph.call_method("unflatten", (inputs[0], 1, (radial, size)))
        shell = graph.call_function(angular_shells, (native("shells"), size))
        if op.kind == "shell_scale":
            result = graph.call_function(scale_shells, (density, native(op.name), shell))
        elif op.kind == "shell_decay":
            result = graph.call_function(decay_shells, (density, *inputs[1:], native("inv_r0"), native(op.name), shell))
        else:
            raise AssertionError(op.kind)
    return graph.call_method("flatten", (result, 1, 2))


def emit(graph, module, op, inputs, args, sphere, n, i):
    kind, opt = op.kind, op.literal
    if kind == "density_normalize":
        return module(lambda: DensityNormalize(**opt), *inputs)
    if kind == "channel_outer":
        return graph.call_function(_outer, inputs)
    if kind == "cartesian_basis":
        unit = graph.call_method("squeeze", (*inputs, -1))
        basis = module(lambda: CartesianAngularBasis(opt), unit)
        return graph.call_method("unsqueeze", (basis, -1))
    if kind == "density_product":
        return graph.call_function(_density_product, inputs)
    if kind == "shell_filter":
        # The density operand fixes the filter layout at construction. Only
        # tensors pass to the consumer, including in a borrowed replay graph.
        lmax, radial, width = opt
        return module(lambda: ShellFilter(radial, width, args[0].width, CartesianAngularBasis(lmax).shells))
    if kind == "shell_mix":
        return graph.call_function(_mix, (*inputs, opt, i))
    if kind == "shell_gate":
        return module(lambda: _ShellGate(*opt), *inputs)
    if kind == "gated_density_product":
        gate = module(lambda: _ShellGate(*opt), attribute=True)
        return graph.call_method("before_product", (gate, *inputs))
    if kind in ("shell_scale", "shell_decay"):
        lmax, radial, init = opt
        factory = ShellScale if kind == "shell_scale" else ShellDecay
        density = graph.call_method("unflatten", (inputs[0], 1, (radial, comb(lmax + 3, 3))))
        result = module(lambda: factory(lmax, radial, args[0].width, init), density, *inputs[1:])
        return graph.call_method("flatten", (result, 1, 2))
    if kind == "density_invariants":
        lmax, radial, order = opt
        density = graph.call_method("unflatten", (*inputs, 1, (radial, -1)))
        invariants = module(lambda: InvariantSymmetrizer(lmax, order), density)
        return graph.call_method("flatten", (invariants, 1))
    raise AssertionError(kind)
