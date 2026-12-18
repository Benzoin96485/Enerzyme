"""Low-order Cartesian products and scalar gates for equivariant networks."""

import math
import operator

import torch
from torch import nn

from ..basis.envelope import smoothstep_window
from ..equivariant.cartesian import packed_l2_to_stf
from ..nn.element_experts import ElementMLP
from .ir import Port, _positive, _require, _width

PLAIN = {"stf_outer": 2, "stf_apply": 2, "stf_trace_cube": 1}
LITERAL = {"rsqrt_offset": 1, "switch_window": 1, "tanh_channel_scale": 1, "species_mlp": 1}


def infer(kind, args, opt, channels):
    a = args[0]
    _require(a.domain in ("node", "edge") or a.domain.startswith("edges:"), f"{kind} needs node or edge features")
    if kind in ("stf_outer", "stf_apply"):
        b = args[1]
        _require(a.irrep == "1o" and a.domain == b.domain, f"{kind} needs a polar vector in the same domain")
        _require(a.width == b.width or 1 in (a.width, b.width), f"{kind} needs compatible widths")
        width = max(a.width, b.width)
        if kind == "stf_outer":
            _require(b.irrep == "1o", "stf_outer needs two polar vectors")
            return [Port(a.domain, "stf:2", width, 5)], None
        _require(b.irrep == "stf:2", "stf_apply needs a rank-two STF tensor")
        return [Port(a.domain, "1o", width)], None
    if kind == "stf_trace_cube":
        _require(a.irrep == "stf:2", "stf_trace_cube needs a rank-two STF tensor")
        return [Port(a.domain, "0e", a.width)], None
    if kind == "rsqrt_offset":
        _require(a.irrep == "0e" and _positive(opt), "rsqrt_offset needs scalars and a positive offset")
        return [a], opt
    if kind == "switch_window":
        _require(
            a == Port("edge", "0e", 1)
            and isinstance(opt, dict)
            and opt.keys() == {"cutoff", "width", "order"}
            and _positive(opt["width"])
            and _positive(opt["cutoff"])
            and opt["width"] <= opt["cutoff"]
            and type(opt["order"]) is int
            and opt["order"] in (2, 3),
            "switch_window needs one edge distance, 0 < width <= cutoff and order 2 or 3",
        )
        return [a], opt
    if kind == "tanh_channel_scale":
        _require(
            a.irrep not in ("sphc", "frame", "index", "mask") and not a.irrep.startswith("irreps:"),
            "tanh_channel_scale requires one gain per feature channel",
        )
        _require(
            type(opt) in (int, float) and -1 < opt < 1, "tanh_channel_scale needs an initial gain in (-1, 1)"
        )
        return [a], opt
    if kind == "species_mlp":
        if len(args) == 2:
            cond = args[1]
            _require(cond == Port("node", "0e", cond.width) and isinstance(opt, dict) and "ops" not in opt,
                     "conditioned species_mlp requires node scalars and a tensor bank")
            output, bank = infer(kind, [a], opt, channels)
            return output, dict(bank, condition=cond.width)
        if isinstance(opt, dict) and "ops" in opt:
            from .experts import infer as infer_expert

            return infer_expert(a, opt, channels)
        if isinstance(opt, dict) and "atomic_numbers" in opt:
            numbers = opt["atomic_numbers"]
            _require(
                opt.keys() == {"atomic_numbers", "hidden", "width"}
                and a == Port("node", "0e", a.width)
                and isinstance(numbers, list) and numbers and all(type(z) is int and z > 0 for z in numbers)
                and len(set(numbers)) == len(numbers),
                "species_mlp bank needs node scalars and distinct positive atomic_numbers, hidden, width",
            )
            out = _width(opt["width"], channels)
            return [Port("node", "0e", out)], dict(
                atomic_numbers=numbers, inputs=a.width, hidden=_width(opt["hidden"], channels), outputs=out
            )
        _require(
            a.domain == "node"
            and a.irrep == "0e"
            and isinstance(opt, dict)
            and opt.keys() == {"max_Za", "hidden", "width"}
            and type(opt["max_Za"]) is int
            and opt["max_Za"] > 0,
            "species_mlp needs node scalars and max_Za, hidden, width",
        )
        out = _width(opt["width"], channels)
        return [Port("node", "0e", out)], dict(
            count=opt["max_Za"], inputs=a.width, hidden=_width(opt["hidden"], channels), outputs=out
        )
    raise AssertionError(kind)


class _SpeciesBank(ElementMLP):
    """Map the prepared atomic numbers to rows of a compact, ordered bank."""

    def __init__(self, atomic_numbers, **kwargs):
        super().__init__(len(atomic_numbers), **kwargs)
        self.rows = {str(number): row for row, number in enumerate(atomic_numbers)}

    def forward(self, x, routing, condition=None):
        keys, groups = routing
        # The partition already lives outside the coordinate derivative.
        # Use its static keys so unknown species cannot alias the last row.
        for key in keys:
            if key not in self.rows:
                raise ValueError(f"atomic number {key} has no network in species_mlp")
        ids = groups.species.new_tensor([self.rows[key] for key in keys])
        return super().forward(x, groups._replace(species=ids), condition)


class _STFProduct(nn.Module):
    """Use orthonormal packed Cartesian coordinates throughout, including the adjoint."""

    def __init__(self, kind, shared):
        super().__init__()
        self.kind = kind
        self.shared = shared
        self.register_buffer("basis", packed_l2_to_stf(torch.eye(5, dtype=torch.float64)), persistent=False)

    def forward(self, x, y=None):
        return product(self.basis, self.kind, self.shared, x, y)


def product(basis, kind, shared, x, y=None):
    """Evaluate one contraction with a standalone or borrowed Cartesian basis."""
    basis = basis.to(x)
    if kind == "stf_trace_cube":
        matrix = (x.transpose(1, 2) @ basis.flatten(1)).unflatten(-1, (3, 3))
        # tr(T^3) = 3 det(T), evaluated without an inverse even at singular T.
        a, b, c = matrix.unbind(-2)
        return 3 * (a * torch.linalg.cross(b, c)).sum(-1)
    if shared:
        # One direction per edge. Avoid materializing an expanded [E,5,3,C].
        projection = (x.squeeze(-1) @ basis.reshape(15, 3).T).reshape(-1, 5, 3)
        if kind == "stf_apply":
            projection = projection.transpose(1, 2)
        return torch.bmm(projection, y)
    projection = torch.einsum("kij,njc->nkic", basis, x)
    if kind == "stf_apply":
        return (projection * y[:, :, None]).sum(1)
    return (projection * y[:, None]).sum(2)


class _BoundedScale(nn.Module):
    def __init__(self, width, gain):
        super().__init__()
        self.weight = nn.Parameter(torch.full((width,), math.atanh(gain)))

    def forward(self, x):
        return self.weight.tanh() * x


def emit(graph, module, op, inputs, args):
    kind, opt = op.kind, op.literal
    if kind in PLAIN:
        return module(lambda: _STFProduct(kind, args[0].width == 1), *inputs)
    if kind == "switch_window":
        return graph.call_function(
            smoothstep_window, (*inputs, opt["cutoff"], opt["width"], opt["order"] == 3)
        )
    if kind == "rsqrt_offset":
        shifted = graph.call_function(operator.add, (*inputs, opt))
        return graph.call_function(torch.rsqrt, (shifted,))
    if kind == "tanh_channel_scale":
        return module(lambda: _BoundedScale(args[0].width, opt), *inputs)
    if kind == "species_mlp":
        if "ops" in opt:
            from .experts import Experts

            return module(lambda: Experts(opt), *inputs)
        factory = _SpeciesBank if "atomic_numbers" in opt else ElementMLP
        return module(lambda: factory(**opt), *inputs)
    raise AssertionError(kind)
