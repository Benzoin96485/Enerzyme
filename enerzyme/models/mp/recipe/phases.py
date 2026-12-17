"""Phase operators with real ports. Complex features pack the real half first."""

from dataclasses import replace

import torch
from torch import nn

from ..message.frame.message import MPSPhase, apply_rope, contract_quantum
from .ir import _positive, _require, _width


def infer(kind, args, opt, channels):
    x, y = args
    _require(
        x.domain == y.domain and x.irrep == y.irrep == "0e",
        f"{kind} needs scalar features on the same domain",
    )
    if kind == "rotary":
        _require(x.width == 2 * y.width, "rotary needs one angle per real/imaginary pair")
        return [x], None
    if kind == "complex_contract":
        _require(
            y.width % 2 == 0 and _positive(opt),
            "complex_contract needs paired channels and positive eps",
        )
        return [y], opt
    _require(
        isinstance(opt, dict)
        and set(opt) == {"heads", "hidden", "channels", "rank", "dropout"}
        and type(opt["heads"]) is int
        and 1 <= opt["heads"] <= x.width
        and type(opt["dropout"]) is bool,
        "mps_phase needs heads <= input width, hidden, channels, rank and boolean dropout",
    )
    dims = {k: _width(opt[k], channels) for k in ("hidden", "channels", "rank")}
    _require(
        dims["hidden"] >= 2 and dims["hidden"] % opt["heads"] == 0,
        "mps_phase hidden width must be at least 2 and divisible by heads",
    )
    return [replace(x, width=dims["channels"])], {**opt, **dims}


def _rotary(features, angles):
    return apply_rope(features, torch.complex(torch.cos(angles), torch.sin(angles)))


class _ComplexContract(nn.Module):
    """Contract a real feature with a complex state and normalize each channel."""

    def __init__(self, width, pairs, eps):
        super().__init__()
        self.real = nn.Parameter(torch.randn(width, pairs, pairs))
        self.imag = nn.Parameter(torch.randn(width, pairs, pairs))
        self.eps = eps

    def forward(self, features, packed):
        state = torch.complex(*packed.chunk(2, dim=-1))
        updated = contract_quantum(features, state, self.real, self.imag, self.eps)
        return torch.cat((updated.real, updated.imag), dim=-1)


def emit(graph, module, op, inputs, args):
    x, y = args
    if op.kind == "rotary":
        return graph.call_function(_rotary, inputs)
    if op.kind == "complex_contract":
        return module(lambda: _ComplexContract(x.width, y.width // 2, op.literal), *inputs)
    return module(lambda: MPSPhase(x.width, y.width, **op.literal), *inputs)
