"""Elementwise dropout and stochastic depth for message-passing blocks."""

from __future__ import annotations

import torch
import torch.nn as nn


@torch.library.custom_op("enerzyme::dropout_mask", mutates_args=())
def _dropout_mask(x: torch.Tensor, p: float) -> torch.Tensor:
    return torch.ops.aten.native_dropout.default(x, p, True)[1]


@_dropout_mask.register_fake
def _fake_mask(x, p):
    return torch.empty_like(x, dtype=torch.bool)


# AOT may discard a draw with no live output. Order our mask operations
# without changing the semantics of dropout elsewhere in this process.
if hasattr(_dropout_mask, "register_effect") and hasattr(torch.library, "EffectType"):
    _dropout_mask.register_effect(torch.library.EffectType.ORDERED)
else:
    from torch._higher_order_ops.effects import _EffectType, _register_effectful_op

    _register_effectful_op(torch.ops.enerzyme.dropout_mask.default, _EffectType.ORDERED)


@torch.compiler.assume_constant_result
def _checkpoint_trace() -> bool:
    """AOT cannot save the ordered effect token for checkpoint replay."""
    from torch._dynamo.symbolic_convert import InstructionTranslator

    try:
        stack = InstructionTranslator.current_tx().output.current_tracer.source_fn_stack
    except AttributeError:
        return False
    return any(name in ("tag_activation_checkpoint", "wrap_activation_checkpoint") for name, _ in stack)


# Dynamo 2.5 stores constant results under the traced function's name.
_inside_checkpoint = _checkpoint_trace


class NativeDropout(nn.Dropout):
    """Preserve compiled mask draws outside activation checkpoint regions."""

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        if torch.compiler.is_compiling() and self.training and not self.inplace and 0 < self.p <= 1:
            if self.p == 1:
                return values * 0  # Native p=1 has a zero derivative and consumes no RNG.
            if _inside_checkpoint():
                # Keep PyTorch's native RNG save/restore in recomputed regions.
                return torch.ops.aten.native_dropout.default(values, self.p, True)[0]
            mask = _dropout_mask(values.detach(), self.p)
            return torch.ops.aten.native_dropout_backward.default(values, mask, 1.0 / (1.0 - self.p))
        return super().forward(values)


def drop_path(x, drop_prob: float = 0.0, training: bool = False):
    """Drop paths (Stochastic Depth) per sample."""
    if drop_prob == 0.0 or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
    random_tensor.floor_()
    return x.div(keep_prob) * random_tensor


class DropPath(nn.Module):
    """Drop paths (Stochastic Depth) per sample."""

    def __init__(self, drop_prob=None):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training)

    def extra_repr(self):
        return "drop_prob={}".format(self.drop_prob)


class GraphDropPath(nn.Module):
    """Stochastic depth with per-graph masks via ``batch`` indices."""

    def __init__(self, drop_prob=None):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x, batch, num_graphs=None):
        if not self.training or self.drop_prob == 0 or not x.shape[0]:
            return x
        # Batch metadata avoids a device read inside a compiled coordinate VJP.
        # Include empty structures so each branch advances the RNG identically.
        if num_graphs is None:
            num_graphs = batch.max() + 1
        shape = (num_graphs,) + (1,) * (x.ndim - 1)
        ones = torch.ones(shape, dtype=x.dtype, device=x.device)
        drop = drop_path(ones, self.drop_prob, self.training)
        return x * drop[batch]

    def extra_repr(self):
        return "drop_prob={}".format(self.drop_prob)
