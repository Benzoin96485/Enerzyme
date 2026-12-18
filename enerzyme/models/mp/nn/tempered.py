"""Trainable activation scales initialized from the input fan."""

import math

from torch import nn

from .activation import get_activation_fn


def tempered_activation(name: str, width: int, fan: int) -> nn.Module:
    fan = max(int(fan), 1)
    if name == "tanh_like":
        alpha = 1.0 / math.sqrt(float(fan))
    else:
        alpha = 1.0
    return get_activation_fn(
        name,
        {
            "dim_feature": int(width),
            "initial_alpha": alpha,
            "initial_beta": 1.0 / float(fan),
            "learnable": True,
        },
    )
