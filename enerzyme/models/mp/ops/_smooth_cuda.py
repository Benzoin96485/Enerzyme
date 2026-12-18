"""SiLU and its leaky variant as in the smooth attention and gating layers."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def sigmoid(x):
    return 1. / (1. + libdevice.exp(-x))


@triton.jit
def smooth(x, ALPHA: tl.constexpr):
    s = sigmoid(x)
    ds = s * (1. - s)
    y = ALPHA * x + ((1. - ALPHA) * x) * s
    first = ALPHA + (1. - ALPHA) * (s + x * ds)
    second = (1. - ALPHA) * ds * (2. + x * (1. - 2. * s))
    return y, first, second


def derivatives(x, slope=0.):
    s = x.sigmoid()
    ds = s * (1 - s)
    y = torch.addcmul(slope * x, x, s, value=1 - slope)
    first = slope + (1 - slope) * (s + x * ds)
    second = (1 - slope) * ds * (2 + x * (1 - 2 * s))
    return y, first, second


def supported(x, w):
    return (x.is_cuda and torch.version.cuda is not None and x.numel() > 0
            and x.dtype in (torch.float32, torch.float64) and x.dtype == w.dtype and x.device == w.device
            and x.stride(-1) == w.stride(-1) == 1 and not x.is_neg() and not w.is_neg()
            and not torch.is_autocast_enabled() and not torch._C._are_functorch_transforms_active()
            and getattr(torch.autograd.forward_ad, "_current_level", 0) < 0)
