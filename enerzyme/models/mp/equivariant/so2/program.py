"""Order-major linear maps for real edge-frame spherical harmonics."""

import torch
from torch import nn
from torch.nn import functional as F

from ...backend_precision import full_precision_matmul
from ...nn.guards import can_inline
from ...nn.md_kernels import allow_eager_kernels
from .ops import SO2Linear, SO2MLinear, SO2_Convolution, SO2_m_Convolution
from .utils import (
    can_pack_frozen_pair, can_pack_pair, order_block_sizes, order_permutation, packed_complex_pair,
)


def _separate(pair, weight):
    """Accumulate each output directly from its two real products."""
    x, y = pair.unbind(1)
    a, b = weight.chunk(2)
    real = torch.addmm(F.linear(x, a), y, b.T, alpha=-1)
    imag = torch.addmm(F.linear(y, a), x, b.T)
    return real, imag


def _packed(pair, weight):
    return packed_complex_pair(pair, weight).unbind(1)


def _gauss(pair, weight):
    """Three real products via P = (A+B)x, with no complex dtype conversion."""
    x, y = pair.unbind(1)
    a, b = weight.chunk(2)
    p = F.linear(x, a + b)
    return torch.addmm(p, x + y, b.T, alpha=-1), torch.addmm(p, y - x, a.T)


_CONTRACTIONS = {"separate": _separate, "packed": _packed, "gauss": _gauss}
ORDER_CONTRACTIONS = ("auto", *_CONTRACTIONS)


class OrderLayout(nn.Module):
    """Plan an edge frame truncated to degrees ≤ lmax and |order| ≤ mmax.

    In degree order the signed orders run from negative to positive in each
    degree. In order-major storage all zero orders come first, then +1 across
    degrees, -1 across degrees, +2, -2, etc. Only the retained coefficients
    are permuted. The inverse rotation owns any truncation rescaling.
    """

    def __init__(self, lmax: int, mmax: int):
        super().__init__()
        if type(lmax) is not int or type(mmax) is not int or not 0 <= mmax <= lmax:
            raise ValueError("OrderLayout requires integers with 0 <= mmax <= lmax")
        self.lmax, self.mmax = lmax, mmax
        self.order_sizes = tuple(lmax + 1 - m for m in range(mmax + 1))
        self.block_sizes = order_block_sizes(self.order_sizes)
        self.num_coefficients = sum(self.block_sizes)
        signed = [m for degree in range(lmax + 1)
                  for m in range(-min(degree, mmax), min(degree, mmax) + 1)]
        order, degree = order_permutation(torch.tensor(signed, dtype=torch.long))
        self.register_buffer("order_index", order, persistent=False)
        self.register_buffer("degree_index", degree, persistent=False)

    def to_order(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-2] != self.num_coefficients:
            raise ValueError(f"Expected {self.num_coefficients} retained coefficients")
        return x.index_select(-2, self.order_index)

    def to_degree(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-2] != self.num_coefficients:
            raise ValueError(f"Expected {self.num_coefficients} retained coefficients")
        return x.index_select(-2, self.degree_index)


class OrderLinear(SO2Linear):
    """Mix degrees and channels at each order, retaining EquiformerV3 weight names.

    Input and output are order-major [edges, coefficients, channels]. Optional
    extra scalar outputs are the leading columns of the zero-order projection.
    A call may explicitly choose a real contraction for all nonzero orders.
    The default preserves the layer's original per-order packing policy.
    """

    def __init__(self, in_channels: int, out_channels: int, lmax: int, mmax: int,
                 extra_m0_out_channels=None, *, optimize: bool = True, pack: bool = False):
        layout = OrderLayout(lmax, mmax)
        if any(type(n) is not int or n <= 0 for n in (in_channels, out_channels)):
            raise ValueError("OrderLinear channel counts must be positive integers")
        if extra_m0_out_channels is not None and (
                type(extra_m0_out_channels) is not int or extra_m0_out_channels < 0):
            raise ValueError("extra_m0_out_channels must be a nonnegative integer or None")
        super().__init__(in_channels, out_channels, lmax, mmax, extra_m0_out_channels,
                         optimize=optimize)
        self.layout = layout
        for order in self.so2_m_linear:
            order.pack = optimize and pack

    def forward(self, input: torch.Tensor, contraction: str = "auto"):
        if (input.ndim != 3 or input.shape[1] != self.layout.num_coefficients
                or input.shape[2] != self.num_in_channels):
            raise ValueError(
                f"Expected [edges, {self.layout.num_coefficients}, {self.num_in_channels}] in order-major layout"
            )
        return apply_orders(self, input, contraction)


def _order_layout(x):
    # A grid projection can return [E, M, C] stored as [M, E, C]. Both
    # layouts have dense channels. _forward_orders already reshapes each
    # order separately, so neither needs a copy of the entire edge tensor.
    if x.layout != torch.strided:
        return False
    edges, rows, channels = x.shape
    return ((x.stride()[1:] == (channels, 1) and x.stride(0) >= rows * channels)
            or x.stride() == (channels, edges * channels, 1))


def _can_contract(layer, x, contraction):
    convolution = type(layer) is SO2_Convolution
    orders = layer.so2_m_conv if convolution else layer.so2_m_linear
    order_type = SO2_m_Convolution if convolution else SO2MLinear
    if (
        not getattr(layer, "optimize", True) or not len(orders) or not x.shape[0]
        or torch.jit.is_tracing() or not allow_eager_kernels()
        or x.device.type not in ("cpu", "cuda") or x.dtype not in (torch.float32, torch.float64)
        or not _order_layout(x)
        or torch.is_autocast_enabled(x.device.type) or torch.are_deterministic_algorithms_enabled()
        or (x.dtype == torch.float32 and not full_precision_matmul())
        or not can_inline(layer) or not can_inline(layer.fc_m0)
    ):
        return False
    for order in orders:
        if type(order) is not order_type or not can_inline(order):
            return False
        fc = order.fc
        if (type(fc) is not nn.Linear or not can_inline(fc) or fc.bias is not None
                or fc.weight.dtype != x.dtype or fc.weight.device != x.device):
            return False
    if not convolution and contraction == "packed" and all(getattr(order, "pack", False) for order in layer.so2_m_linear):
        # Avoid benchmarking auto against itself. Its policy may choose
        # different layouts for orders of different widths.
        for order, part in zip(layer.so2_m_linear, x.split(layer.block_sizes, 1)[1:]):
            pair = part.reshape(x.shape[0], 2, order.in_features)
            if not (can_pack_pair(order.fc, pair) or can_pack_frozen_pair(order.fc, pair)):
                return True
        return False
    return True


def apply_orders(layer, x, contraction="auto"):
    """Use the same guarded real contractions with native and standalone weights."""
    if contraction not in ORDER_CONTRACTIONS:
        raise ValueError(f"Expected one of {ORDER_CONTRACTIONS} for the order contraction")
    if contraction != "auto" and not torch.compiler.is_compiling():
        if _can_contract(layer, x, contraction):
            return layer._forward_orders(x, _CONTRACTIONS[contraction])
        from ...fusion_cost import declined

        declined("recipe_contractions")
    return layer._forward_orders(x)
