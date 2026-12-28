"""EquFlash interaction: uvu tensor product, equivariant gate, optional FFN.

The convolution is the NequIP / SevenNet message: a radial network produces
weights for a Clebsch–Gordan product of neighbor features with spherical
harmonics, and the messages are summed onto the receiver. Instructions come
from the shared :func:`enerzyme.models.mp.equivariant.e3nn.tp_out_irreps_with_instructions`.
The gate is :class:`e3nn.nn.Gate` (second-moment-normalized activations), which
is the nonlinearity used by the reference EquFlash stack.

Cuequivariance and FlashTP are optional accelerators in SamsungDS/GGNN. This
module implements the same uvu product with e3nn so the Core does not take
those dependencies.
"""

from __future__ import annotations

from functools import partial
from typing import List, Sequence

import torch
from e3nn import o3
from e3nn.nn import Gate
from torch import Tensor, nn

from ..mp.backend_precision import full_precision_matmul
from ..mp.equivariant.e3nn import tp_out_irreps_with_instructions
from ..mp.message.irreps import irreps_convolution
from ..mp.nn.activation import resolve_scalar_activation
from ..mp.nn.md_kernels import md_cuda_enabled
from ..mp.nn.radial_mlp import e3nn_radial_mlp


def resolve_activation(name: str):
    """EquFlash name for :func:`enerzyme.models.mp.nn.activation.resolve_scalar_activation`."""
    return resolve_scalar_activation(name)


def build_equivariant_gate(
    irreps_out: o3.Irreps,
    scalar_even: str = "silu",
    scalar_odd: str = "tanh",
    gate_even: str = "silu",
    gate_odd: str = "tanh",
) -> Gate:
    """e3nn gate whose output irreps match ``irreps_out`` for even/odd acts.

    Even scalar channels use ``scalar_even``. Non-scalar irreps are multiplied
    by extra scalar gates. Those gates are even parity when the block already
    has a ``0e`` channel, matching the EquFlash gate.
    """
    irreps_out = o3.Irreps(irreps_out)
    scalars: List[tuple] = []
    gated: List[tuple] = []
    for mul, ir in irreps_out:
        if ir.l == 0:
            scalars.append((mul, ir))
        else:
            gated.append((mul, ir))
    irreps_scalars = o3.Irreps(scalars)
    irreps_gated = o3.Irreps(gated)
    even_scalar = resolve_activation(scalar_even)
    odd_scalar = resolve_activation(scalar_odd)
    act_scalars = [
        even_scalar if ir.p == 1 else odd_scalar for _, ir in irreps_scalars
    ]
    gate_parity = 1 if o3.Irrep("0e") in irreps_scalars else -1
    irreps_gates = o3.Irreps([(mul, (0, gate_parity)) for mul, _ in irreps_gated])
    even_gate = resolve_activation(gate_even)
    odd_gate = resolve_activation(gate_odd)
    act_gates = [even_gate if ir.p == 1 else odd_gate for _, ir in irreps_gates]
    return Gate(irreps_scalars, act_scalars, irreps_gates, act_gates, irreps_gated)


class EquFlashFeedForward(nn.Module):
    """Linear, gated nonlinearity, linear, plus a residual on the same irreps."""

    def __init__(
        self,
        irreps: o3.Irreps,
        scalar_even: str,
        scalar_odd: str,
        gate_even: str,
        gate_odd: str,
        bias: bool,
    ) -> None:
        super().__init__()
        irreps = o3.Irreps(irreps)
        self.gate = build_equivariant_gate(
            irreps, scalar_even, scalar_odd, gate_even, gate_odd
        )
        self.linear_1 = o3.Linear(irreps, self.gate.irreps_in, biases=bias)
        self.linear_2 = o3.Linear(self.gate.irreps_out, irreps, biases=bias)

    def forward(self, features: Tensor) -> Tensor:
        updated = self.linear_2(self.gate(self.linear_1(features)))
        return features + updated


class EquFlashConvolution(nn.Module):
    """Weighted uvu tensor product of node features with spherical harmonics."""

    def __init__(
        self,
        irreps_in: o3.Irreps,
        irreps_sh: o3.Irreps,
        irreps_out: o3.Irreps,
        radial_hidden: Sequence[int],
        num_rbf: int,
        act_radial: str,
        denominator: float,
        train_denominator: bool,
    ) -> None:
        super().__init__()
        irreps_mid, instructions = tp_out_irreps_with_instructions(
            o3.Irreps(irreps_in), o3.Irreps(irreps_sh), o3.Irreps(irreps_out)
        )
        self.tp = o3.TensorProduct(
            irreps_in,
            irreps_sh,
            irreps_mid,
            instructions,
            shared_weights=False,
            internal_weights=False,
        )
        self.irreps_out = self.tp.irreps_out
        hidden = [int(width) for width in radial_hidden]
        if any(width < 1 for width in hidden):
            raise ValueError(f"radial hidden widths must be positive, got {hidden}")
        self.weight_nn = e3nn_radial_mlp(
            [num_rbf, *hidden, self.tp.weight_numel],
            act=resolve_activation(act_radial),
        )
        self.denominator = nn.Parameter(
            torch.tensor(float(denominator)), requires_grad=train_denominator
        )

    @torch.jit.unused
    def _edge_budget(self, features):
        # Bound the largest of the radial weights and the tensor-product message.
        width = max(self.tp.weight_numel, self.tp.irreps_out.dim, features.shape[-1])
        return max(1, (128 << 20) // (width * features.element_size()))

    @torch.jit.unused
    def _can_stream(self):
        from e3nn.math import normalize2mom
        from e3nn.nn import FullyConnectedNet
        from ..mp.message.tensor_product_tiles import frozen_tensor_product_modules
        from ..mp.nn.activation import _silut_default, shifted_softplus, silut

        if type(self.tp) is not o3.TensorProduct or type(self.weight_nn) is not FullyConnectedNet:
            return False
        # FullyConnectedNet's generated dense layers are pointwise in the edge
        # axis. A replacement layer or a nonlocal activation can mix edges.
        pointwise = (torch.nn.functional.silu, torch.nn.functional.relu, torch.tanh,
                     torch.sigmoid, shifted_softplus, _silut_default, torch.abs)
        for layer in self.weight_nn:
            if type(layer).__module__ != FullyConnectedNet.__module__ or type(layer).__name__ != "_Layer":
                return False
            act = layer.act
            if act is not None and (type(act) is not normalize2mom or not (
                act.f in pointwise or isinstance(act.f, partial) and act.f.func is silut
            )):
                return False
        return frozen_tensor_product_modules(self)

    @torch.jit.unused
    def stream_budget(self, features, num_edges):
        """Return the tile size only when this convolution will use the MD kernel."""
        if not self.training and md_cuda_enabled(features) and (
                features.dtype != torch.float32 or full_precision_matmul()):
            budget = self._edge_budget(features)
            if num_edges > budget and self._can_stream():
                return budget
        return None

    @torch.jit.unused
    def _stream(self, features, sph, rbf, sender, receiver, budget):
        from ..mp.message.tensor_product_tiles import streamed_tensor_product
        out = streamed_tensor_product(self.tp, features, sph, rbf, sender, receiver, budget,
                                      radial=self.weight_nn)
        return out / self.denominator

    def forward(
        self,
        features: Tensor,
        sph: Tensor,
        rbf: Tensor,
        idx_sender: Tensor,
        idx_receiver: Tensor,
    ) -> Tensor:
        if not torch.jit.is_scripting() and not torch.compiler.is_compiling():
            budget = self.stream_budget(features, idx_sender.numel())
            if budget is not None:
                return self._stream(features, sph, rbf, idx_sender, idx_receiver, budget)
        return irreps_convolution(
            self.tp, self.weight_nn, features, idx_sender, idx_receiver, sph, rbf, denominator=self.denominator
        )


class EquFlashInteraction(nn.Module):
    """One EquFlash block: self-connection, convolution, gate, optional FFN."""

    def __init__(
        self,
        irreps_in: o3.Irreps,
        irreps_sh: o3.Irreps,
        irreps_out: o3.Irreps,
        radial_hidden: Sequence[int],
        num_rbf: int,
        act_radial: str,
        scalar_even: str,
        scalar_odd: str,
        gate_even: str,
        gate_odd: str,
        denominator: float,
        train_denominator: bool,
        bias: bool,
        feed_forward: bool,
    ) -> None:
        super().__init__()
        self.irreps_in = o3.Irreps(irreps_in)
        requested = o3.Irreps(irreps_out)
        self.gate = build_equivariant_gate(
            requested, scalar_even, scalar_odd, gate_even, gate_odd
        )
        self.irreps_out = self.gate.irreps_out
        self.skip = o3.Linear(self.irreps_in, self.gate.irreps_in, biases=bias)
        self.pre_linear = o3.Linear(self.irreps_in, self.irreps_in, biases=bias)
        self.conv = EquFlashConvolution(
            self.irreps_in,
            irreps_sh,
            requested,
            radial_hidden,
            num_rbf,
            act_radial,
            denominator,
            train_denominator,
        )
        self.post_linear = o3.Linear(
            self.conv.irreps_out, self.gate.irreps_in, biases=bias
        )
        self.feed_forward = (
            EquFlashFeedForward(
                self.irreps_out, scalar_even, scalar_odd, gate_even, gate_odd, bias
            )
            if feed_forward
            else None
        )

    def forward(
        self,
        features: Tensor,
        sph: Tensor,
        rbf: Tensor,
        idx_sender: Tensor,
        idx_receiver: Tensor,
    ) -> Tensor:
        residual = self.skip(features)
        hidden = self.pre_linear(features)
        messages = self.conv(hidden, sph, rbf, idx_sender, idx_receiver)
        activated = self.gate(self.post_linear(messages) + residual)
        if self.feed_forward is not None:
            activated = self.feed_forward(activated)
        return activated
