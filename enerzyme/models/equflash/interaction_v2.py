"""EquFlashV2 blocks on flat e3nn irreps.

Channelwise convolution, bilinear / scalar gates, and the metaformer
interaction and feed-forward blocks. Radial weights use the shared
``RadialMLP`` (SiLU, no layer norm). Tensor products are e3nn ``uvu`` /
``uuu`` maps, not cuequivariance kernels.
"""

from __future__ import annotations

import warnings
from typing import Optional, Sequence

import torch
import torch.nn.functional as F
from ..mp.message.irreps import irreps_convolution
from e3nn import o3
from torch import Tensor, nn

from ..mp.nn.radial_mlp import RadialMLP
from ..mp.equivariant.e3nn.channelwise import (
    IrrepsEmbed,
    bilinear_factors,
    uuu_instructions as _uuu_instructions,
    uvu_instructions as _uvu_instructions,
)
from ..mp.equivariant.e3nn.rms_norm import EquivariantRMSNormSH
from .irreps import scale_irreps


def _linear(irreps_in, irreps_out) -> o3.Linear:
    return o3.Linear(o3.Irreps(irreps_in), o3.Irreps(irreps_out), biases=False)


def _skip(kind: str, irreps_in, irreps_out) -> nn.Module:
    if kind == "identity":
        return IrrepsEmbed(irreps_in, irreps_out)
    if kind == "linear":
        return _linear(irreps_in, irreps_out)
    raise ValueError(f"Unknown skip type {kind!r}; expected 'identity' or 'linear'")


class ChannelwiseConv(nn.Module):
    """Edge convolution ``sum_j Y(r_ij) \\otimes_channel h_j`` with radial weights.

    ``conv_type`` ``full`` and ``efficient`` both use this e3nn ``uvu`` product.
    The cuequivariance fused kernels are not required. Messages are summed onto
    receivers ``idx_i`` from senders ``idx_j`` and divided by ``denominator``.
    """

    def __init__(
        self,
        irreps_x,
        irreps_filter,
        irreps_out,
        num_rbf: int,
        radial_hidden: Sequence[int],
        denominator: float = 1.0,
        train_denominator: bool = False,
    ) -> None:
        super().__init__()
        instructions, actual = _uvu_instructions(irreps_x, irreps_filter, irreps_out)
        self.tp = o3.TensorProduct(
            o3.Irreps(irreps_x),
            o3.Irreps(irreps_filter),
            actual,
            instructions,
            shared_weights=False,
            internal_weights=False,
        )
        self.irreps_in = o3.Irreps(irreps_x)
        self.irreps_out = actual
        hidden = [int(width) for width in radial_hidden]
        if any(width < 1 for width in hidden):
            raise ValueError(f"radial_hidden must be positive, got {radial_hidden}")
        self.radial = RadialMLP(
            [int(num_rbf), *hidden, self.tp.weight_numel],
            use_layer_norm=False,
            bias=True,
        )
        self.denominator = nn.Parameter(
            torch.tensor(float(denominator)),
            requires_grad=bool(train_denominator),
        )

    def forward(
        self,
        features: Tensor,
        idx_i: Tensor,
        idx_j: Tensor,
        rbf: Tensor,
        edge_sh: Tensor,
        radial_weights: Optional[Tensor] = None,
    ) -> Tensor:
        return irreps_convolution(
            self.tp, self.radial, features, idx_j, idx_i, edge_sh, rbf,
            denominator=self.denominator, weights=radial_weights,
        )


class ScalarGate(nn.Module):
    """SiLU on even scalars, tanh on odd scalars, SiLU gates on ``l > 0``."""

    def __init__(self, irreps) -> None:
        super().__init__()
        from ..mp.equivariant.e3nn.activation import Gate

        irreps = o3.Irreps(irreps).simplify()
        odd, even, gated = [], [], []
        for mul, ir in irreps:
            if ir.l == 0 and ir.p == -1:
                odd.append((mul, ir))
            elif ir.l == 0:
                even.append((mul, ir))
            else:
                gated.append((mul, ir))
        scalars = o3.Irreps(odd + even).simplify()
        irreps_gated = o3.Irreps(gated).simplify()
        irreps_gates = o3.Irreps([(mul, "0e") for mul, _ in irreps_gated]).simplify()
        scalar_acts = [torch.tanh if ir.p == -1 else F.silu for _, ir in scalars]
        gate_acts = [F.silu] if irreps_gates.dim else []
        self.gate = Gate(
            scalars,
            scalar_acts,
            irreps_gates,
            gate_acts,
            irreps_gated,
        )
        self.irreps_in = self.gate.irreps_in
        self.irreps_out = self.gate.irreps_out

    def forward(self, features: Tensor) -> Tensor:
        return self.gate(features)


class BiLinearGate(nn.Module):
    """Channelwise bilinear gate.

    Leading ``0e`` channels are activated and passed through. A SiLU scalar
    produced by the preceding linear weights a ``uuu`` product between two
    copies of the higher-order features. The second copy's scalar slots are
    ones, so the product contains both a gated linear term and a bilinear term.
    """

    def __init__(self, irreps, *, copy_major=False) -> None:
        super().__init__()
        irreps = o3.Irreps(irreps).simplify()
        for _, ir in irreps:
            if ir.l == 0 and ir.p == -1:
                raise NotImplementedError("BiLinearGate does not support 0o features")
        if len(irreps) == 0 or irreps[0].ir != o3.Irrep("0e"):
            raise ValueError(f"BiLinearGate expects a leading 0e block, got {irreps}")
        self.copy_major = bool(copy_major)
        self.scalar = o3.Irreps([irreps[0]])
        self.higher = o3.Irreps(list(irreps)[1:]).simplify()
        self.dim_act = self.scalar.dim
        instructions, actual = _uuu_instructions(
            self.higher, irreps, self.higher, min_dim=True
        )
        if instructions:
            self.tp = o3.TensorProduct(
                self.higher,
                irreps,
                actual,
                instructions,
                shared_weights=False,
                internal_weights=False,
            )
            self.produced = actual
        else:
            self.tp = None
            self.produced = o3.Irreps("")
        self.weight_numel = 0 if self.tp is None else self.tp.weight_numel
        doubled = (self.higher + self.higher).simplify() if self.higher.dim else o3.Irreps("")
        gate = (
            o3.Irreps(f"{self.weight_numel}x0e")
            if self.weight_numel
            else o3.Irreps("")
        )
        self.irreps_in = (gate + self.scalar + doubled).simplify()
        self.irreps_out = (self.scalar + self.produced).simplify()
        self._higher_layout = tuple((mul, ir.dim) for mul, ir in self.higher)

    def _save_to_state_dict(self, destination, prefix, keep_vars):
        super()._save_to_state_dict(destination, prefix, keep_vars)
        # The gate owns no layout-dependent parameters. Record the split
        # alongside the PyTorch module version without adding tensor keys.
        if hasattr(destination, "_metadata"):
            destination._metadata[prefix[:-1]]["copy_major"] = self.copy_major

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, *args, **kwargs):
        saved = local_metadata.get("copy_major")
        if len(self.higher) > 1 and saved != self.copy_major:
            description = "has no layout metadata" if saved is None else f"uses copy_major={saved}"
            warnings.warn(
                f"EquFlashV2 gate checkpoint {description}. The configured copy_major={self.copy_major} "
                "will be used. Check nonlinear_kwargs and ff_nonlinear_kwargs against the training "
                "configuration. A different split changes energies and forces.",
                UserWarning, stacklevel=3,
            )
        super()._load_from_state_dict(state_dict, prefix, local_metadata, *args, **kwargs)

    def forward(self, features: Tensor) -> Tensor:
        gate_dim = self.weight_numel
        act = features[:, gate_dim : gate_dim + self.dim_act]
        act = F.silu(act)
        if self.tp is None:
            return act
        weights = F.silu(features[:, :gate_dim])
        left, right = bilinear_factors(
            features[:, gate_dim + self.dim_act :],
            self.dim_act,
            self._higher_layout,
            self.copy_major,
        )
        mixed = self.tp(left, right, weights)
        return torch.cat([act, mixed], dim=-1)


class SymmetricContraction(nn.Module):
    """Species-agnostic polynomial of the node features, degrees 1..``degree``.

    Degree 1 is an equivariant linear map. Higher degrees are ``uuu`` products
    of the running contraction with the original features. This is the e3nn
    stand-in for the cuequivariance symmetric contraction (one species).
    """

    def __init__(self, irreps, contraction_degree: int = 3) -> None:
        super().__init__()
        irreps = o3.Irreps(irreps).simplify()
        if contraction_degree < 1:
            raise ValueError(f"contraction_degree must be >= 1, got {contraction_degree}")
        self.irreps_in = irreps
        self.irreps_out = irreps
        self.lin = _linear(irreps, irreps)
        self.products = nn.ModuleList()
        instructions, actual = _uuu_instructions(irreps, irreps, irreps)
        if actual != irreps and contraction_degree > 1 and instructions:
            # Keep the contracted irreps equal to the input so the next degree
            # can reuse the same instruction list. Missing outputs stay zero
            # only when the product cannot make them; require a full cover.
            raise ValueError(
                f"Symmetric contraction of {irreps} does not cover every output"
            )
        for _ in range(int(contraction_degree) - 1):
            if not instructions:
                break
            self.products.append(
                o3.TensorProduct(
                    irreps,
                    irreps,
                    irreps,
                    instructions,
                    internal_weights=True,
                    shared_weights=True,
                )
            )

    def forward(self, features: Tensor) -> Tensor:
        out = self.lin(features)
        running = features
        for product in self.products:
            running = product(running, features)
            out = out + running
        return out


def make_nonlinear(kind: str, irreps, scale: float = 1.0, kwargs: Optional[dict] = None):
    kwargs = dict(kwargs or {})
    target = scale_irreps(irreps, scale)
    if kind == "gate":
        return ScalarGate(target)
    if kind == "bilinear_gate":
        return BiLinearGate(target, copy_major=kwargs.get("copy_major", False))
    if kind == "symmetric_contraction":
        return SymmetricContraction(
            target, contraction_degree=int(kwargs.get("contraction_degree", 3))
        )
    raise ValueError(
        f"Unknown nonlinear_type {kind!r}; expected gate, bilinear_gate, "
        "or symmetric_contraction"
    )


def _project(kind: str, irreps_in, irreps_out) -> nn.Module:
    if kind == "identity":
        if o3.Irreps(irreps_in).simplify() != o3.Irreps(irreps_out).simplify():
            raise ValueError(
                f"identity projection needs {irreps_in} == {irreps_out}"
            )
        return nn.Identity()
    if kind == "linear":
        return _linear(irreps_in, irreps_out)
    raise ValueError(f"Unknown projection {kind!r}; expected 'identity' or 'linear'")


class InteractionBlock(nn.Module):
    """Norm, channelwise convolution, nonlinearity, residual."""

    def __init__(
        self,
        irreps_x,
        irreps_filter,
        irreps_out,
        *,
        num_rbf: int,
        radial_hidden: Sequence[int],
        denominator: float,
        train_denominator: bool,
        sc_type: str,
        nonlinear_type: str,
        nonlinear_scale: float,
        nonlinear_kwargs: Optional[dict],
        after_nonlinear: str,
    ) -> None:
        super().__init__()
        self.norm = EquivariantRMSNormSH(irreps_x)
        self.skip = _skip(sc_type, irreps_x, irreps_out)
        self.linear_in = _linear(irreps_x, irreps_x)
        self.conv = ChannelwiseConv(
            irreps_x,
            irreps_filter,
            irreps_out,
            num_rbf=num_rbf,
            radial_hidden=radial_hidden,
            denominator=denominator,
            train_denominator=train_denominator,
        )
        self.nonlinear = make_nonlinear(
            nonlinear_type, irreps_out, nonlinear_scale, nonlinear_kwargs
        )
        self.linear_mid = _linear(self.conv.irreps_out, self.nonlinear.irreps_in)
        self.linear_out = _project(
            after_nonlinear, self.nonlinear.irreps_out, irreps_out
        )

    def forward(
        self,
        features: Tensor,
        idx_i: Tensor,
        idx_j: Tensor,
        rbf: Tensor,
        edge_sh: Tensor,
        radial_weights: Optional[Tensor] = None,
    ) -> Tensor:
        residual = self.skip(features)
        hidden = self.linear_in(self.norm(features))
        args = hidden, idx_i, idx_j, rbf, edge_sh
        hidden = self.conv(*args) if radial_weights is None else self.conv(*args, radial_weights)
        hidden = self.linear_out(self.nonlinear(self.linear_mid(hidden)))
        return hidden + residual


class NequIPInteractionBlock(nn.Module):
    """Convolution residual into the nonlinearity, without a leading norm."""

    def __init__(
        self,
        irreps_x,
        irreps_filter,
        irreps_out,
        *,
        num_rbf: int,
        radial_hidden: Sequence[int],
        denominator: float,
        train_denominator: bool,
        sc_type: str,
        nonlinear_type: str,
        nonlinear_scale: float,
        nonlinear_kwargs: Optional[dict],
        after_nonlinear: str = "linear",
    ) -> None:
        super().__init__()
        self.linear_in = _linear(irreps_x, irreps_x)
        self.conv = ChannelwiseConv(
            irreps_x,
            irreps_filter,
            irreps_out,
            num_rbf=num_rbf,
            radial_hidden=radial_hidden,
            denominator=denominator,
            train_denominator=train_denominator,
        )
        self.nonlinear = make_nonlinear(
            nonlinear_type, irreps_out, nonlinear_scale, nonlinear_kwargs
        )
        self.skip = _skip(sc_type, irreps_x, self.nonlinear.irreps_in)
        self.linear_mid = _linear(self.conv.irreps_out, self.nonlinear.irreps_in)
        self.project = _project(
            after_nonlinear, self.nonlinear.irreps_out, irreps_out
        )

    def forward(
        self,
        features: Tensor,
        idx_i: Tensor,
        idx_j: Tensor,
        rbf: Tensor,
        edge_sh: Tensor,
        radial_weights: Optional[Tensor] = None,
    ) -> Tensor:
        residual = self.skip(features)
        hidden = self.linear_in(features)
        args = hidden, idx_i, idx_j, rbf, edge_sh
        hidden = self.conv(*args) if radial_weights is None else self.conv(*args, radial_weights)
        hidden = self.nonlinear(self.linear_mid(hidden) + residual)
        return self.project(hidden)


class FeedForwardBlock(nn.Module):
    """Norm, nonlinearity, residual. No edges."""

    def __init__(
        self,
        irreps_in,
        irreps_out,
        *,
        sc_type: str,
        nonlinear_type: str,
        nonlinear_scale: float,
        nonlinear_kwargs: Optional[dict],
    ) -> None:
        super().__init__()
        self.norm = EquivariantRMSNormSH(irreps_in)
        self.skip = _skip(sc_type, irreps_in, irreps_out)
        self.nonlinear = make_nonlinear(
            nonlinear_type, irreps_out, nonlinear_scale, nonlinear_kwargs
        )
        self.linear_1 = _linear(irreps_in, self.nonlinear.irreps_in)
        self.linear_2 = _linear(self.nonlinear.irreps_out, irreps_out)

    def forward(self, features: Tensor) -> Tensor:
        residual = self.skip(features)
        hidden = self.linear_2(self.nonlinear(self.linear_1(self.norm(features))))
        return residual + hidden


INTERACTION_TYPES = {
    "equflash": InteractionBlock,
    "nequip": NequIPInteractionBlock,
}
