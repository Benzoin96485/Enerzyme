"""Equivariant norms for split scalar, vector, and higher-degree fields."""

from typing import List, Sequence, Tuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..ops.geometry import zero_safe_norm
from .norm import balanced_degree_moment, degree_index, inverse_rms

VECNORM_TYPES = ("none", "rms", "max_min")


def normalize_vecnorm_type(value: object) -> str:
    """Return ``none``, ``rms``, or ``max_min``."""
    key = str(value).strip().lower().replace("-", "_")
    if key not in VECNORM_TYPES:
        choices = ", ".join(VECNORM_TYPES)
        raise ValueError(f"vecnorm_type must be one of {choices}, got {value!r}")
    return key


class VecLayerNorm(nn.Module):
    """Equivariant vector norm from ``visnet.models.utils.VecLayerNorm``.

    ``vec`` is ``[N, 3, F]`` or ``[N, 8, F]``. ``l = 1`` and ``l = 2`` are
    normalized separately. ``none`` leaves the direction unchanged and still
    applies the per-channel weight. A non-trainable weight is a buffer of ones.
    """

    def __init__(self, hidden_channels: int, trainable: bool, norm_type: str) -> None:
        super().__init__()
        self.hidden_channels = int(hidden_channels)
        self.norm_type = normalize_vecnorm_type(norm_type)
        self.trainable = bool(trainable)
        self.eps = 1e-12
        weight = torch.ones(self.hidden_channels)
        if self.trainable:
            self.weight = torch.nn.Parameter(weight)
        else:
            self.register_buffer("weight", weight)
        self.reset_parameters()

    def _norm(self, vec: Tensor) -> Tensor:
        # Guard the mode itself. Dynamo 2.5 can reuse a trace across
        # instances when the only difference is a saved bound method.
        if self.norm_type == "rms":
            return self.rms_norm(vec)
        if self.norm_type == "max_min":
            return self.max_min_norm(vec)
        return self.none_norm(vec)

    def reset_parameters(self) -> None:
        self.weight.data.copy_(torch.ones(self.hidden_channels))

    def none_norm(self, vec: Tensor) -> Tensor:
        return vec

    def rms_norm(self, vec: Tensor) -> Tensor:
        return self._field_norm(vec, rms=True)

    def max_min_norm(self, vec: Tensor) -> Tensor:
        return self._field_norm(vec, rms=False)

    def _field_norm(self, vec: Tensor, rms: bool) -> Tensor:
        # The fitted 1e-12 floor vanishes in FP16. Keep both the norm and
        # the division in FP32 for reduced precision fields.
        if vec.dtype in (torch.float16, torch.bfloat16):
            return self._normalize(vec.float(), rms).to(vec.dtype)
        return self._normalize(vec, rms)

    def _normalize(self, vec: Tensor, rms: bool) -> Tensor:
        dist = zero_safe_norm(vec, dim=1, keepdim=True)
        # For max_min the zero span already produces zero and a flat ReLU.
        # RMS needs the explicit all-zero convention of the reference model.
        if rms:
            all_zero = (dist == 0).all()
            scale = torch.sqrt(torch.mean(dist.clamp_min(self.eps).square(), dim=-1, keepdim=True))
            return torch.where(all_zero, torch.zeros_like(vec), vec / scale)
        dist = dist.clamp_min(self.eps)
        direction = vec / dist
        maximum = torch.max(dist, dim=-1, keepdim=True).values
        minimum = torch.min(dist, dim=-1, keepdim=True).values
        span = maximum - minimum
        span = torch.where(span == 0, torch.ones_like(span), span)
        return F.relu((dist - minimum) / span) * direction

    def normalize_field(self, vec: Tensor) -> Tensor:
        """Apply the shared gain to one irreducible field, including a monopole."""
        return self._norm(vec) * self.weight.view(1, 1, -1)

    def forward(self, vec: Tensor) -> Tensor:
        if vec.shape[1] == 3:
            return self.normalize_field(vec)
        elif vec.shape[1] == 8:
            vec1, vec2 = torch.split(vec, [3, 5], dim=1)
            normalized = torch.cat((self._norm(vec1), self._norm(vec2)), dim=1)
        else:
            raise ValueError(
                "VecLayerNorm expects 3 or 8 angular channels, " f"got {vec.shape[1]}"
            )
        return normalized * self.weight.view(1, 1, -1)


# Cartesian field normalization adapted from TUCIP (MIT, see mp/NOTICE).
def mixed_rms(x: Tensor, weight: Tensor, eps: float, mix: float) -> Tensor:
    """Blend RMS normalization and the identity with one gain per last-axis channel."""
    scale = inverse_rms(x.square().mean(tuple(range(1, x.ndim)), keepdim=True), eps)
    return x * ((1 - mix) * scale + mix) * weight


class BiasFreeRMSNorm(nn.Module):
    """Normalize each row over its channels and Cartesian components."""

    def __init__(self, dim: int, eps: float = 1e-06, linear_mix: float = 0.0):
        super().__init__()
        self.eps = eps
        self.linear_mix = float(linear_mix)
        self.gamma = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return mixed_rms(x, self.gamma, self.eps, self.linear_mix)


class PerIrrepO3RMSNorm(nn.Module):
    """Independent gains for channel-last scalar, polar and rank-two fields."""

    def __init__(
        self,
        hidden_dim: int,
        num_vec_channels: int,
        num_quad_channels: int,
        eps_s: float = 1e-06,
        eps_vq: float = 0.0001,
        linear_mix: float = 0.0,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_vec = num_vec_channels
        self.num_quad = num_quad_channels
        self.eps_s = eps_s
        self.eps_vq = eps_vq
        self.linear_mix = float(linear_mix)
        self.gamma_s = nn.Parameter(torch.ones(hidden_dim))
        self.gamma_v = nn.Parameter(torch.ones(num_vec_channels))
        self.gamma_q = nn.Parameter(torch.ones(num_quad_channels))

    def forward(
        self, h: torch.Tensor, V: torch.Tensor, Q: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            mixed_rms(h, self.gamma_s, self.eps_s, self.linear_mix),
            mixed_rms(V, self.gamma_v, self.eps_vq, self.linear_mix),
            mixed_rms(Q, self.gamma_q, self.eps_vq, self.linear_mix),
        )


class CoupledRMSNorm(nn.Module):
    """Per-channel RMS norm that keeps a finite tensor scale when ``T = 0``.

    The scalar mean square ``ν`` is added to every tensor-channel denominator
    (Eq. 4), so a symmetric environment with vanishing angular features still
    has a normalization scale.
    """

    def __init__(
        self,
        scalar_dim: int,
        channels: Sequence[int],
        epsilon: float = 1e-6,
    ) -> None:
        super().__init__()
        if epsilon <= 0.0:
            raise ValueError(f"rms epsilon must be positive, got {epsilon}")
        self.epsilon = float(epsilon)
        self.scalar_gain = nn.Parameter(torch.ones(scalar_dim))
        self.tensor_gain = nn.ParameterList(
            [nn.Parameter(torch.ones(int(width))) for width in channels]
        )

    def forward(
        self, scalars: Tensor, tensors: Sequence[Tensor]
    ) -> Tuple[Tensor, List[Tensor]]:
        variance = scalars.square().mean(dim=-1, keepdim=True)
        scalar_out = self.scalar_gain * scalars * inverse_rms(variance, self.epsilon)
        tensor_out: List[Tensor] = []
        for features, gain in zip(tensors, self.tensor_gain):
            # features: [N, 2ℓ+1, C]; ω is the mean square over m.
            angular = features.square().mean(dim=1)
            scale = inverse_rms(variance + angular, self.epsilon)
            tensor_out.append(gain * features * scale.unsqueeze(1))
        return scalar_out, tensor_out


class TensorLayerNorm(nn.Module):
    """One RMS over every degree, with a per-degree affine gain.

    The degree weight ``1 / (2l + 1)`` gives each ``l`` the same vote. The
    statistic is then averaged over channels, so a symmetric geometry where
    one degree is zero does not make its own norm singular.
    """

    def __init__(self, lmax: int, num_channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.lmax = int(lmax)
        self.eps = float(eps)
        self.channels = int(num_channels)
        self.split_sizes = [2 * degree + 1 for degree in range(self.lmax + 1)]
        self.register_buffer("degree_index", degree_index(self.lmax), persistent=False)
        balance = [1.0 / width for width in self.split_sizes for _ in range(width)]
        self.register_buffer(
            "balance", torch.tensor(balance).view(1, -1, 1), persistent=False
        )
        self.affine = nn.Parameter(torch.ones(self.lmax + 1, self.channels))

    def forward(self, scalars: Tensor, steerable: Tensor) -> tuple[Tensor, Tensor]:
        packed = torch.cat([scalars.unsqueeze(1), steerable], dim=1)
        scale = inverse_rms(
            balanced_degree_moment(packed, self.balance, False), self.eps
        )
        gain = self.affine.index_select(0, self.degree_index).unsqueeze(0)
        normalized = packed * scale * gain
        return normalized[:, 0, :], normalized[:, 1:, :]
