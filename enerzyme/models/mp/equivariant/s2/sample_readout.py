"""Sphere-sample readout generalizing eSCN EnergyBlock / ForceBlock.

Samples full spherical node features on fixed S² points, applies an MLP per
sample, then integrates to per-atom scalars using the same pattern as
Passaro & Zitnick (2023) energy heads, but with Enerzyme ``output_fields`` so
any atomic scalar property can be predicted. Optional ``vector_output_fields``
mirror the paper force head (scalar × sample direction).

Expects ``atom_sphere_feature`` in full degree-major layout
``(N, (lmax+1)**2, C)`` after message ``rotate_inv``. Reduced ``mmax`` is an
internal edge-frame SO(2) detail and is not present on this tensor.
"""

from __future__ import annotations

import math
from typing import Dict, List, Literal, Optional, Set
from numbers import Integral

import torch
from e3nn import o3
from torch import Tensor
from torch.nn import Module, ModuleList, Sequential, SiLU

from ...nn.activation import ACTIVATION_KEY_TYPE, ACTIVATION_PARAM_TYPE
from ...nn.mlp import DenseLayer, ResidualLayer, ResidualMLP
from ....layers._base_layer import BaseFFLayer
from .lebedev import lebedev_tensors


def calc_sphere_points(num_points: int, device=None, dtype=torch.float32) -> Tensor:
    """Fibonacci-lattice sphere samples with density weights (fairchem SCN)."""
    golden_ratio = (1 + 5**0.5) / 2
    i = torch.arange(num_points, device=device, dtype=dtype).view(-1, 1)
    theta = 2 * math.pi * i / golden_ratio
    phi = torch.arccos(1 - 2 * (i + 0.5) / num_points)
    points = torch.cat(
        [
            torch.cos(theta) * torch.sin(phi),
            torch.sin(theta) * torch.sin(phi),
            torch.cos(phi),
        ],
        dim=1,
    )
    pt_cross = points.view(1, -1, 3) - points.view(-1, 1, 3)
    pt_cross = torch.sum(pt_cross**2, dim=2)
    pt_cross = torch.exp(-pt_cross / (0.5 * 0.3))
    scalar = 1.0 / torch.sum(pt_cross, dim=1)
    scalar = num_points * scalar / torch.sum(scalar)
    return points * (scalar.view(-1, 1))


def _sample_tables(quadrature, count, lmax):
    if quadrature == "fibonacci":
        points = calc_sphere_points(count, device="cpu", dtype=torch.float32)
        weights = None
    elif quadrature == "lebedev":
        points, weights = lebedev_tensors(count, device="cpu", dtype=torch.float64)
    else:
        raise ValueError("quadrature must be 'fibonacci' or 'lebedev'")
    # The original eSCN convention retains the radius of each Fibonacci sample.
    y = o3.spherical_harmonics(list(range(lmax + 1)), points, False)
    return points, weights, y


class SphereSampleReadout(BaseFFLayer):
    """Integrate spherical atom features over S² samples into named fields.

    The default uses 128 density-scaled Fibonacci samples and an arithmetic
    mean, matching the original eSCN head. The optional Lebedev rule uses 110
    unit directions by default with separate weights. Changing the rule can
    change the predictions for a fixed set of learned coefficients.
    """

    def __init__(
        self,
        output_fields: Set[str],
        built_layers: List[Module],
        head_type: Literal["dense", "residual_layer", "residual_mlp", "escn_mlp"] = "escn_mlp",
        num_sphere_samples: Optional[int] = None,
        lmax: Optional[int] = None,
        sphere_channels: Optional[int] = None,
        vector_output_fields: Optional[Set[str]] = None,
        keep_feature: bool = False,
        shallow_ensemble_size: int = 1,
        activation_fn: Optional[ACTIVATION_KEY_TYPE] = None,
        activation_params: ACTIVATION_PARAM_TYPE = dict(),
        quadrature: Literal["fibonacci", "lebedev"] = "fibonacci",
        **head_params,
    ) -> None:
        vector_output_fields = set(vector_output_fields or [])
        out = set(output_fields) | vector_output_fields
        if keep_feature:
            out = out | {"atom_feature", "atom_sphere_feature"}
        super().__init__(
            input_fields={"atom_sphere_feature"},
            output_fields=out,
        )
        if shallow_ensemble_size != 1:
            raise NotImplementedError(
                "SphereSampleReadout currently supports shallow_ensemble_size=1 only"
            )
        self.ordered_scalar_fields = sorted(list(output_fields))
        self.ordered_vector_fields = sorted(list(vector_output_fields))
        if num_sphere_samples is None:
            num_sphere_samples = 110 if quadrature == "lebedev" else 128
        if (not isinstance(num_sphere_samples, Integral)
                or isinstance(num_sphere_samples, bool) or num_sphere_samples < 1):
            raise ValueError("num_sphere_samples must be a positive integer")
        self.num_sphere_samples = int(num_sphere_samples)
        self.quadrature = quadrature
        self.head_type = head_type
        self.keep_feature = keep_feature
        self.activation_fn = activation_fn
        self.activation_params = activation_params
        self.head_params = head_params

        core = None
        for layer in reversed(built_layers):
            if hasattr(layer, "sphere_channels") and hasattr(layer, "lmax_list"):
                core = layer
                break
        if sphere_channels is None:
            if core is None:
                raise ValueError(
                    "sphere_channels must be set or Core with sphere_channels must precede "
                    "SphereSampleReadout in the layer stack"
                )
            sphere_channels = core.sphere_channels
        if lmax is None:
            if core is None:
                raise ValueError(
                    "lmax must be set or Core with lmax_list must precede SphereSampleReadout"
                )
            lmax = max(core.lmax_list)
        self.lmax = int(lmax)
        self.sphere_channels = int(sphere_channels)
        self.num_coefficients = (self.lmax + 1) ** 2
        self.dim_feature_in = self.sphere_channels

        points, weights, y = _sample_tables(quadrature, self.num_sphere_samples, self.lmax)
        self.register_buffer("sphere_points", points, persistent=True)
        # None keeps the existing Fibonacci checkpoint format unchanged.
        self.register_buffer("integration_weights", weights, persistent=True)
        self.register_buffer("sphharm_weights", y, persistent=True)

        n_scalar = len(self.ordered_scalar_fields)
        n_vector = len(self.ordered_vector_fields)
        self.scalar_head = self._make_head(n_scalar) if n_scalar else None
        self.vector_heads = ModuleList(
            [self._make_head(1) for _ in range(n_vector)]
        )

    def _make_head(self, dim_out: int) -> Module:
        if dim_out == 0:
            return None
        if self.head_type == "escn_mlp":
            return Sequential(
                torch.nn.Linear(self.dim_feature_in, self.dim_feature_in),
                SiLU(),
                torch.nn.Linear(self.dim_feature_in, self.dim_feature_in),
                SiLU(),
                torch.nn.Linear(self.dim_feature_in, dim_out, bias=False),
            )
        if self.head_type == "dense":
            return DenseLayer(
                dim_feature_in=self.dim_feature_in,
                dim_feature_out=dim_out,
                shallow_ensemble_size=1,
                **self.head_params,
            )
        if self.head_type == "residual_layer":
            return Sequential(
                ResidualLayer(
                    dim_feature_in=self.dim_feature_in,
                    dim_feature_out=self.dim_feature_in,
                    activation_fn=self.activation_fn,
                    activation_params=self.activation_params,
                    **self.head_params,
                ),
                DenseLayer(
                    dim_feature_in=self.dim_feature_in,
                    dim_feature_out=dim_out,
                    shallow_ensemble_size=1,
                    **self.head_params,
                ),
            )
        if self.head_type == "residual_mlp":
            return ResidualMLP(
                dim_feature_in=self.dim_feature_in,
                dim_feature_out=dim_out,
                shallow_ensemble_size=1,
                activation_fn=self.activation_fn,
                activation_params=self.activation_params,
                **self.head_params,
            )
        raise ValueError(f"Unknown head_type: {self.head_type}")

    def _sample(self, atom_sphere_feature: Tensor) -> Tensor:
        """Return (N, S, C) samples from (N, num_coeff, C)."""
        if atom_sphere_feature.ndim != 3:
            raise ValueError(
                f"atom_sphere_feature must be (N, coeff, C), got {tuple(atom_sphere_feature.shape)}"
            )
        n, n_coeff, c = atom_sphere_feature.shape
        if n_coeff < self.num_coefficients:
            raise ValueError(
                f"atom_sphere_feature has {n_coeff} coeffs but lmax={self.lmax} needs "
                f"{self.num_coefficients}"
            )
        # Use leading coefficients for this lmax (single-resolution layout)
        feat = atom_sphere_feature[:, : self.num_coefficients, :]
        y = self.sphharm_weights.to(dtype=feat.dtype, device=feat.device)
        # (N, C, coeff) x (S, coeff) -> via einsum nac,sa->nsc
        return torch.einsum("nac,sa->nsc", feat, y)

    def _integrate(self, values: Tensor) -> Tensor:
        if self.integration_weights is None:
            return values.mean(dim=1)
        weights = self.integration_weights.to(values).view(1, -1, 1)
        return (values * weights).sum(dim=1)

    def get_output(self, atom_sphere_feature: Tensor) -> Dict[str, Tensor]:
        samples = self._sample(atom_sphere_feature)  # (N, S, C)
        n, s, c = samples.shape
        flat = samples.reshape(n * s, c)
        out: Dict[str, Tensor] = {}

        if self.scalar_head is not None:
            pred = self.scalar_head(flat).view(n, s, -1)
            pred = self._integrate(pred)  # (N, F)
            for i, name in enumerate(self.ordered_scalar_fields):
                out[name] = pred[:, i]

        points = self.sphere_points.to(dtype=samples.dtype, device=samples.device)
        for i, name in enumerate(self.ordered_vector_fields):
            # scalar per sample → (N, S, 1) then * direction
            sc = self.vector_heads[i](flat).view(n, s, 1)
            vec = self._integrate(sc * points.view(1, s, 3))  # (N, 3)
            out[name] = vec

        if self.keep_feature:
            # l=0 slice as atom_feature for downstream optional use
            out["atom_sphere_feature"] = atom_sphere_feature
            out["atom_feature"] = atom_sphere_feature[:, 0, :]
        return out
