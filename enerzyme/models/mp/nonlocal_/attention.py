"""Euclidean Fast Attention module (invariant L=0 path)."""

from __future__ import annotations

import math
from typing import Optional

import torch
from torch import Tensor
from torch.nn import Linear, Module

from ..equivariant.s2.lebedev import (
    LEBEDEV_FREQUENCY_LOOKUP,
    available_lebedev_nums,
    lebedev_tensors,
    recommend_max_frequency,
)
from .rope import frequency_init, isotropic_efa_aggregate, linear_efa_aggregate


@torch.compiler.assume_constant_result
def _cpu_grid(order: int, dtype: torch.dtype):
    return lebedev_tensors(order, device=torch.device("cpu"), dtype=dtype)


def validate_efa_aggregate(
    num_features_qk: int,
    *,
    lebedev_num: int = 146,
    max_frequency: Optional[float] = None,
    max_length: float = 10.0,
    integration: str = "lebedev",
) -> None:
    """Check a projection-free EFA configuration without allocating a module."""
    if type(num_features_qk) is not int or num_features_qk <= 0 or num_features_qk % 2:
        raise ValueError("num_features_qk must be a positive even integer")
    if integration not in ("lebedev", "isotropic"):
        raise ValueError("integration must be 'lebedev' or 'isotropic'")
    if type(lebedev_num) is not int or lebedev_num not in available_lebedev_nums():
        raise ValueError(f"lebedev_num={lebedev_num!r} must be one of {available_lebedev_nums()}")
    if max_frequency is None:
        if lebedev_num not in LEBEDEV_FREQUENCY_LOOKUP:
            raise ValueError(f"lebedev_num={lebedev_num} requires an explicit max_frequency")
    elif type(max_frequency) not in (int, float) or not math.isfinite(max_frequency) or max_frequency < 0:
        raise ValueError("max_frequency must be finite and nonnegative")
    if type(max_length) not in (int, float) or not math.isfinite(max_length) or max_length <= 0:
        raise ValueError("max_length must be finite and positive")


class _EuclideanAttentionKernel(Module):
    """Keep the original frequency and grid names on the owning attention module."""

    def _configure_grid(self, lebedev_num: int, max_frequency: Optional[float], max_length: float,
                        integration: str) -> None:
        validate_efa_aggregate(self.num_features_qk, lebedev_num=lebedev_num, max_frequency=max_frequency,
                               max_length=max_length, integration=integration)
        self.integration = integration
        self.lebedev_num = int(lebedev_num)
        self.max_length = float(max_length)
        if max_frequency is None:
            max_frequency = recommend_max_frequency(self.lebedev_num)
        self.max_frequency = float(max_frequency)

    def _register_tables(self, *, trainable: bool) -> None:
        freqs = frequency_init(
            self.num_features_qk, self.max_frequency, self.max_length
        )
        if trainable:
            self.frequencies = torch.nn.Parameter(freqs)
        else:
            self.register_buffer("frequencies", freqs, persistent=True)

        # Load the quadrature outside any transformed forward. Widening a grid
        # requires its original coefficients rather than rounded low-precision values.
        if self.integration == "isotropic":
            grid_u, grid_w = freqs.new_empty((0, 3)), freqs.new_empty(0)
        else:
            grid_u, grid_w = lebedev_tensors(self.lebedev_num, device=freqs.device, dtype=freqs.dtype)
        self.register_buffer("_grid_u", grid_u, persistent=False)
        self.register_buffer("_grid_w", grid_w, persistent=False)

    def _apply(self, fn, recurse=True):
        previous_dtype = self._grid_u.dtype
        super()._apply(fn, recurse)
        if self.integration == "lebedev" and torch.finfo(self._grid_u.dtype).bits > torch.finfo(previous_dtype).bits:
            tables = lebedev_tensors(
                self.lebedev_num, device=self._grid_u.device, dtype=self._grid_u.dtype
            )
            # A caller may supply a custom grid or weights. Only recover
            # coefficients whose previous rounding pattern is canonical.
            for name, exact in zip(("_grid_u", "_grid_w"), tables, strict=True):
                current = getattr(self, name)
                if current.shape == exact.shape and not current.requires_grad:
                    canonical = (current == exact.to(previous_dtype).to(current.dtype)).all()
                    setattr(self, name, torch.where(canonical, exact, current))
        return self

    def _aggregate(
        self, q: Tensor, k: Tensor, v: Tensor, positions: Tensor,
        batch_seg: Tensor, num_graphs: Optional[int], *, reference: Tensor,
    ) -> Tensor:
        # Under autocast the native projections can have a different dtype
        # from their input. The original feature tensor determines the grid.
        if self.integration == "isotropic":
            return isotropic_efa_aggregate(
                q, k, v, positions.to(dtype=reference.dtype), self.frequencies.to(dtype=reference.dtype), batch_seg,
            )
        if self._grid_u.dtype == reference.dtype:
            grid_u, grid_w = self._grid_u, self._grid_w
        else:
            grid_u, grid_w = _cpu_grid(self.lebedev_num, reference.dtype)
        return linear_efa_aggregate(
            q,
            k,
            v,
            positions.to(dtype=reference.dtype),
            self.frequencies.to(dtype=reference.dtype),
            grid_u.to(reference.device),
            grid_w.to(reference.device),
            batch_seg,
            num_graphs=num_graphs,
        )


class EuclideanAttentionAggregate(_EuclideanAttentionKernel):
    """EFA on explicit scalar Q, K and V tensors without learned projections.

    Q and K have shape ``[N, num_features_qk]``. V and the output have shape
    ``[N, F_v]``. Supply ``num_graphs`` when tracing to avoid reading the
    largest molecule id from the device.
    """

    def __init__(
        self,
        num_features_qk: int,
        *,
        lebedev_num: int = 146,
        max_frequency: Optional[float] = None,
        max_length: float = 10.0,
        integration: str = "lebedev",
    ) -> None:
        super().__init__()
        self.num_features_qk = num_features_qk
        self._configure_grid(lebedev_num, max_frequency, max_length, integration)
        self._register_tables(trainable=False)

    def forward(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        positions: Tensor,
        batch_seg: Tensor,
        num_graphs: Optional[int] = None,
    ) -> Tensor:
        if q.ndim != 2 or q.shape[1] != self.num_features_qk or k.shape != q.shape:
            raise ValueError(f"q and k must both have shape [N, {self.num_features_qk}]")
        n = q.shape[0]
        if v.ndim != 2 or v.shape[0] != n or v.shape[1] == 0:
            raise ValueError("v must have shape [N, F_v] with F_v > 0")
        if positions.shape != (n, 3) or batch_seg.shape != (n,):
            raise ValueError("positions and batch_seg must have shapes [N, 3] and [N]")
        if num_graphs is not None and (
            type(num_graphs) is not int or num_graphs < 0 or (num_graphs == 0 and n != 0)
        ):
            raise ValueError("num_graphs must be a nonnegative integer and positive for nonempty inputs")
        return self._aggregate(q, k, v, positions, batch_seg, num_graphs, reference=q)


class EuclideanFastAttention(_EuclideanAttentionKernel):
    """Geometry-aware nonlocal attention (scalar features).

    Default Lebedev integration scales linearly for a fixed grid. The
    optional isotropic spherical average uses a quadratic pair kernel.

    Contract (Enerzyme / cross-architecture)::

        features:   [N, F_in]
        positions:  [N, 3]   (absolute ``Ra``; must allow force autograd)
        batch_seg:  [N]      (molecule id)

        -> [N, F_v]   (or ``num_features_v``; default ``F_in``)

    Does **not** apply residual MLPs; see :class:`EFABlock` for the full plug-in.
    """

    def __init__(
        self,
        dim_features: int,
        *,
        num_features_qk: Optional[int] = None,
        num_features_v: Optional[int] = None,
        lebedev_num: int = 146,
        max_frequency: Optional[float] = None,
        max_length: float = 10.0,
        parametrized: bool = True,
        frequencies_trainable: bool = False,
        integration: str = "lebedev",
    ) -> None:
        super().__init__()
        self.dim_features = int(dim_features)
        self.num_features_qk = (
            self.dim_features if num_features_qk is None else int(num_features_qk)
        )
        self.num_features_v = (
            self.dim_features if num_features_v is None else int(num_features_v)
        )
        if self.num_features_qk % 2 != 0:
            raise ValueError(
                f"num_features_qk must be even, got {self.num_features_qk}"
            )
        self._configure_grid(lebedev_num, max_frequency, max_length, integration)
        self.parametrized = bool(parametrized)
        self.frequencies_trainable = bool(frequencies_trainable)

        if self.parametrized:
            self.proj_q = Linear(self.dim_features, self.num_features_qk, bias=False)
            self.proj_k = Linear(self.dim_features, self.num_features_qk, bias=False)
            self.proj_v = Linear(self.dim_features, self.num_features_v, bias=False)
        elif (
            num_features_qk is not None and num_features_qk != self.dim_features
        ) or (num_features_v is not None and num_features_v != self.dim_features):
            raise ValueError(
                "Down-projections require parametrized=True"
            )

        self._register_tables(trainable=self.frequencies_trainable)

    def forward(
        self,
        features: Tensor,
        positions: Tensor,
        batch_seg: Tensor,
        num_graphs: Optional[int] = None,
    ) -> Tensor:
        if features.ndim != 2:
            raise ValueError(
                f"EFA expects scalar features [N, F], got {tuple(features.shape)}"
            )
        n = features.shape[0]
        if positions.shape[0] != n or batch_seg.shape[0] != n:
            raise ValueError(
                "features, positions, and batch_seg must share atom dimension N"
            )
        if self.parametrized:
            q = self.proj_q(features)
            k = self.proj_k(features)
            v = self.proj_v(features)
        else:
            q = k = v = features
        return self._aggregate(q, k, v, positions, batch_seg, num_graphs, reference=features)
