"""Channel-aligned Clebsch–Gordan products and the GRACE recursion.

GRACE builds many-body basis functions by a sparse product
(Bochkarev, Lysogorskiy, Drautz, Phys. Rev. X 14, 021036, 2024): a linear
mix reduces the radial/embedding channels, then each output channel is the
Clebsch–Gordan product of that same channel on the two operands (e3nn
connection ``uuu``). The published recursion is

* order 2: ``A ⊗ A``
* order 3: ``(A ⊗ A) ⊗ A``
* order 4: ``(A ⊗ A) ⊗ (A ⊗ A)``

with a per-order angular cutoff. This is an original PyTorch implementation
of that contraction. It does not import or vendor TensorPotential.
"""

from __future__ import annotations

from typing import List, Optional, Sequence

import torch
from torch import Tensor
from torch.nn import Linear, Module, ModuleList, Parameter

from .cg import exchange_groups, pair_groups, tower_paths, wigner_3j
from .degree_blocks import (
    cg_scale,
    clip_lmax,
    rms_norm,
    truncate_features,
)


class OrderSpec:
    """One product order: output channels, output ``Lmax``, optional input clip."""

    def __init__(
        self, channels: int, lmax: int, lmax_in: Optional[int] = None
    ) -> None:
        if channels < 1:
            raise ValueError(f"channels must be >= 1, got {channels}")
        if lmax < 0:
            raise ValueError(f"lmax must be >= 0, got {lmax}")
        if lmax_in is not None and lmax_in < 0:
            raise ValueError(f"lmax_in must be >= 0, got {lmax_in}")
        self.channels = int(channels)
        self.lmax = int(lmax)
        self.lmax_in = None if lmax_in is None else int(lmax_in)

    def __repr__(self) -> str:
        return (
            f"OrderSpec(channels={self.channels}, lmax={self.lmax}, "
            f"lmax_in={self.lmax_in})"
        )


class DegreeMix(Module):
    """Independent linear mix of each degree, optional per-atom RMS."""

    def __init__(
        self,
        lmax: int,
        channels_in: int,
        channels_out: int,
        *,
        normalize: bool = True,
        epsilon: float = 1e-6,
    ) -> None:
        super().__init__()
        self.lmax = int(lmax)
        self.channels_in = int(channels_in)
        self.channels_out = int(channels_out)
        self.normalize = bool(normalize)
        self.epsilon = float(epsilon)
        self.linears = ModuleList(
            [
                Linear(self.channels_in, self.channels_out, bias=False)
                for _ in range(self.lmax + 1)
            ]
        )

    def forward(self, blocks: Sequence[Tensor]) -> List[Tensor]:
        if len(blocks) < self.lmax + 1:
            raise ValueError(
                f"DegreeMix lmax {self.lmax} received only {len(blocks) - 1}"
            )
        mixed: List[Tensor] = []
        for degree, linear in enumerate(self.linears):
            transformed = linear(blocks[degree].transpose(1, 2)).transpose(1, 2)
            if self.normalize:
                transformed = rms_norm(transformed, self.epsilon)
            mixed.append(transformed)
        return mixed


def _couple_channels(
    left: Tensor, right: Tensor, coefficients: Tensor, *, joint_contraction: bool = False
) -> Tensor:
    """Contract each (atom, channel) pair with its Clebsch–Gordan coefficients."""
    if joint_contraction:
        return torch.einsum("nci,ncj,ijm->ncm", left, right, coefficients)
    li, lj, lm = coefficients.shape
    if li == 1:
        return left * (right @ coefficients[0])
    if lj == 1:
        return (left @ coefficients[:, 0]) * right
    if lm == 1:
        return ((left @ coefficients[..., 0]) * right).sum(dim=-1, keepdim=True)
    if lm >= max(li, lj):
        pairs = left.unsqueeze(-1) * right.unsqueeze(-2)
        return pairs.flatten(-2) @ coefficients.flatten(0, 1)
    if li >= lj:
        projected = torch.einsum("nci,ijm->ncjm", left, coefficients)
        return torch.einsum("ncjm,ncj->ncm", projected, right)
    projected = torch.einsum("ncj,ijm->ncim", right, coefficients)
    return torch.einsum("ncim,nci->ncm", projected, left)


class SparseCGProduct(Module):
    """Channel-aligned Clebsch–Gordan product of two equivariant features.

    Both operands use ``channels`` copies of the natural-parity irreps
    ``0e + 1o + ...``. Output degrees run through ``Lmax``. Paths that violate
    the triangle rule are omitted. A learnable scalar multiplies each
    ``(l1, l2, L)`` path; paths that land on the same ``L`` are normalized by
    ``1/sqrt(n_paths)`` so the initial scale stays O(1).
    """

    def __init__(
        self, channels: int, lmax_left: int, lmax_right: int, Lmax: int
    ) -> None:
        super().__init__()
        self.channels = int(channels)
        self.lmax_left = int(lmax_left)
        self.lmax_right = int(lmax_right)
        self.Lmax = int(Lmax)
        paths = list(tower_paths(lmax_left, lmax_right, Lmax))
        counts = [0] * (self.Lmax + 1)
        for _, _, out in paths:
            counts[out] += 1
        if not paths:
            raise ValueError(
                f"no coupling paths for lmax=({lmax_left}, {lmax_right}) -> {Lmax}"
            )
        self.paths = paths
        norms = []
        for l1, l2, out in paths:
            norms.append(cg_scale(out) / math_sqrt(counts[out]))
        self.register_buffer("path_norm", torch.tensor(norms, dtype=torch.float32))
        self.path_weight = Parameter(torch.ones(len(paths)))
        for index, (l1, l2, out) in enumerate(paths):
            coefficients = wigner_3j(l1, l2, out)
            expected = (2 * l1 + 1, 2 * l2 + 1, 2 * out + 1)
            if tuple(coefficients.shape) != expected:
                raise RuntimeError(
                    f"wigner_3j({l1}, {l2}, {out}) shape {tuple(coefficients.shape)} "
                    f"!= {expected}"
                )
            self.register_buffer(f"cg_{index}", coefficients)

        direct = tuple((i, None) for i in range(len(paths)))
        exchange = exchange_groups(paths) if lmax_left == lmax_right else direct
        self._direct = tuple((entry,) for entry in direct)
        self._exchange = tuple((entry,) for entry in exchange)
        self._shared = pair_groups(paths, direct)
        self._shared_exchange = pair_groups(paths, exchange)

    def _apply(self, fn, recurse=True):
        # Widening rounded 3j tables leaves a component-dependent error even
        # in double precision. Restore only canonical tables. Checkpoints can
        # supply custom banks, including for a single exchange partner.
        previous = self.cg_0.dtype
        result = super()._apply(fn, recurse)
        if torch.finfo(self.cg_0.dtype).bits > torch.finfo(previous).bits:
            for index, path in enumerate(self.paths):
                name = f"cg_{index}"
                current = getattr(self, name)
                exact = wigner_3j(*path, dtype=current.dtype, device=current.device)
                canonical = (current == exact.to(previous).to(current.dtype)).all()
                setattr(self, name, torch.where(canonical, exact, current))
        return result

    def _coefficients(self, index, partner, reference, weight):
        coefficients = getattr(self, f"cg_{index}").to(reference)
        if partner is None:
            return coefficients
        # Fold the two small tensors before expanding over rows and
        # channels. Both coefficient banks remain live after a load.
        reverse = getattr(self, f"cg_{partner}").to(coefficients).transpose(0, 1)
        return torch.addcmul(
            coefficients * weight[index].to(coefficients), reverse, weight[partner].to(coefficients)
        )

    def forward(
        self, left: Sequence[Tensor], right: Sequence[Tensor],
        fold_exchange: bool = False, share_pairs: bool = False,
    ) -> List[Tensor]:
        if len(left) < self.lmax_left + 1 or len(right) < self.lmax_right + 1:
            raise ValueError("CG product received fewer degrees than it was built for")
        n_atoms = left[0].shape[0]
        channels = left[0].shape[1]
        if channels != self.channels or right[0].shape[1] != self.channels:
            raise ValueError(
                f"CG product channels {channels}, {right[0].shape[1]} != {self.channels}"
            )
        accumulated: List[Optional[Tensor]] = [None] * (self.Lmax + 1)
        weight = self.path_weight * self.path_norm.to(
            dtype=self.path_weight.dtype, device=self.path_weight.device
        )
        # Pass all three operands to einsum so it can select a contraction
        # order for the compiled CUDA force calculation.
        joint_contraction = (
            torch.compiler.is_compiling() and left[0].is_cuda and not self.training
        )
        if fold_exchange and (len(left) != len(right) or any(a is not b for a, b in zip(left, right))):
            raise ValueError("exchange contraction requires one shared input")
        if share_pairs:
            groups = self._shared_exchange if fold_exchange else self._shared
        else:
            groups = self._exchange if fold_exchange else self._direct
        for group in groups:
            index, partner = group[0]
            l1, l2, _ = self.paths[index]
            x, y = left[l1], right[l2]
            if len(group) == 1:
                coeff = self._coefficients(index, partner, x, weight)
                values = (_couple_channels(x, y, coeff, joint_contraction=joint_contraction),)
            else:
                # Flatten the common magnetic pair once, then project to
                # all its output slots in one matrix multiplication.
                banks = [self._coefficients(i, j, x, weight) for i, j in group]
                pairs = (x.unsqueeze(-1) * y.unsqueeze(-2)).flatten(-2)
                projected = pairs @ torch.cat(banks, -1).flatten(0, 1)
                values = projected.split([bank.size(-1) for bank in banks], -1)
            for (index, partner), coupled in zip(group, values):
                out = self.paths[index][2]
                if partner is None:
                    coupled = coupled * weight[index].to(dtype=coupled.dtype)
                if accumulated[out] is None:
                    accumulated[out] = coupled
                else:
                    accumulated[out] = accumulated[out] + coupled
        output: List[Tensor] = []
        for degree, block in enumerate(accumulated):
            if block is None:
                output.append(
                    left[0].new_zeros((n_atoms, channels, 2 * degree + 1))
                )
            else:
                output.append(block)
        return output


def math_sqrt(value: int) -> float:
    return value ** 0.5


class ProductLadder(Module):
    """Recursive GRACE products up to order 4."""

    def __init__(self, orders: Sequence[OrderSpec], *, epsilon: float = 1e-6) -> None:
        super().__init__()
        if not 1 <= len(orders) <= 4:
            raise ValueError(
                f"GRACE recursion supports 1 to 4 product orders, got {len(orders)}"
            )
        self.orders = list(orders)
        self.epsilon = float(epsilon)
        if len(orders) >= 2:
            left = clip_lmax(orders[0].lmax, orders[1].lmax_in)
            self.mix_pair = DegreeMix(
                left, orders[0].channels, orders[1].channels, epsilon=epsilon
            )
            self.prod_pair = SparseCGProduct(
                orders[1].channels, left, left, orders[1].lmax
            )
        if len(orders) >= 3:
            left = clip_lmax(orders[1].lmax, orders[2].lmax_in)
            right = clip_lmax(orders[0].lmax, orders[2].lmax_in)
            self.mix_triple_left = DegreeMix(
                left, orders[1].channels, orders[2].channels, epsilon=epsilon
            )
            self.mix_triple_right = DegreeMix(
                right, orders[0].channels, orders[2].channels, epsilon=epsilon
            )
            self.prod_triple = SparseCGProduct(
                orders[2].channels, left, right, orders[2].lmax
            )
        if len(orders) >= 4:
            left = clip_lmax(orders[1].lmax, orders[3].lmax_in)
            self.mix_quad = DegreeMix(
                left, orders[1].channels, orders[3].channels, epsilon=epsilon
            )
            self.prod_quad = SparseCGProduct(
                orders[3].channels, left, left, orders[3].lmax
            )

    def forward(self, atomic: Sequence[Tensor]) -> List[List[Tensor]]:
        built: List[List[Tensor]] = [list(atomic)]
        if len(self.orders) == 1:
            return built
        pair_in = self.mix_pair(truncate_features(atomic, self.mix_pair.lmax))
        pair = self.prod_pair(pair_in, pair_in)
        built.append(pair)
        if len(self.orders) >= 3:
            left = self.mix_triple_left(truncate_features(pair, self.mix_triple_left.lmax))
            right = self.mix_triple_right(
                truncate_features(atomic, self.mix_triple_right.lmax)
            )
            built.append(self.prod_triple(left, right))
        if len(self.orders) >= 4:
            quad_in = self.mix_quad(truncate_features(pair, self.mix_quad.lmax))
            built.append(self.prod_quad(quad_in, quad_in))
        return built
