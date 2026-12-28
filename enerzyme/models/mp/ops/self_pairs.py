"""Self pairs and unit directions shared by TorchMD-Net-style cores.

TorchMD-Net's neighbor list includes a self pair (``loop=True``) and stores
the displacement from the attention receiver toward the sender. Enerzyme's
shared neighbor list omits the self pair. Complete the geometry before
radial expansion when possible, or extend a supplied basis on direct calls.
"""

from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor
from torch.nn import Module


class SelfPairInput:
    """Keep the native embedding switch in sync with its bound range layer."""

    @property
    def include_self(self):
        return self._include_self

    @include_self.setter
    def include_self(self, value):
        self._include_self = bool(value)
        if self._self_pair_layer:
            self._self_pair_layer[0].include_self = self._include_self

    def bind_self_pairs(self, pre):
        from ...layers.geometry import RangeSeparationLayer
        from ...layers.rbf import ExpNormalSmearing
        from ...layers.atom_embedding import RandomAtomEmbedding

        # Custom edge transforms may expect the original neighbor list.
        if (len(pre) == 4 and type(pre[1]) is RangeSeparationLayer and type(pre[2]) is ExpNormalSmearing
                and type(pre[3]) is RandomAtomEmbedding and not pre[1].include_self):
            pre[1].enable_self_pairs()
            pre[1].include_self = self.include_self
            # Avoid registering the range module under a second state path.
            self._self_pair_layer = [pre[1]]


def unit_direction(vij: Tensor, dist: Tensor, *, eps: float = 1e-12) -> Tensor:
    """``vij / ||vij||``. A zero distance stays the zero vector.

    Self pairs and any exact contact keep a zero direction, so the quotient
    does not send a gradient through a zero-length edge.
    """
    length = dist.reshape(-1)
    # DistanceLayer regularizes the squared length, so an explicit
    # on-site pair can have positive length. Its spurious direction Jacobian
    # otherwise swamps ordinary forces before the two gathers cancel.
    positive = (length > 0) & (vij != 0).any(dim=-1)
    # Use a finite denominator even when eps underflows in half precision.
    denom = torch.where(positive, length.clamp_min(eps), 1.0)
    return torch.where(positive.unsqueeze(-1), vij / denom.unsqueeze(-1), torch.zeros_like(vij))


def self_pair_mask(n_atoms: int, idx_i: Tensor, idx_j: Tensor, vij: Tensor) -> Tensor:
    """Atoms with an on-site pair. Periodic images have nonzero displacement."""
    same = (idx_i == idx_j) & (vij == 0).all(dim=-1)
    # Filtering idx_i by a mask synchronizes CUDA and breaks graph capture.
    # Count in integers so repeated pairs and many off-site edges at one
    # atom give the same result in any order, including deterministic mode.
    counts = torch.zeros(n_atoms, dtype=torch.long, device=idx_i.device)
    counts.scatter_add_(0, idx_i.long().reshape(-1), same.long().reshape(-1))
    return counts != 0


def insert_missing_self_pairs(
    n_atoms: int,
    idx_i: Tensor,
    idx_j: Tensor,
    vij: Tensor,
    dist: Tensor,
    rbf: Tensor,
    window: Tensor,
    *,
    enabled: bool,
    radial_basis: Optional[Module],
    num_rbf: int,
    missing: Optional[Tensor] = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Append one ``r = 0`` pair for every atom that does not already have one.

    ``radial_basis`` must implement ``get_rbf``. The appended window is 1,
    which is the cosine cutoff at the origin. Atoms that already carry a
    self pair are left unchanged.
    """
    if not enabled or n_atoms == 0:
        return idx_i, idx_j, vij, dist, rbf, window
    if torch.compiler.is_compiling() or missing is None:
        present = self_pair_mask(n_atoms, idx_i, idx_j, vij)
        missing = (~present).nonzero(as_tuple=False).flatten()
    if not torch.compiler.is_compiling() and missing.numel() == 0:
        return idx_i, idx_j, vij, dist, rbf, window
    if radial_basis is None or not callable(getattr(radial_basis, "get_rbf", None)):
        message = (
            "include_self needs the pre-core radial basis "
            "(a layer that writes rbf and implements get_rbf). "
            "Call build(), or pass a self pair for every atom."
        )
        if torch.compiler.is_compiling():
            torch._assert_async(present.all(), message)
            return idx_i, idx_j, vij, dist, rbf, window
        raise RuntimeError(message)
    zeros = dist.new_zeros(missing.numel())
    self_rbf = radial_basis.get_rbf(zeros).to(dtype=rbf.dtype)
    if self_rbf.shape[-1] != int(num_rbf):
        raise ValueError(
            f"self-pair rbf width {self_rbf.shape[-1]} != num_rbf {num_rbf}"
        )
    self_window = window.new_ones(missing.numel())
    return (
        torch.cat((idx_i, missing)),
        torch.cat((idx_j, missing)),
        torch.cat((vij, vij.new_zeros(missing.numel(), 3))),
        torch.cat((dist, zeros)),
        torch.cat((rbf, self_rbf), dim=0),
        torch.cat((window, self_window)),
    )
