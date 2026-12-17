"""Learned distance transforms and expert weights for ordered atom pairs."""

import math

import torch
from torch import Tensor
from torch.nn import Embedding, Linear, Module


def bilinear(left: Tensor, right: Tensor, weight: Tensor) -> Tensor:
    """Contract a pair of scalar channel vectors with a learned weight per output."""
    if not left.shape[0]:
        # No directed paths. Keep the unused weights disconnected.
        return left.new_empty((0, weight.shape[0]))
    return torch.einsum("wj,wl,ijl->wi", left, right, weight)


def expert_sum(features: Tensor, gates: Tensor) -> Tensor:
    """Mix contiguous expert vectors using one weight per expert and row."""
    grouped = features.unflatten(-1, (gates.shape[1], features.shape[1] // gates.shape[1]))
    return (grouped * gates.unsqueeze(-1)).sum(dim=1)


class SpeciesMixture(Module):
    """Softmax weights over ``num_basis`` experts from the two endpoints.

    The source and target maps start near zero, so the mixture begins at
    the bias of the logit layer. That matches the released embedding tables,
    which are drawn from ``U(-1e-4, 1e-4)``.
    """

    def __init__(self, dim_embedding: int, embedding_size: int, num_basis: int) -> None:
        super().__init__()
        self.source = Linear(int(dim_embedding), int(embedding_size), bias=False)
        self.target = Linear(int(dim_embedding), int(embedding_size), bias=False)
        self.logits = Linear(2 * int(embedding_size), int(num_basis))
        torch.nn.init.uniform_(self.source.weight, -1e-4, 1e-4)
        torch.nn.init.uniform_(self.target.weight, -1e-4, 1e-4)

    def forward(
        self,
        atom_embedding: Tensor,
        idx_source: Tensor,
        idx_target: Tensor,
    ) -> Tensor:
        if idx_source.numel() == 0:
            return atom_embedding.new_zeros((0, self.logits.out_features))
        source = self.source(atom_embedding[idx_source])
        target = self.target(atom_embedding[idx_target])
        return torch.softmax(self.logits(torch.cat((source, target), dim=-1)), dim=-1)


def factor_species_gates(layer, atom_embedding: Tensor, idx_source: Tensor, idx_target: Tensor) -> Tensor:
    """Split the final affine map into two node contributions before gathering."""
    from .gather_projection import project_gathered_rows
    from .guards import can_inline

    if (type(layer) is not SpeciesMixture or not can_inline(layer)
            or any(type(m) is not Linear or not can_inline(m)
                   for m in (layer.source, layer.target, layer.logits))):
        from ..fusion_cost import declined

        declined("recipe_contractions")
        return layer(atom_embedding, idx_source, idx_target)
    if idx_source.numel() == 0:
        return layer(atom_embedding, idx_source, idx_target)
    logits = project_gathered_rows(
        layer.logits, layer.source(atom_embedding), layer.target(atom_embedding), idx_source, idx_target
    )
    return torch.softmax(logits, dim=-1)


def _reject_atomic_numbers(za: Tensor, span: int) -> None:
    """Require every atomic number to index the species-pair table."""
    if torch.compiler.is_compiling():
        torch._assert_async(((za >= 0) & (za < span)).all(), f"atomic numbers must lie in 0..max_Za ({span - 1})")
        return
    if za.numel() == 0:
        return
    low = int(za.min())
    high = int(za.max())
    if low < 0 or high >= span:
        raise ValueError(
            f"atomic numbers must lie in 0..max_Za ({span - 1}), "
            f"got min {low} and max {high}"
        )


class PairDistanceScale(Module):
    """Per-species-pair gain and offset applied before the Gaussian expansion.

    The gain lies in ``[1 / scale_max, scale_max]``. Both tables start near
    zero, so the gain starts at 1 and the offset starts at 0.
    """

    def __init__(self, max_Za: int, scale_max: float) -> None:
        super().__init__()
        if float(scale_max) <= 0:
            raise ValueError(f"distance_scale_max must be positive, got {scale_max}")
        self.span = int(max_Za) + 1
        self.scale_max = float(scale_max)
        self.log_scale = math.log(self.scale_max)
        self.gain = Embedding(self.span * self.span, 1)
        self.offset = Embedding(self.span * self.span, 1)
        torch.nn.init.uniform_(self.gain.weight, -1e-4, 1e-4)
        torch.nn.init.uniform_(self.offset.weight, -1e-4, 1e-4)

    def forward(self, distance: Tensor, za_source: Tensor, za_target: Tensor) -> Tensor:
        _reject_atomic_numbers(za_source, self.span)
        _reject_atomic_numbers(za_target, self.span)
        index = za_source.long() * self.span + za_target.long()
        raw = 2.0 * torch.sigmoid(self.gain(index).view(-1)) - 1.0
        gain = torch.exp(self.log_scale * raw)
        offset = self.offset(index).view(-1)
        return gain * distance + offset
