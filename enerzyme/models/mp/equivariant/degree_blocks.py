"""Channel-major spherical tensors grouped by degree.

Features are lists indexed by angular momentum ``l``. Entry ``l`` has shape
``[N, channels, 2l+1]`` in the e3nn real-spherical-harmonic ``m`` order
(``m = -l ... l``, channel-major). That is the layout produced by
:func:`enerzyme.models.mp.basis.angular.spherical_harmonics` with
``layout="e3nn"`` and by :func:`e3nn.o3.wigner_3j`.
"""

from __future__ import annotations

import math
from typing import List, Optional, Sequence

import torch
from torch import Tensor

from ..nn.norm import rms_normalize
from ..ops import scatter_sum


def rms_norm(features: Tensor, epsilon: float) -> Tensor:
    """Per-atom RMS over channels and ``m``. Zeros stay zero."""
    return rms_normalize(features, (1, 2), epsilon)


def scale_features(blocks: Sequence[Tensor], factor: Tensor) -> List[Tensor]:
    scale = factor.to(dtype=blocks[0].dtype, device=blocks[0].device)
    while scale.ndim < blocks[0].ndim:
        scale = scale.view(*scale.shape, *([1] * (blocks[0].ndim - scale.ndim)))
    return [block * scale for block in blocks]


def truncate_features(blocks: Sequence[Tensor], lmax: int) -> List[Tensor]:
    if lmax < 0:
        raise ValueError(f"lmax must be >= 0, got {lmax}")
    if lmax + 1 > len(blocks):
        raise ValueError(
            f"cannot keep l up to {lmax} from a feature with lmax {len(blocks) - 1}"
        )
    return list(blocks[: lmax + 1])


def scatter_blocks(
    blocks: Sequence[Tensor], index: Tensor, n_atoms: int
) -> List[Tensor]:
    """Sum edge features onto receiver atoms. ``index`` has one entry per edge."""
    return [
        scatter_sum(block, index, n_atoms)
        for block in blocks
    ]


def split_spherical_harmonics(harmonics: Tensor, lmax: int) -> List[Tensor]:
    """Split a packed ``[E, (lmax+1)^2]`` e3nn harmonic into per-degree blocks."""
    expected = (lmax + 1) ** 2
    if harmonics.shape[-1] != expected:
        raise ValueError(
            f"spherical harmonics width {harmonics.shape[-1]} != {(lmax + 1) ** 2}"
        )
    blocks: List[Tensor] = []
    offset = 0
    for degree in range(lmax + 1):
        width = 2 * degree + 1
        blocks.append(harmonics[:, offset : offset + width])
        offset += width
    return blocks


def modulate_harmonics(
    radial: Tensor, harmonics: Sequence[Tensor], weights: Optional[Tensor] = None,
) -> List[Tensor]:
    """Apply [edge, channel, degree] gates and optional [edge, channel] factors."""
    result: List[Tensor] = []
    for degree, block in enumerate(harmonics):
        gate = radial[:, :, degree].unsqueeze(-1)
        if weights is not None:
            gate = gate * weights.unsqueeze(-1)
        result.append(gate * block.unsqueeze(1))
    return result


def pack_features(blocks: Sequence[Tensor]) -> Tensor:
    """Pack ``[N, C, 2l+1]`` blocks into the e3nn channel-major vector."""
    # A zero-row edge list cannot infer a width from reshape(0, -1).
    return torch.cat([block.flatten(1) for block in blocks], dim=-1)


def zeros_like_degrees(
    reference: Tensor, n_atoms: int, channels: int, lmax: int
) -> List[Tensor]:
    return [
        reference.new_zeros((n_atoms, channels, 2 * degree + 1))
        for degree in range(lmax + 1)
    ]


def natural_parity(degree: int) -> int:
    """Parity of a polar spherical harmonic, ``(-1)^l``."""
    return 1 if degree % 2 == 0 else -1


def cg_scale(degree: int) -> float:
    """Component-normalization factor used with Wigner-3j contractions."""
    return math.sqrt(2 * degree + 1)


def clip_lmax(lmax: int, limit: Optional[int]) -> int:
    if limit is None:
        return int(lmax)
    return min(int(lmax), int(limit))
