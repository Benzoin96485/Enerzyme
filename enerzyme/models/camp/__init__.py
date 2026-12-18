"""Cartesian Atomic Moment Potential (CAMP).

Wen, Huang, Dai, and Adhikari, npj Computational Materials 11, 128 (2025),
doi:10.1038/s41524-025-01623-4.

The Core consumes atom embeddings, radial path weights and a radius graph.
``RandomAtomEmbedding``, ``CAMPRadial`` and ``CAMPEnergyReadout`` provide the
inputs and the per-layer scalar heads.
"""

from .defaults import DEFAULT_BUILD_PARAMS, DEFAULT_LAYER_PARAMS
from .presets import PAPER_PRESETS

__all__ = [
    "DEFAULT_BUILD_PARAMS",
    "DEFAULT_LAYER_PARAMS",
    "PAPER_PRESETS",
]
