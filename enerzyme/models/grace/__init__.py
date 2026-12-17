"""Graph Atomic Cluster Expansion (GRACE).

Lysogorskiy, Bochkarev, and Drautz, arXiv:2508.17936 (2025), and
Bochkarev, Lysogorskiy, and Drautz, Phys. Rev. X 14, 021036 (2024).

The Core maps chemical embeddings and radial gates to invariant ACE densities.
``RandomAtomEmbedding`` and ``GRACERadial`` supply the inputs. ``GRACEEnergyReadout``
or ``SimpleReadout`` converts densities to energies.
"""

from .defaults import DEFAULT_BUILD_PARAMS, DEFAULT_LAYER_PARAMS
from .presets import PAPER_PRESETS

__all__ = [
    "DEFAULT_BUILD_PARAMS",
    "DEFAULT_LAYER_PARAMS",
    "PAPER_PRESETS",
]
