"""E2Former: efficient E(3)-equivariant transformer with Wigner-6j tensor products.

Li et al., NeurIPS 2025 Spotlight (arXiv:2501.19216).
E2Former-V2: Huang et al., arXiv:2601.16622 (SO2/EAAS + optional Triton).
E2Former-V3: Peng et al., arXiv:2611.27111 (atom-role-aware Standard and Flash).
E2Former-LSR: Wang et al., arXiv:2601.03774 (fragment long-range).
Adapted from https://github.com/liyy2/E2Former and
https://github.com/IQuestLab/UBio-MolFM (MIT).
"""

from .defaults import DEFAULT_BUILD_PARAMS, DEFAULT_LAYER_PARAMS
from .lsr import (
    DEFAULT_BUILD_PARAMS as LSR_DEFAULT_BUILD_PARAMS,
    DEFAULT_LAYER_PARAMS as LSR_DEFAULT_LAYER_PARAMS,
)
from .v2 import (
    DEFAULT_BUILD_PARAMS as V2_DEFAULT_BUILD_PARAMS,
    DEFAULT_LAYER_PARAMS as V2_DEFAULT_LAYER_PARAMS,
)

__all__ = [
    "DEFAULT_BUILD_PARAMS",
    "DEFAULT_LAYER_PARAMS",
    "LSR_DEFAULT_BUILD_PARAMS",
    "LSR_DEFAULT_LAYER_PARAMS",
    "V2_DEFAULT_BUILD_PARAMS",
    "V2_DEFAULT_LAYER_PARAMS",
]
