"""Declarative message passing for Enerzyme's native Core and layer stack."""

from .core import build_recipe
from .ir import check_recipe, load_recipe
from .search import explain_rewrites
from .fixed import freeze_block, freeze_recipe
from .contractions import explain_contractions
from .symmetry import analyze_symmetry, require_symmetry

__all__ = [
    "analyze_symmetry",
    "build_recipe",
    "check_recipe",
    "explain_rewrites",
    "explain_contractions",
    "load_recipe",
    "require_symmetry",
    "freeze_block",
    "freeze_recipe",
]
