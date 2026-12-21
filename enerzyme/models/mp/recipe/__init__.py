"""Declarative message passing for Enerzyme's native Core and layer stack."""

from .core import build_recipe
from .ir import check_recipe, load_recipe
from .search import explain_rewrites
from .continuity import explain_continuity
from .contacts import calibrate_continuity
from .fixed import freeze_block, freeze_recipe
from .contractions import explain_contractions

__all__ = [
    "build_recipe",
    "check_recipe",
    "explain_rewrites",
    "explain_contractions",
    "explain_continuity",
    "calibrate_continuity",
    "load_recipe",
    "freeze_block",
    "freeze_recipe",
]
