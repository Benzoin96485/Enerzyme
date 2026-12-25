"""Declarative message passing for Enerzyme's native Core and layer stack."""

from .core import build_recipe
from .ir import check_recipe, load_recipe
from .search import explain_rewrites
from .continuity import explain_continuity
from .contacts import calibrate_continuity
from .fixed import freeze_block, freeze_recipe
from .contractions import explain_contractions
from .symmetry import analyze_symmetry, require_symmetry, symmetry_obligations
from .derivatives import require_gradient_consistency, softmax_shift_bound
from .response import measure_force_response
from .roundoff import analyze_roundoff
from .preservation import analyze_rewrites, require_rewrites, verify_rewrite
from .search_preservation import analyze_search_space
from .rotation_bounds import compile_rotation_bounds
from .grid_response import measure_grid_response
from .precision_report import format_precision_report, measure_precision
from .rotation_risk import measure_rotation_risk, rotation_pairs

__all__ = [
    "analyze_symmetry",
    "analyze_rewrites",
    "analyze_roundoff",
    "analyze_search_space",
    "require_rewrites",
    "verify_rewrite",
    "build_recipe",
    "check_recipe",
    "compile_rotation_bounds",
    "explain_rewrites",
    "explain_contractions",
    "explain_continuity",
    "calibrate_continuity",
    "load_recipe",
    "measure_force_response",
    "measure_grid_response",
    "measure_precision",
    "measure_rotation_risk",
    "rotation_pairs",
    "format_precision_report",
    "require_symmetry",
    "require_gradient_consistency",
    "softmax_shift_bound",
    "symmetry_obligations",
    "freeze_block",
    "freeze_recipe",
]
