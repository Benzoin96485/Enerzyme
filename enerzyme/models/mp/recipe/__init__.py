"""Declarative message passing. Load optional analyses only when called."""

from importlib import import_module


_EXPORTS = {
    "OperatorContract": "contracts",
    "analyze_dependencies": "dependencies",
    "contract_coverage": "contracts",
    "operator_contract": "contracts",
    "proof_obligations": "obligations",
    "analyze_rewrites": "preservation",
    "analyze_roundoff": "roundoff",
    "analyze_search_space": "search_preservation",
    "analyze_symmetry": "symmetry",
    "build_recipe": "core",
    "calibrate_continuity": "contacts",
    "check_recipe": "ir",
    "compile_rotation_bounds": "rotation_bounds",
    "explain_continuity": "continuity",
    "explain_contractions": "contractions",
    "explain_rewrites": "search",
    "format_precision_report": "precision_report",
    "freeze_block": "fixed",
    "freeze_recipe": "fixed",
    "load_recipe": "ir",
    "local_energy_forces": "locality",
    "measure_force_response": "response",
    "measure_grid_response": "grid_response",
    "measure_precision": "precision_report",
    "measure_rotation_risk": "rotation_risk",
    "prepare_frozen_products": "cubic",
    "require_center_local": "locality",
    "require_gradient_consistency": "derivatives",
    "require_rewrites": "preservation",
    "require_symmetry": "symmetry",
    "rotation_pairs": "rotation_risk",
    "softmax_shift_bound": "derivatives",
    "symmetry_obligations": "symmetry",
    "verify_rewrite": "preservation",
}

__all__ = list(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(name)
    value = getattr(import_module(f".{_EXPORTS[name]}", __name__), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()).union(__all__))
