"""Enerzyme neural interatomic potentials."""

from .certification import certify, certify_frames

__all__ = ["assess", "certify", "certify_frames", "check_rotation_budgets", "compile_rotation_precision",
           "apply_rotation_precision", "rebuild_precision_tables"]


def __getattr__(name):
    if name == "assess":
        from .diagnostics.assessment import assess
        return assess
    if name == "rebuild_precision_tables":
        from .models.mp.precision_tables import rebuild_precision_tables
        return rebuild_precision_tables
    if name in ("check_rotation_budgets", "compile_rotation_precision", "apply_rotation_precision"):
        from .models.mp import rotation_precision

        return getattr(rotation_precision, name)
    raise AttributeError(name)
