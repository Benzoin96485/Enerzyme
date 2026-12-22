"""Enerzyme neural interatomic potentials."""

from .certification import certify, certify_frames

__all__ = ["certify", "certify_frames", "compile_rotation_precision", "apply_rotation_precision"]


def __getattr__(name):
    if name in ("compile_rotation_precision", "apply_rotation_precision"):
        from .models.mp import rotation_precision

        return getattr(rotation_precision, name)
    raise AttributeError(name)
