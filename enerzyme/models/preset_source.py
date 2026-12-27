"""Construction provenance for optional inspection of named models.

Keep this independent of the recipe compiler. Ordinary native construction
must not lower a template or retain a second model or parameter tree.
"""

from hashlib import sha256


def _signature(core):
    # Detect stale template metadata, swapped module kinds and schedule edits.
    # Weight values, training mode, devices and runtime caches are deliberately
    # absent. This is a consistency guard, not a proof of the Python methods.
    def modules():
        for prefix in ("embed", "blocks", "head"):
            root = getattr(core, prefix, None)
            if root is not None:
                for name, child in root.named_modules():
                    if name.endswith("._frozen_cubic"):
                        from .mp.recipe.cubic import _SymmetricCubic

                        if type(child) is _SymmetricCubic:
                            continue
                    yield prefix, name, type(child).__module__, type(child).__qualname__

    key = (type(core).__qualname__, getattr(core, "architecture", None), tuple(core.schedule),
           getattr(core, "requires", None), tuple(modules()), getattr(core, "block_recipe", None))
    return sha256(repr(key).encode()).digest()


def record_recipe(core):
    """Bind a standalone program to the module types installed by lowering."""
    core._recipe_signature = _signature(core)


def matches_recipe(core):
    return getattr(core, "_recipe_signature", None) == _signature(core)


def record_source(core, preset, cutoff):
    backend = "recipe" if hasattr(core, "block_recipe") else "native"
    core._preset_source = preset, backend, cutoff, _signature(core)


def checked_source(core):
    preset, backend, cutoff, expected = core._preset_source
    if _signature(core) != expected:
        raise ValueError("The named Core, schedule or recipe binding changed after construction.")
    if (backend == "recipe") != hasattr(core, "block_recipe"):
        raise ValueError("The selected backend disagrees with the named Core.")
    return preset, backend, cutoff
