"""Construction provenance for optional inspection of named models.

Keep this independent of the recipe compiler. Ordinary native construction
must not lower a template or retain a second model or parameter tree.
"""

from hashlib import sha256
from types import BuiltinFunctionType, FunctionType


def _settings(module):
    # Keep public configuration, including function-valued activations.
    # Do not run arbitrary callables, access properties or copy parameters.
    for key, value in vars(module).items():
        # The execution policy can independently widen floating-point
        # reductions without changing the real-arithmetic source.
        if key.startswith("_") or key in ("training", "preserve_fp64"):
            continue
        if type(value) in (str, bool, float, int):
            yield key, value
        elif type(value) in (FunctionType, BuiltinFunctionType):
            yield key, (value.__module__, value.__qualname__)


def _modules(core):
    for prefix in ("embed", "blocks", "head"):
        root = getattr(core, prefix, None)
        if root is None:
            continue
        for name, child in root.named_modules():
            if name.endswith("._frozen_cubic"):
                from .mp.recipe.cubic import _SymmetricCubic

                if type(child) is _SymmetricCubic:
                    continue
            yield prefix, name, child


def _signature(core):
    # A bias added to an otherwise identical map can reopen a closed gate.
    # Check presence, not trainability, device or weight values.
    aliases = {}
    if getattr(core, "precision_spans", ()):
        from torch.nn import Linear

        from .mp.precision_core import _WideProjection

        # Local widening preserves the affine map. program_signature
        # still identifies its particular arithmetic for calibration.
        aliases[_WideProjection] = Linear

    modules = []
    for prefix, name, m in _modules(core):
        cls = aliases.get(type(m), type(m))
        parameters = tuple(k for k, p in m._parameters.items() if p is not None)
        modules.append((prefix, name, cls.__module__, cls.__qualname__, parameters))
    key = (type(core).__qualname__, getattr(core, "architecture", None), tuple(core.schedule),
           getattr(core, "requires", None), tuple(modules), getattr(core, "block_recipe", None))
    return sha256(repr(key).encode()).digest()


def _settings_digest(core):
    # Radii and propagation switches can live outside state_dict. This
    # detects common edits, without attempting to prove Python methods.
    settings = tuple(sorted(_settings(m)) for _, _, m in _modules(core))
    return sha256(repr(settings).encode()).digest()


def matches_settings(core):
    return getattr(core, "_source_settings", None) == _settings_digest(core)


def record_recipe(core):
    """Bind a standalone program to the module types installed by lowering."""
    core._recipe_signature = _signature(core)
    core._source_settings = _settings_digest(core)


def matches_recipe(core):
    return getattr(core, "_recipe_signature", None) == _signature(core) and matches_settings(core)


def record_source(core, preset, cutoff):
    backend = "recipe" if hasattr(core, "block_recipe") else "native"
    core._preset_source = preset, backend, cutoff, _signature(core)
    core._source_settings = _settings_digest(core)


def checked_source(core, *, check_settings=True):
    preset, backend, cutoff, expected = core._preset_source
    if _signature(core) != expected or (check_settings and not matches_settings(core)):
        raise ValueError("The named Core, schedule or recipe binding changed after construction.")
    if (backend == "recipe") != hasattr(core, "block_recipe"):
        raise ValueError("The selected backend disagrees with the named Core.")
    return preset, backend, cutoff
