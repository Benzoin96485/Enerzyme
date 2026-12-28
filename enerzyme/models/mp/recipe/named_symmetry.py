"""Specialize registered source contracts to live native and bound Cores.

The preset adapters are trusted source definitions. Their typed template
can have more (or fewer) steps than the schedule of native modules.
"""

from copy import copy
from types import MethodType

import torch

from ...preset_source import checked_source
from .bind import BINDINGS, bind_recipe_blocks


def _inspection_copy(core):
    """Isolate module installation while retaining aliases and read-only tensors.

    Some native layers own non-picklable ScriptFunctions. No parameter copy,
    reconstruction from defaults, or model forward is needed.
    """
    copies = {}

    def visit(module):
        if module is None or isinstance(module, (torch.jit.ScriptModule, torch.fx.GraphModule)):
            return module
        if id(module) not in copies:
            clone = copies[id(module)] = copy(module)
            # A cached method must still refer to its own module. Preserve
            # the actual function and any foreign binding for verification.
            for key, value in vars(module).items():
                if isinstance(value, MethodType) and value.__self__ is module:
                    vars(clone)[key] = MethodType(value.__func__, clone)
            clone._parameters = module._parameters.copy()
            clone._buffers = module._buffers.copy()
            clone._non_persistent_buffers_set = module._non_persistent_buffers_set.copy()
            clone._modules = {name: visit(child) for name, child in module._modules.items()}
        return copies[id(module)]

    result = visit(core)
    result.schedule = core.schedule.copy()
    return result


def _adapter_view(core, *, check_settings=True):
    preset, backend, cutoff = checked_source(core, check_settings=check_settings)
    if preset not in BINDINGS:
        raise ValueError(f"No native source contract for {preset}.")
    if backend == "native":
        # Use the existing adapters on an isolated module tree. They specialize
        # options and paths from the supplied model, including shared weights.
        with torch.random.fork_rng(devices=[]):
            projected = _inspection_copy(core)
            bind_recipe_blocks(projected, preset, cutoff=cutoff)
    else:
        projected = core
    binding = projected.block_recipe
    if binding["preset"] != preset or binding["schedule"] != core.schedule:
        raise ValueError("The specialized schedule differs from the named Core.")
    return projected, preset, backend, cutoff


def specialize(core):
    # analyze_model checks settings after the specific wiring rules, so
    # it can name the changed physical operator or feature assignment.
    projected, preset, backend, cutoff = _adapter_view(core, check_settings=False)
    binding = projected.block_recipe
    spec = binding["template"]
    if preset == "xpainn":
        from .packed_symmetry import named

        named(core, spec)
    convention = core.requires.edge_convention
    # TACEEmbed packs (receiver, sender). The interaction uses the
    # first endpoint as j and the second as i (bind_cluster).
    expected = "swap" if preset == "tace" and convention == "receiver_i" else convention
    if spec["edge_convention"] != expected:
        raise ValueError("The specialized edge convention differs from the named Core.")
    if "step" in spec["blocks"] and spec["schedule"] == ["step"]:
        # Homogeneous templates represent one invocation. NewtonNet can
        # interleave native normalization steps with these interactions.
        steps = [i for i in core.schedule if i in binding["bound_blocks"]]
        spec = dict(spec, schedule=["step"] * len(steps))
    return binding, spec, dict(preset=preset, backend=backend, schedule=list(core.schedule),
                               edge_convention=convention, bound_blocks=list(binding["bound_blocks"]))


def owners(binding, spec):
    """Map source invocations to all their native owners, including taps."""
    stages = binding.get("stages", {})
    paths = {}
    for stage in stages.values():
        paths.setdefault(stage["source"], []).append(stage["owner"])
    for family in ("interaction_ports", "irreps_ports"):
        if family not in binding:
            continue
        for index, key in zip(binding["bound_blocks"], binding[family], strict=True):
            paths.setdefault(binding.get("interaction_program", key), []).append(f"blocks.{index}")
    if "embedding_program" in binding:
        paths.setdefault(binding["embedding_program"], []).append("embed")
    if spec["schedule"] == ["step"] * len(spec["schedule"]):
        return [[f"blocks.{i}"] for i in binding["schedule"] if i in binding["bound_blocks"]]
    result = [list(dict.fromkeys(paths.get(name, ()))) for name in spec["schedule"]]
    # A native embedding or head may produce several boundary values without
    # installing an FX stage. Never assign an unmapped interior invocation.
    linked = [i for i, group in enumerate(result) if group]
    if linked and "embedding_bindings" in binding:
        for i in range(linked[0]):
            result[i] = ["embed"]
    if linked and "head_bindings" in binding:
        for i in range(linked[-1] + 1, len(result)):
            result[i] = ["head"]
    return result
