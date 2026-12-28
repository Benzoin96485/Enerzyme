"""Opt-in changes of equiangular and Lebedev integration in typed grid paths.

Only s2_grid and its projections can move here. Their shared pointwise
channel maps keep the same parameters. Inspect the existing recipe and
bindings before touching the private FP64 copy. Check both plans against
the live tables, including shared grids and fused sampling after concat.
"""

from copy import deepcopy

import torch

from .equivariant.s2.grid import SO3Grid
from .equivariant.s2.lebedev import LEBEDEV_PRECISION_TO_NPOINTS, S2LebedevProjector, resolve_lebedev_precision
from .recipe.ir import _instructions, check_recipe
from .recipe.named_symmetry import owners, specialize
from .recipe.optimize import plan
from .recipe.spherical import _GridMap
from .recipe.spherical_symmetry import checked_tables


def _change(spec, programs, order):
    """Retain or increase each axis. Use antipodal pairs on newly extended longitudes."""
    size = 2 * (order // 2 + 1)
    updated = deepcopy(spec)
    changes = []
    for block, program in programs.items():
        ops = {op.name: op for op in program.ops if op.kind == "s2_grid"}
        if not ops:
            continue
        for _, line in _instructions(updated["blocks"][block]["ops"], spec["schema"]):
            if line[1] != "s2_grid":
                continue
            node = ops[line[0]]
            literal = node.literal
            if literal.get("quadrature") == "lebedev":
                before = literal.get("precision", resolve_lebedev_precision(program.sphere.lmax))
                after = next((p for p in sorted(LEBEDEV_PRECISION_TO_NPOINTS) if p >= max(before, order)), None)
                if after is None:
                    raise ValueError(f"No packaged Lebedev rule reaches order {order}.")
                key = "precision"
            else:
                before = literal["resolution"]
                after = [max(n, size) for n in before]
                key = "resolution"
            if before != after:
                line[-1] = {**line[-1], key: after}
                changes.append(dict(block=block, operation=node.name, option=key, before=before, after=after))
    return updated, changes


def _sections(model, binding, spec, original, updated):
    """Yield actual modules after checking that only quadrature metadata can change."""
    called = owners(binding, spec) if binding else None
    for i, (key, before) in enumerate(original.items()):
        if not any(op.kind == "s2_grid" for op in before.ops):
            continue
        after = updated[key]
        if binding:
            routes = {path for name, group in zip(spec["schedule"], called, strict=True) if name == key for path in group}
            paths = binding["bindings"].get(key)
            if len(routes) != 1 or paths is None:
                raise ValueError(f"Missing unique grid owner for {key}.")
            module = model.get_submodule(next(iter(routes)))
        else:
            paths = None
            block = model.blocks[i]
            module = block.fn
            plan_info = model.recipe_plan
            options = dict(optimize=plan_info["optimize"], fuse_edges=plan_info["fuse_edges"])
            before, _ = plan(before, **options)
            after, _ = plan(after, **options)
            saved = plan_info["blocks"][key]
            if not (saved["program"] == before.describe() == getattr(block, "_recipe_program", None)):
                raise ValueError(f"Source and compiled grid program differ at {key}.")
            saved["program"] = block._recipe_program = after.describe()
        for a, b in zip(before.ops, after.ops, strict=True):
            same = (a.outputs, a.kind, a.inputs) == (b.outputs, b.kind, b.inputs)
            if not same or (a.kind not in ("s2_grid", "s2_project") and a.literal != b.literal):
                raise ValueError(f"Grid refinement changed the execution plan at {key}.")
        checked_tables(before, module, paths=paths)
        yield module, paths, before, after


def _resize(layer, options, sphere, forward):
    if type(layer) is _GridMap:
        target = _GridMap(sphere, forward, **{**options, "table_dtype": "float64"})
        layer.matrix = target.matrix.to(layer.matrix)
        layer.grid_spec = target.grid_spec
        return
    if type(layer) is SO3Grid:
        target = SO3Grid(layer.lmax, layer.mmax, normalization=layer.normalization,
                         resolution_list=options["resolution"], rescale_by_mmax=layer.rescale_by_mmax,
                         use_m_primary=layer.use_m_primary, table_dtype=torch.float64)
        layer.lat_resolution = target.lat_resolution
        layer.long_resolution = target.long_resolution
    elif type(layer) is S2LebedevProjector:
        target = S2LebedevProjector(layer.lmax, options["precision"], normalization=layer.normalization,
                                    table_dtype=torch.float64)
        layer.precision = target.precision
    else:
        raise ValueError("Unsupported grid owner.")
    layer.grid_size = target.grid_size
    layer.to_grid_mat = target.to_grid_mat.to(layer.to_grid_mat)
    layer.from_grid_mat = target.from_grid_mat.to(layer.from_grid_mat)


def _apply(model, order):
    if hasattr(model, "recipe_spec"):
        binding, spec = None, model.recipe_spec
    else:
        if not hasattr(model, "_preset_source"):
            raise ValueError("Quadrature refinement requires a named Core or an inline recipe.")
        binding, spec, _ = specialize(model)
    _, programs = check_recipe(spec)
    updated, changes = _change(spec, programs, order)
    if not changes:
        return []
    _, new = check_recipe(updated)
    sections = list(_sections(model, binding, spec, programs, new))
    resized = {}
    for module, paths, before, after in sections:
        for a, b in zip(before.ops, after.ops, strict=True):
            if a.kind not in ("s2_grid", "s2_project") or a.literal == b.literal:
                continue
            options = dict(b.literal)
            key = options.pop("projector", b.name)
            layer = module.get_submodule(paths[key] if paths else "op_" + key.lstrip("_"))
            expected = options.get("resolution", options.get("precision"))
            if layer in resized:
                if resized[layer] != expected:
                    raise ValueError("One shared grid requested two different resolutions.")
                continue
            _resize(layer, options, after.sphere, b.kind == "s2_grid")
            resized[layer] = expected
    for module, paths, _, after in sections:
        checked_tables(after, module, paths=paths)
    if not resized:
        raise ValueError("No live grid could be refined.")
    for layer in model.modules():
        if hasattr(layer, "grid_resolution_list") and getattr(layer, "so3_grid", None) in resized:
            layer.grid_resolution_list = list(resized[layer.so3_grid])
    if not binding:
        model.recipe_spec = updated
    else:
        # specialize() checked the original settings before any table
        # changed. Validate the structure again and record the new grid
        # settings only after the typed interfaces agree.
        from ..preset_source import checked_source, record_source

        preset, backend, cutoff = checked_source(model, check_settings=False)
        if backend == "recipe":
            model.block_recipe["template"] = updated
        else:
            _, actual, _ = specialize(model, check_settings=False)
            if check_recipe(actual)[1] != new:
                raise ValueError("Refined native tables do not match the new recipe.")
        record_source(model, preset, cutoff)
    return changes


def refine_grids(model, order):
    """Refine typed sampling/projection pairs on a private, promoted model."""
    if type(order) is not int or order < 1:
        raise ValueError("Use a positive integer quadrature order.")
    with torch.no_grad(), torch.device("cpu"):
        return _apply(model, order)
