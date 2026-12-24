"""Compare named presets to their shipped recipe pipelines and bound blocks.

Run enerzyme audit migration [painn schnet] --out migration.json.
Comparisons use complete preset stacks, optionally with shared Core overrides. Matching shapes or names alone
cannot establish numerical equivalence or compatibility with other settings.
"""

import argparse
from collections import Counter
from dataclasses import replace
import gc
import json
from pathlib import Path
import random

import numpy as np
import torch
import yaml

from enerzyme.models.layers.compiled_grad import cpu_force_options
from enerzyme.models.mp.fusion import compile_layers, supports_recipe_search
from enerzyme.models.mp.recipe.bind import BINDINGS
from enerzyme.models.presets import default_params, get_architecture
from enerzyme.diagnostics.audit.coverage import cpu_training_options, force_training_guards, named_examples
from enerzyme.diagnostics.audit.forces import _activate_zero_matrices, compare_fields, step
from enerzyme.diagnostics.harness import build, make_batch, random_molecules, recipe_pipeline, role_probe_inputs, with_core_params

CONFIG = Path(__file__).resolve().parents[2] / "config"


def _fields(layer):
    mapping = getattr(layer, "_name_mapping", {})
    return tuple(tuple(sorted((key, mapping.get(key, key)) for key in getattr(layer, field, ())))
                 for field in ("_input_fields", "_output_fields"))


def _stack(layers):
    return [(type(layer), _fields(layer)) for layer in layers]


def graph_signature(module):
    """Compare rotation options structurally, leaving live cache keys keyed by identity."""
    from enerzyme.models.mp.equivariant.rotation.fused import SO3RotationFused
    from enerzyme.models.mp.equivariant.rotation.wigner_cg import WignerD

    def rotation(request):
        backend = request.backend
        if type(backend) is SO3RotationFused:
            return replace(request, backend=(type(backend), backend.lmax, backend.mmax,
                                             backend.use_rotation_mask, type(backend.cartesian)))
        if type(backend) is WignerD:
            return replace(request, backend=(type(backend), backend.lmax, backend.mmax,
                                             backend.rotation_type, backend.wigner_type))
        return request

    graph = module.requires
    return replace(graph, rotations=tuple(map(rotation, graph.rotations)))


def _signature(module):
    """Keep metadata only. The per-weight comparison includes frozen parameters."""
    params = {name: (tuple(p.shape), p.requires_grad) for name, p in module.named_parameters()}
    return {
        "counts": (sum(p.numel() for p in module.parameters()), sum(p.numel() for p in module.blocks.parameters())),
        "pre": _stack(module.pre_sequence),
        "post": _stack(module.post_sequence),
        "fields": _fields(module),
        "features": module.feature_spec,
        "graph": graph_signature(module),
        "schedule": module.schedule,
        "force_guards": force_training_guards(module),
        "cpu_kernel_options": {
            "training": cpu_training_options(module),
            "inference": cpu_force_options(getattr(module, "_cpu_force_inference_option", None)),
        },
        "cuda_kernel_options": {
            stage: getattr(module, f"_cuda_force_{stage}_option", {}) for stage in ("training", "inference")
        } | {
            f"{stage}_dtype": str(dtype) for stage in ("training", "inference")
            if (dtype := getattr(module, f"_cuda_force_{stage}_option_dtype", None)) is not None
        },
        "block_shapes": Counter((tuple(p.shape), p.requires_grad) for p in module.blocks.parameters()),
        "parameter_shapes": Counter(params.values()),
        "checkpoint": {k: tuple(t.shape) if torch.is_tensor(t) else type(t)
                       for k, t in module.state_dict().items()},
        "parameter_order": list(params.items()),
    }


def _seed():
    random.seed(82)
    torch.manual_seed(82)
    np.random.seed(82)


def _probe(native, bound, device, dtype, tolerance):
    molecules = random_molecules(107, [5, 4, 1], density=0.12)
    if bound.block_recipe.get("preset") in ("so3lr", "so3lr_efa", "mace_polar", "tensornet", "tensornet2",
                                               "e2former_v3", "e2former_v3_flash", "physnet", "spookynet", "allscaip", "hyff"):
        molecules[0].update(Q=1.0, S=1.0)
        molecules[1].update(Q=-1.0, S=2.0)
    batch = role_probe_inputs(native, make_batch(molecules, dtype))
    batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
    native.to(device=device, dtype=dtype)
    bound.to(device=device, dtype=dtype)
    expected = step(native, native, batch, dtype)
    actual = step(bound, compile_layers(bound), batch, dtype)
    errors, changed, failed = compare_fields(expected, actual, tolerance, tolerance)
    if failed or changed:
        raise AssertionError(f"{device} {dtype} mismatch {failed}, changed gradient participation {changed}")
    projections = [k for k in expected if ".nonlocal_update.efa.proj_" in k or ".efa_nonlocal.efa.proj_" in k]
    efa_count = len(bound.block_recipe.get("nonlocal_blocks", ()))
    if bound.block_recipe.get("preset") == "spookynet":
        efa_count = sum(block.use_efa for block in bound.blocks)
    if len(projections) != 3 * efa_count:
        raise AssertionError("expected Q, K and V weights for every active EFA layer")
    if any(values[k] is None or not torch.count_nonzero(values[k])
           for values in (expected, actual) for k in projections):
        raise AssertionError("EFA projection received no training signal")
    gradients = [v["max_abs"] for k, v in errors.items() if k not in ("E", "Fa")]
    return {
        "atol_rtol": tolerance,
        "energy_max_abs": errors["E"]["max_abs"],
        "forces_max_abs": errors["Fa"]["max_abs"],
        "gradient_max_abs": max(gradients),
        "parameter_gradients": len(gradients),
        **({"active_efa_projections": len(projections)} if projections else {}),
        "unused_parameters": [k for k, v in expected.items() if v is None],
    }


def _rewrite_search(model):
    """Inspect rewrites on the actual borrowed programs, after cutting native inputs."""
    from enerzyme.models.mp.recipe import explain_rewrites

    if not supports_recipe_search(model, algebra=True):
        return None
    search = explain_rewrites(model, max_variants=128, algebra=True)
    choices = search["candidates"]
    return dict(variants=len(choices), truncated=search["truncated"],
                operations=sorted({op for variant in choices for op in variant["operations"]}))


def _bound(name, native, devices, core_params=None, *, include_template=False):
    defaults, layers = default_params(name)
    layers = with_core_params(name, layers, core_params)
    _seed()
    bound = build(name, layers, {**defaults, "block_backend": "recipe"})
    # Inductor scheduling can differ for an equivalent FX program.
    # Keep derivative guards and all parameter and boundary checks strict.
    before, after = _signature(native), _signature(bound)
    options = {key: {"native": before.pop(key), "bound": after.pop(key)}
               for key in ("cpu_kernel_options", "cuda_kernel_options")}
    # An adapter may explicitly require native derivatives at one more
    # precision. It must still preserve every original readout restriction.
    extra_dtypes = bound.block_recipe.get("native_force_training_dtypes", ())
    if extra_dtypes:
        existing = before["force_guards"].get("native_force_training_dtypes", ())
        before["force_guards"]["native_force_training_dtypes"] = list(dict.fromkeys((*extra_dtypes, *existing)))
    if extra_backends := bound.block_recipe.get("training_backends"):
        existing = before["force_guards"].setdefault("training_backends", {})
        for key, value in extra_backends.items():
            existing.setdefault(key, value)
    differences = _differences(before, after)
    if differences:
        raise AssertionError(f"{name} binding changed {differences}")
    # Check both directions before claiming even structural compatibility.
    bound.load_state_dict(native.state_dict(), strict=True)
    native.load_state_dict(bound.state_dict(), strict=True)
    info = {"strict_load_both_ways": True, "schedule": bound.schedule, "bindings": bound.block_recipe["bindings"]}
    search = _rewrite_search(bound)
    if search is not None:
        info["rewrite_search"] = search
    if include_template:
        info["template"] = bound.block_recipe["template"]
    for key, values in options.items():
        if values["native"] != values["bound"]:
            info[key] = values
    for key in ("nonlocal_blocks", "embedding_bindings", "attention_blocks", "attention_bindings", "radial_sources",
                "head_bindings", "native_force_training_dtypes", "training_backends"):
        if key in bound.block_recipe:
            info[key] = bound.block_recipe[key]
    if "embedding_program" in bound.block_recipe:
        info["embedding_program"] = bound.block_recipe["embedding_program"]
        info["embedding_ports"] = bound.block_recipe["embedding_ports"]
    if "interaction_program" in bound.block_recipe:
        info["interaction_program"] = bound.block_recipe["interaction_program"]
        info["interaction_ports"] = bound.block_recipe["interaction_ports"]
    if "nonlocal_blocks" in info or "embedding_bindings" in info:
        info["program_schedule"] = bound.block_recipe["template"]["schedule"]
    if devices:
        if info.get("nonlocal_blocks") or name in ("dpa4", "dpa4c", "tace", "tece", "physnet", "spookynet",
                                                        "reann", "equireann", "allscaip"):
            # Exercise learned branches that vanish at initialization.
            info["activation_std"] = 0.04
            info["activated_matrices"] = _activate_zero_matrices(native, info["activation_std"])
            bound.load_state_dict(native.state_dict(), strict=True)
        info["force_training"] = {
            f"{device}_{dtype}": _probe(native, bound, device, dtype, tol)
            for device in devices for dtype, tol in [(torch.float64, 1e-8), (torch.float32, 5e-4)]
        }
    return info


def _differences(before, after):
    return [k for k in before if before[k] != after[k]]


def compare(name, examples, devices, core_params=None, *, include_template=False):
    _seed()
    defaults, layers = default_params(name)
    native = build(name, with_core_params(name, layers, core_params), defaults)
    before = _signature(native)
    row = {"parameters": before["counts"][0], "block_parameters": before["counts"][1], "examples": {}}
    if core_params is not None:
        row["core_params"] = core_params
    if name in BINDINGS:
        row["bound"] = _bound(name, native, devices, core_params, include_template=include_template)
    del native
    for key in examples:
        _seed()
        layers, params = recipe_pipeline(CONFIG / f"{key}.yaml")
        after = _signature(build("recipe", layers, params))
        row["examples"][key] = {
            "parameters": after["counts"][0],
            "block_parameters": after["counts"][1],
            "differences": _differences(before, after),
        }
    return row


def summarize(rows):
    """Require a single example to pass all checks in a group."""
    def matching(*fields):
        return [name for name, row in rows.items()
                if any(not set(fields).intersection(ex["differences"]) for ex in row.get("examples", {}).values())]

    bound = {name: row["bound"] for name, row in rows.items() if "bound" in row}
    searches = {name: item["rewrite_search"] for name, item in bound.items() if "rewrite_search" in item}
    return {
        "named": len(rows),
        "without_rewrite_search": [name for name in bound if name not in searches],
        "without_rewrite_candidate": [name for name, search in searches.items() if not search["variants"]],
        "with_rewrite_candidates": [name for name, search in searches.items() if search["variants"]],
        "truncated_rewrite_search": [name for name, search in searches.items() if search["truncated"]],
        "examples": sum(len(row.get("examples", {})) for row in rows.values()),
        "unavailable": [name for name, row in rows.items() if "unavailable" in row],
        "missing": [name for name, row in rows.items() if row.get("examples") == {}],
        "unbound": [name for name, row in rows.items() if "unavailable" not in row and "bound" not in row],
        "same_parameter_count": [name for name, row in rows.items() if any(
            ex["parameters"] == row["parameters"] for ex in row.get("examples", {}).values()
        )],
        "same_block_shapes": matching("block_shapes"),
        "same_parameter_shapes": matching("parameter_shapes"),
        "same_boundary": matching("pre", "post", "fields", "features", "graph"),
        "same_boundary_and_shapes": matching("pre", "post", "fields", "features", "graph", "parameter_shapes"),
        "same_checkpoint": matching("checkpoint"),
        "same_checkpoint_and_order": matching("checkpoint", "parameter_order"),
        "bound_strict_load": [name for name, row in rows.items() if row.get("bound", {}).get("strict_load_both_ways")],
    }


def audit(names=(), devices=(), *, core_params=None, include_template=False):
    examples = named_examples(path.stem for path in CONFIG.glob("recipe_*.yaml"))
    mapping = examples["by_architecture"]
    named = set(mapping).union(examples["without_example"])
    selected = {get_architecture(n).name for n in names} or named
    if core_params is not None and len(selected) != 1:
        raise ValueError("--core-params requires a single preset")
    if include_template and (len(selected) != 1 or not selected <= BINDINGS):
        raise ValueError("--export-template requires one preset with a recipe binding")
    if selected - named:
        raise ValueError(f"expected named presets, got {sorted(selected - named)}")
    rows = {}
    for name in sorted(selected):
        try:
            rows[name] = compare(name, mapping.get(name, ()), devices, core_params, include_template=include_template)
        except ImportError as exc:
            if name != "xpainn" or "requires XequiNet" not in str(exc):
                raise
            rows[name] = {"unavailable": str(exc)}
        gc.collect()
    report = {"summary": summarize(rows), "presets": rows}
    if devices:
        report["probe"] = {"torch": str(torch.__version__), "devices": {
            device: torch.cuda.get_device_name() if device == "cuda" else "cpu" for device in devices
        }}
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(prog="enerzyme audit migration", description=__doc__)
    parser.add_argument("architectures", nargs="*")
    parser.add_argument("--core-params", type=json.loads, help="JSON overrides for both preset Cores.")
    parser.add_argument("--export-template", type=Path, help="Write the bound Core program of one preset as YAML.")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--probe-device", action="append", choices=("cpu", "cuda"), default=[],
                        help="Also compare native and bound force training in FP64 and FP32 on this device.")
    parser.add_argument("--deterministic", action="store_true",
                        help="Use deterministic algorithms for repeatable CUDA reductions.")
    args = parser.parse_args(argv)
    from ..._execution import execution

    with execution(args.deterministic):
        return _run(parser, args)


def _run(parser, args):
    export = args.export_template
    if export and args.out and export.resolve() == args.out.resolve():
        parser.error("--export-template and --out require different paths")
    try:
        report = audit(args.architectures, args.probe_device, core_params=args.core_params, include_template=bool(export))
    except ValueError as exc:
        parser.error(str(exc))
    if export:
        row, = report["presets"].values()
        template = row["bound"].pop("template")
        export.write_text(yaml.safe_dump(template, sort_keys=False, allow_unicode=True, default_flow_style=None, width=120), encoding="utf-8")
    if args.out:
        args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["summary"] if args.out else report, indent=2))


if __name__ == "__main__":
    main()
