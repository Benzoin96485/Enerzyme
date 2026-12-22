"""Calibrate complete force steps on this host using initialized models.

For trained weights and real data call calibrate_layers(model, batch) directly.
"""

import argparse
import json
from pathlib import Path
import random

import numpy as np
import torch
import yaml

from enerzyme.models.mp.calibration import _compare, _snapshot, calibrate_layers
from enerzyme.models.mp.fusion import compile_layers, supports_recipe_search
from enerzyme.models.mp.fusion_cost import DEFAULT_MAX_VARIANTS, FORMAT, SEARCH_STRATEGIES, FusionPolicy, trace_fusions
from enerzyme.diagnostics.harness import build, make_batch, measure_energy_forces, random_molecules, recipe_pipeline, role_probe_inputs, with_core_params
from scripts.profile_layers import hcg_batch


def _transfer(data, device, dtype):
    return {
        k: (v.to(device, dtype=dtype if v.is_floating_point() else v.dtype) if torch.is_tensor(v) else v)
        for k, v in data.items()
    }


def _validation_inputs(args, model, dtype):
    """Stream ordinary replays. Only a precision search needs them before timing."""
    for frame in dict.fromkeys(args.holdout or ()):
        yield "holdout", frame, _transfer(hcg_batch(frame, "cpu"), args.device, dtype)
    for seed in dict.fromkeys(args.holdout_seeds or ()):
        sample = make_batch(random_molecules(seed, [args.atoms]), dtype)
        yield "holdout_seeds", seed, role_probe_inputs(model, _transfer(sample, args.device, dtype))


def _replay(model, batch, policy, repeats, *, tolerance=None):
    """Use the installed policy on a new geometry, without adding evidence to it."""

    def run(active):
        # Calibration works on a copy. The caller may have no installed plan yet.
        if not active and supports_recipe_search(model, algebra=policy.algebra):
            compile_layers(model, policy=FusionPolicy(
                max_variants=policy.max_variants, algebra=policy.algebra, search_strategy=policy.search_strategy,
            ))
        else:
            compile_layers(model, enabled=active, policy=policy if active else None)
        with torch.random.fork_rng(devices=[batch["Ra"].device] if batch["Ra"].is_cuda else []):
            duration, peak, (energy, forces) = measure_energy_forces(model, batch, model.training, repeats)
        # The last measured step leaves its gradients on the live weights.
        # Snapshot before switching plans and outside the measured region.
        return duration, peak, _snapshot(model, {"E": energy, "Fa": forces})

    ref, ref_peak, base = run(False)
    duration, peak, out = run(True)
    if tolerance is None:
        tolerance = 1e-8 if batch["Ra"].dtype == torch.float64 else 1e-4
    verified, errors = _compare(base, out, tolerance, elementwise=True)
    with trace_fusions() as events:
        model({**batch, "Ra": batch["Ra"].detach().requires_grad_()})
    return dict(
        plain_ms=ref,
        auto_ms=duration,
        plain_peak_mib=ref_peak,
        auto_peak_mib=peak,
        verified=verified,
        errors=errors,
        abs_error_vs_plain={k: (base[0][k] - out[0][k]).abs().max().item() for k in ("E", "Fa")},
        choices=[
            dict(
                rule=e["workload"]["rule"],
                operations=e["workload"].get("operations"),
                sites=e["workload"].get("sites"),
                graph_id=e["workload"].get("graph_id"),
                node_local=e.get("node_local"),
                layout=e["workload"].get("layout"),
                source_edges=e.get("source_edges"),
                selected=e["selected"],
                reason=e["reason"],
            )
            for e in events
        ],
    )


def _guard_recipe_replay(records, trials):
    """Disable this model's graph search if its selected graph failed replay.

    A runner-up also lacks evidence on the failing geometry. Keep timings
    for inspection but do not silently dispatch another graph instead.
    """
    failed = [
        label for label, replay in trials.items()
        if not replay["verified"] and any(
            item["selected"] and item["rule"] == "recipe_contractions" for item in replay["choices"]
        )
    ]
    if failed:
        for row in records:
            if row["workload"]["rule"] == "recipe_contractions":
                row.update(verified=False, failed_replays=failed)
    return failed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    models = parser.add_mutually_exclusive_group(required=True)
    models.add_argument("--only", nargs="+")
    models.add_argument("--recipe", type=Path, help="standalone recipe or the FF01 pipeline in a Modelhub file")
    models.add_argument("--config", type=Path, help="Modelhub YAML with the model settings to calibrate")
    parser.add_argument("--ff", help="force field ID in --config (default FF01)")
    parser.add_argument("--core-params", type=json.loads, help="JSON overrides for a single named preset Core.")
    parser.add_argument("--block-backend", choices=("native", "recipe"), help="block implementation for --only")
    parser.add_argument("--mode", choices=("train", "eval", "frozen"), default="frozen")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float32")
    parser.add_argument("--reference", choices=("native", "float64"))
    parser.add_argument("--auto-precision", action="store_true",
                        help="infer local FP64 regions on FP32 first, then calibrate fusions against FP64")
    parser.add_argument("--calibration-seeds", type=int, nargs="+",
                        help="additional molecules for --auto-precision selection before fusion timing")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--atoms", type=int, default=64)
    source.add_argument("--hcg-frame", type=int, choices=range(7))
    parser.add_argument("--holdout", type=int, nargs="+", choices=range(7), help="replay on other HcgC frames")
    parser.add_argument("--holdout-seeds", type=int, nargs="+",
                        help="replay on independent molecules of the same size, without recalibration")
    parser.add_argument(
        "--replay", action="store_true", help="also evaluate the installed policy on the calibration batch"
    )
    parser.add_argument(
        "--max-variants",
        type=int,
        default=DEFAULT_MAX_VARIANTS,
        help="recipe graph search budget, excluding the reference",
    )
    parser.add_argument("--repeats", type=int, default=8)
    parser.add_argument("--activate-zero-matrices", type=float, metavar="STD",
                        help="Probe initially dormant projections with the same seeded weights as check_compiled_forces.")
    parser.add_argument("--algebra", action="store_true", help="include transport, irreps and SO(2) identities")
    parser.add_argument("--search-strategy", choices=SEARCH_STRATEGIES,
                        help="candidate order (coverage with --algebra, otherwise breadth_first)")
    parser.add_argument("--tolerance", type=float, help="positive validation error limit, default follows dtype")
    parser.add_argument("--expected-calls", type=int, default=1, help="horizon for the printed decision")
    parser.add_argument("--workspace-mib", type=int, default=32)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.auto_precision and (args.dtype != "float32" or args.reference == "native"):
        parser.error("--auto-precision requires --dtype float32 and --reference float64")
    if args.reference is None:
        args.reference = "float64" if args.auto_precision else "native"
    if (args.config or args.recipe) and args.out.resolve() == (args.config or args.recipe).resolve():
        parser.error("--out must differ from the model configuration")
    if args.ff and not args.config:
        parser.error("--ff requires --config")
    if not args.only and args.block_backend:
        parser.error("--block-backend requires named presets via --only")
    if args.core_params is not None and (not args.only or len(args.only) != 1):
        parser.error("--core-params requires one named preset via --only")
    if args.holdout and (args.hcg_frame is None or args.hcg_frame in args.holdout):
        parser.error("--holdout needs --hcg-frame and separate test frames")
    if args.holdout_seeds and (args.hcg_frame is not None or any(s < 0 or s == 25 for s in args.holdout_seeds)):
        parser.error("--holdout-seeds needs synthetic inputs and nonnegative seeds other than calibration seed 25")
    seeds = tuple(dict.fromkeys(args.calibration_seeds or ()))
    if seeds and (not args.auto_precision or args.hcg_frame is not None
                  or any(s < 0 or s == 25 or s in (args.holdout_seeds or ()) for s in seeds)):
        parser.error("--calibration-seeds needs synthetic --auto-precision inputs distinct from 25 and holdouts")
    if args.atoms < 2 or args.repeats < 3 or args.workspace_mib < 1 or args.expected_calls < 1:
        parser.error("need >=2 atoms, >=3 repeats and positive budget and calls")
    if args.activate_zero_matrices is not None and not 0 < args.activate_zero_matrices < float("inf"):
        parser.error("--activate-zero-matrices expects a positive finite standard deviation")
    dtype = getattr(torch, args.dtype)
    if args.hcg_frame is None:
        data = make_batch(random_molecules(25, [args.atoms]), dtype)
    else:
        data = hcg_batch(args.hcg_frame, "cpu")
    base_batch = _transfer(data, args.device, dtype)
    report = dict(
        format=FORMAT,
        records=[],
        skipped=[],
        mode=args.mode,
        reference=args.reference,
        source=f"HcgC 545 frame {args.hcg_frame}" if args.hcg_frame is not None else f"{args.atoms} atoms, seed 25",
        weights="Initialized defaults, seed 241",
        expected_calls=args.expected_calls,
    )
    budget = args.workspace_mib * 1024**2
    layers = params = None
    if args.recipe:
        layers, params = recipe_pipeline(args.recipe)
        report["recipe"] = args.recipe.name
    if args.block_backend:
        report["block_backend"] = args.block_backend
    names = dict.fromkeys(args.only or ["recipe"])
    if args.config:
        from enerzyme.models.mp.recipe.ir import load_model_document

        ff_id = args.ff or "FF01"
        try:
            _, entry = load_model_document(args.config, ff_id)
        except (OSError, ValueError, yaml.YAMLError) as error:
            parser.error(str(error))
        if entry is None:
            parser.error("--config needs a Modelhub document (use --recipe for a standalone recipe)")
        names = [entry["architecture"]]
        layers = entry.get("layers")
        params = entry.get("build_params")
        # Calibration installs its own reference and trial plans. A previous
        # profile may no longer exist, especially after a move to a new host.
        if params and "fuse_layers" in params:
            params = dict(params, fuse_layers=False)
        report.update(
            config=args.config.name, ff=ff_id, architecture=entry["architecture"],
            weights="Initialized from model configuration, seed 241",
        )
    for name in names:
        if args.block_backend or args.core_params is not None:
            from enerzyme.models.presets import default_params

            params, layers = default_params(name)
            if args.block_backend:
                params = dict(params, block_backend=args.block_backend)
            if args.core_params is not None:
                layers = with_core_params(name, layers, args.core_params)
                report["core_params"] = args.core_params
        torch.manual_seed(241)
        np.random.seed(241)
        random.seed(241)
        model = build(name, layers, params)
        if args.config and name != "recipe":
            report["block_backend"] = "recipe" if hasattr(model, "block_recipe") else "native"
        batch = role_probe_inputs(model, base_batch) if args.hcg_frame is None else base_batch
        if args.activate_zero_matrices is not None:
            from enerzyme.diagnostics.audit.forces import _activate_zero_matrices

            report["activation_std"] = args.activate_zero_matrices
            report.setdefault("activated_matrices", {})[name] = _activate_zero_matrices(model, args.activate_zero_matrices)
        model.to(device=args.device, dtype=dtype).train(args.mode == "train")
        if args.mode == "frozen":
            model.requires_grad_(False)
        validation = _validation_inputs(args, model, dtype)
        if args.auto_precision:
            from enerzyme.models.mp.precision import compile_precision

            validation = list(validation)
            extra = [role_probe_inputs(model, _transfer(make_batch(random_molecules(seed, [args.atoms]), dtype),
                                                        args.device, dtype)) for seed in seeds]
            model, precision = compile_precision(
                model, batch, calibration_batches=extra, holdouts=[data for _, _, data in validation],
                tolerance=1e-4 if args.tolerance is None else args.tolerance, max_variants=args.max_variants,
            )
            precision["calibration_seeds"] = list(seeds)
            precision["validation_inputs"] = [f"{kind}.{key}" for kind, key, _ in validation]
            report.setdefault("precision", {})[name] = precision
            print(name, "precision", precision["status"], precision.get("reason", precision["selected"]), flush=True)
            if not precision["verified"]:
                continue
        result = calibrate_layers(
            model,
            batch,
            repeats=args.repeats,
            workspace_bytes=budget,
            reference=args.reference,
            tolerance=args.tolerance,
            max_variants=args.max_variants,
            algebra=args.algebra,
            search_strategy=args.search_strategy,
        )
        if "search" in result:
            search = result["search"]
            print(name, len(search["candidates"]), "graphs", "truncated" if search["truncated"] else "complete")
            report.update(max_variants=result["max_variants"], algebra=result["algebra"],
                          search_strategy=result["search_strategy"])
            # A combined profile must not replace the first model's search
            # size or reference checks with those of the last model.
            details = report if len(names) == 1 else report.setdefault("searches", {}).setdefault(name, {})
            details["search"] = result["search"]
        else:
            details = report if len(names) == 1 else report.setdefault("controls", {}).setdefault(name, {})
        if not result["reference_repeat_verified"]:
            print(name, "reference repeat exceeded tolerance", result["reference_repeat_errors"])
        for key in ("reference_repeat_errors", "reference_repeat_verified", "reference_controls",
                    "float64_controls", "native_vs_float64", "native_verified"):
            if key in result:
                details[key] = result[key]
        if "native_errors" in result:
            report.setdefault("native_errors", {})[name] = result["native_errors"]
        policy = FusionPolicy(result, expected_calls=args.expected_calls, workspace_bytes=budget)
        for row in result["records"]:
            use, reason, cost = policy.decide(row["target"], row["workload"], row["workspace_bytes"])
            print(
                name,
                row["workload"]["rule"],
                row["workload"].get("sites", ""),
                "eligible",
                use,
                reason,
                "minimum calls",
                cost.break_even_calls,
                flush=True,
            )
        for row in result["skipped"]:
            print(name, row["workload"]["rule"], row["workload"].get("sites", ""), row["reason"], flush=True)
        if not result["records"] and not result["skipped"]:
            print(name, "no candidate on this workload", flush=True)
        report["records"].extend(result["records"])
        report["skipped"].extend(result["skipped"])
        report["tolerance"] = result["tolerance"]
        replay_options = dict(repeats=args.repeats, tolerance=result["tolerance"])
        if args.replay:
            replay = _replay(model, batch, policy, **replay_options)
            report.setdefault("replay", {})[name] = replay
            selected = [item["sites"] or item["rule"] for item in replay["choices"] if item["selected"]]
            print(name, "replay", selected or "reference", "verified", replay["verified"],
                  "ms", replay["plain_ms"], "->", replay["auto_ms"])
        for kind, key, data in validation:
            trials = report.setdefault(kind, {}).setdefault(name, {})
            trials[key] = _replay(model, data, policy, **replay_options)
        checks = {}
        if args.replay:
            checks["replay"] = report["replay"][name]
        for group in ("holdout", "holdout_seeds"):
            for key, trial in report.get(group, {}).get(name, {}).items():
                checks[f"{group}.{key}"] = trial
        failed = _guard_recipe_replay(result["records"], checks)
        if failed:
            print(name, "disabled recipe candidates after failed verification on", ", ".join(failed))
        del model
    args.out.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
