"""Time preset bindings or joint force inference with identical weights and inputs.

Run one preset and input shape per process to isolate compiler caches.
"""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch

from enerzyme.models.mp.fusion import compile_layers
from enerzyme.models.mp.recipe.bind import BINDINGS
from enerzyme.models.presets import default_params
from enerzyme.diagnostics.audit.forces import GraphRecorder, _activate_zero_matrices
from enerzyme.diagnostics.harness import build, make_batch, random_molecules, with_core_params


def benchmark(args):
    seed = getattr(args, "seed", 142)
    density = getattr(args, "density", 0.12)
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device(args.device)
    params, layers = default_params(args.preset)
    overrides = getattr(args, "core_params", None)
    layers = with_core_params(args.preset, layers, overrides)
    if getattr(args, "e3nn_codegen", None):
        params["e3nn_codegen"] = args.e3nn_codegen
    native = build(args.preset, layers, params).float()
    # Match the migration probe so zero-initialized branches contribute.
    activate = args.preset.endswith(("efa", "reann")) or args.preset in (
        "dpa4", "dpa4c", "tace", "tece", "physnet", "spookynet", "allscaip",
    )
    activated = _activate_zero_matrices(native, 0.04) if activate else []
    molecules = random_molecules(107, args.sizes, density=density)
    if args.preset.startswith("so3lr") or args.preset in (
        "mace_polar", "tensornet", "tensornet2", "physnet", "spookynet", "allscaip", "hyff",
    ):
        for mol, charge, spin in zip(molecules, (1.0, -1.0), (1.0, 2.0)):
            mol.update(Q=charge, S=spin)
    batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in make_batch(molecules, torch.float32).items()}

    def run(model):
        if args.training:
            model.zero_grad(set_to_none=True)
        out = model({**batch, "Ra": batch["Ra"].detach().requires_grad_()})
        if args.training:
            (out["E"].square().mean() + (out["Fa"] - batch["Ra"].cos()).square().mean()).backward()
        return {key: out[key].detach() for key in ("E", "Fa")}

    reference = run(native.to(device).train(args.training))
    models, rows, recorders = [], {}, {}
    inference = args.cpu_inference or getattr(args, "cuda_inference", None)
    fixed = getattr(args, "fixed", None)
    names = ("split", "joint") if inference else ("native", "recipe")
    if fixed:
        names = ("recipe", "fixed")
    for name in names:
        backend = "recipe" if fixed else inference or name
        model = build(args.preset, layers, dict(params, block_backend=backend)).to(device).float().train(args.training)
        model.load_state_dict(native.state_dict(), strict=True)
        row = rows[name] = {"ms": []}
        if fixed:
            from collections import Counter
            from enerzyme.models.mp.recipe import freeze_recipe

            model.requires_grad_(False)
            if name == "fixed":
                model = freeze_recipe(model, batch, triton=fixed == "triton")
                row["operations"] = dict(Counter(
                    op for block in model.blocks
                    for op, _ in getattr(getattr(block, "fn", None), "fixed_ops", ())
                ))
        elif inference:
            setattr(model, f"_joint_{device.type}_force_inference", name == "joint")
            recorders[name] = GraphRecorder(torch._inductor.compile)
            model = torch.compile(model, backend=recorders[name].lower)
        else:
            model = compile_layers(model)
        models.append(model)
        for _ in range(args.warmup):
            outputs = run(model)
        torch.testing.assert_close(outputs, reference, rtol=5e-4, atol=5e-4)
        row["max_abs"] = {k: (v - reference[k]).abs().max().item() for k, v in outputs.items()}
        if (inference or fixed) and device.type == "cuda":
            # Measure a steady-state call above the resident models and compiler caches.
            torch.cuda.synchronize(device)
            baseline = torch.cuda.memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
            run(model)
            torch.cuda.synchronize(device)
            row["peak_extra_bytes"] = torch.cuda.max_memory_allocated(device) - baseline
        if inference and not recorders[name].graphs:
            raise RuntimeError(f"no compiled graph for {name}")

    warm_graphs = {name: len(r.graphs) for name, r in recorders.items()}
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    for j in range(args.repeats):
        for i in (j % 2, 1 - j % 2):
            start = perf_counter()
            run(models[i])
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            rows[names[i]]["ms"].append((perf_counter() - start) * 1000)
    for name, recorder in recorders.items():
        if len(recorder.graphs) != warm_graphs[name]:
            raise RuntimeError(f"recompilation during timing for {name}")
        rows[name]["graphs"] = [g["operations"] for g in recorder.graphs]
        rows[name]["compile_attempts"] = recorder.attempts
    for row in rows.values():
        row["median_ms"] = median(row["ms"])
    ratios = [a / b for a, b in zip(rows[names[0]]["ms"], rows[names[1]]["ms"])]
    return dict(preset=args.preset, sizes=args.sizes, device=args.device, torch=str(torch.__version__),
                **({"core_params": overrides} if overrides is not None else {}),
                e3nn_codegen=params.get("e3nn_codegen", "default"),
                seed=seed, density=density, paired_speedup=median(ratios), wins=sum(r > 1 for r in ratios),
                threads=torch.get_num_threads(), cpu_inference=args.cpu_inference, training=args.training,
                **({"cuda_inference": inference} if device.type == "cuda" and inference else {}),
                **({"fixed_backend": fixed} if fixed else {}),
                activated_matrices=activated, warmup=args.warmup, runs=rows,
                speedup=rows[names[0]]["median_ms"] / rows[names[1]]["median_ms"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("preset", choices=sorted(BINDINGS))
    parser.add_argument("--core-params", type=json.loads, help="JSON overrides for both preset Cores.")
    parser.add_argument("--sizes", nargs="+", type=int, default=[16, 16])
    parser.add_argument("--seed", type=int, default=142, help="model initialization seed")
    parser.add_argument("--density", type=float, default=0.12, help="atom density for the synthetic batch")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--e3nn-codegen", choices=("default", "fx", "dual"),
                        help="Use dual for joint EquFlash force inference.")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--fixed", choices=("torch", "triton"),
                       help="Compare the frozen recipe with and without local fixed-graph optimizations.")
    modes.add_argument("--training", action="store_true", help="Include backward on energy and force loss.")
    modes.add_argument("--cpu-inference", choices=("native", "recipe"),
                       help="Compare separate and joint coordinate derivatives in CPU Inductor for this block backend.")
    modes.add_argument("--cuda-inference", choices=("native", "recipe"),
                       help="Compare separate and joint coordinate derivatives with --device cuda.")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.fixed == "triton" and args.device != "cuda":
        parser.error("--fixed triton requires --device cuda")
    if args.cpu_inference and args.device != "cpu":
        parser.error("--cpu-inference requires --device cpu")
    if args.cuda_inference and args.device != "cuda":
        parser.error("--cuda-inference requires --device cuda")
    if not 0 < args.density <= 1:
        parser.error("expected a density in (0, 1]")
    if min(args.warmup, args.repeats, *args.sizes) < 1:
        parser.error("expected positive warmup, repeats and molecule sizes")
    report = json.dumps(benchmark(args), indent=2, allow_nan=False)
    if args.out:
        args.out.write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
