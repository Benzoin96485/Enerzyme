"""Replay two recipe profiles on a separate geometry alongside the static plan.

python -m scripts.benchmarks.compiler.bench_recipe_algebra --pair graph.json algebra.json --out comparison.json
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import re
from statistics import median
from time import perf_counter

import numpy as np
import torch

from enerzyme.models.mp.calibration import _compare, _snapshot
from enerzyme.models.mp.fusion import compile_layers
from enerzyme.models.mp.fusion_cost import FusionPolicy, program_signature, target, trace_fusions
from enerzyme.models.mp.recipe import load_recipe
from enerzyme.diagnostics.calibration import _transfer
from enerzyme.diagnostics.harness import build, make_batch, random_molecules


def compare(graph, algebra, repeats):
    """Compare identical initialized parameters, with no model updates or retuning."""
    if graph.get("algebra") or not algebra.get("algebra"):
        raise ValueError("pass a graph profile followed by an expanded algebra profile")
    for key in ("recipe", "source", "mode", "expected_calls", "reference", "tolerance", "weights"):
        if graph[key] != algebra[key]:
            raise ValueError(f"profiles differ in {key}")
    match = re.fullmatch(r"(\d+) atoms, seed 25", graph["source"])
    if not match or graph["weights"] != "Initialized defaults, seed 241":
        raise ValueError("expected initialized enerzyme calibrate --recipe --atoms profiles")
    profiles = [graph, algebra]
    rows = [row for p in profiles for row in p["records"] + p["skipped"]]
    first = rows[0]
    device = torch.device(first["target"]["device"])
    dtype = {"torch.float32": torch.float32, "torch.float64": torch.float64}[first["workload"]["dtype"]]
    atoms = int(match[1])
    batch = _transfer(make_batch(random_molecules(25, [atoms]), dtype), device, dtype)
    batch["Ra"] = batch["Ra"].detach().clone()
    batch["Ra"][0] += batch["Ra"].new_tensor([0.0002, -0.0003, 0.0001])
    spec = load_recipe(Path(__file__).resolve().parents[3] / "enerzyme/config/recipes" / Path(graph["recipe"]).name)
    params = dict(
        recipe=spec, dim_embedding=spec["channels"], num_rbf=spec["num_rbf"], cutoff_sr=spec["cutoff"], max_Za=94
    )
    torch.manual_seed(241)
    np.random.seed(241)
    random.seed(241)
    model = build("recipe", build_params=params).to(device=device, dtype=dtype).train(graph["mode"] == "train")
    if graph["mode"] == "frozen":
        model.requires_grad_(False)
    signature = program_signature(model)
    hardware = target(device)
    if any(
        row["target"] != hardware
        or row["workload"]["program"] != signature
        or row["workload"]["dtype"] != str(dtype)
        for row in rows
    ):
        raise ValueError("profile target, model or dtype does not match this run")
    calls = graph["expected_calls"]
    plans = {"reference": compile_layers(model, policy=FusionPolicy()).layer_plan, "static": None}
    for name, profile in zip(("graph", "algebra"), profiles):
        plans[name] = compile_layers(model, policy=FusionPolicy(profile, expected_calls=calls)).layer_plan
    cuda = device.type == "cuda"

    def step(name, check=False):
        model.layer_plan = plans[name]
        model.zero_grad(set_to_none=True)
        inputs = dict(batch, Ra=batch["Ra"].detach().requires_grad_())
        if cuda:
            torch.cuda.synchronize(device)
        start = perf_counter()
        out = model(inputs)
        if model.training:
            (out["E"].square().mean() + out["Fa"].square().mean()).backward()
        if cuda:
            torch.cuda.synchronize(device)
        ms = (perf_counter() - start) * 1000
        return _snapshot(model, out) if check else ms

    reference = step("reference", True)
    results = {}
    for name in plans:
        with trace_fusions() as events:
            values = step(name, True)
        valid, errors = _compare(reference, values, graph["tolerance"], elementwise=True)
        selected = [row["workload"]["sites"] for row in events if row["selected"]]
        results[name] = dict(
            verified=valid,
            errors=errors,
            selected=selected,
            reasons=dict(Counter(row["reason"] for row in events)),
            times_ms=[],
        )
        step(name)
    names = list(plans)
    for i in range(repeats):
        # Alternate forward/reverse sweeps and rotate the pair starting point.
        k = (i // 2) % len(names)
        order = names[k:] + names[:k]
        for name in order[::-1] if i % 2 else order:
            results[name]["times_ms"].append(step(name))
    for result in results.values():
        result["median_ms"] = median(result["times_ms"])
    return dict(
        recipe=graph["recipe"], mode=graph["mode"], atoms=atoms, dtype=str(dtype), target=hardware, results=results
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", type=Path, nargs=2, action="append", metavar=("GRAPH", "ALGEBRA"), required=True)
    parser.add_argument("--repeats", type=int, default=12)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.repeats < 4 or args.repeats % 2:
        parser.error("use an even number of repeats of at least four")
    runs = []
    for pair in args.pair:
        case = compare(*(json.loads(p.read_text()) for p in pair), args.repeats)
        print(
            case["recipe"],
            case["atoms"],
            {k: round(r["median_ms"], 3) for k, r in case["results"].items()},
            flush=True,
        )
        runs.append(case)
    args.out.write_text(json.dumps(runs, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
