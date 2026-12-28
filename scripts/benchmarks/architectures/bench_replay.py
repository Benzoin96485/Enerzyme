"""Run one fixed potential over changing edge lists, including every fallback.

The timed step begins with a new candidate list already on the GPU. Report
the graph construction and capture costs separately. No model drives the MD.
"""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch

from enerzyme._execution import measurement_order
from enerzyme.certification import load_model
from enerzyme.certification.inputs import model_digest, tensor_digest
from enerzyme.diagnostics.harness import force_step
from enerzyme.models.mp.fusion import compile_layers
from enerzyme.models.mp.precision_identity import numerical_target
from enerzyme.models.mp.replay import RadiusGraphReplay
from .bench_references import _models, _runner
from .references import NAMES, graph, read_frames


def _compare_outputs(out, key, control, worst, trial, k, tolerance):
    for field, x, y in zip(("E", "Fa"), out[control], out[key], strict=True):
        ref = x.double()
        delta = (ref - y.double()).abs()
        value = float(delta.max())
        if not math.isfinite(value):
            raise ValueError(f"Nonfinite {field} comparing {key} to {control} at pass {trial}, frame {k}.")
        peak = worst.setdefault(field, {})
        if value > peak.get("max_abs", -1):
            peak.update(trial=trial, frame=k, max_abs=value)
        scaled = float((delta / (1 + ref.abs())).max())
        if scaled > peak.get("max_scaled", -1):
            peak.update(scaled_trial=trial, scaled_frame=k, max_scaled=scaled)
        if tolerance is not None and scaled > tolerance:
            raise ValueError(f"{key} disagrees with {control} in {field} at pass {trial}, frame {k}.")


def measure_passes(routes, frames, atoms, repeats, device, *, missed=None, tolerance=None):
    """Time complete traversals. A miss predicate sees the preceding miss count."""
    if min(frames, atoms, repeats) < 1 or len(routes) < 2 or "recipe" not in routes:
        raise ValueError("Need a recipe control, a candidate, frames, atoms and at least one pass.")
    if tolerance is not None and not 0 <= tolerance < math.inf:
        raise ValueError("Need a finite nonnegative error limit.")
    rows = {key: dict(samples_ms=[], pass_ms=[]) for key in routes}
    for key in missed or ():
        rows[key].update(misses=0, fallback_frames=[[] for _ in range(repeats)])
    cuda = device.type == "cuda"
    for trial in range(repeats):
        for k in range(frames):
            out = {}
            for key in measurement_order(routes, trial + k):
                row = rows[key]
                if cuda:
                    torch.cuda.synchronize(device)
                    torch.cuda.reset_peak_memory_stats(device)
                    before = torch.cuda.memory_allocated(device)
                start = perf_counter()
                e, f = routes[key](k)
                if cuda:
                    torch.cuda.synchronize(device)
                row["samples_ms"].append(1000 * (perf_counter() - start))
                if cuda:
                    extra = (torch.cuda.max_memory_allocated(device) - before) / 2**20
                    row["step_peak_mib"] = max(row.get("step_peak_mib", 0), extra)
                if missed and key in missed and missed[key](row["misses"]):
                    row["fallback_frames"][trial].append(k)
                    row["misses"] += 1
                if (e.numel() != 1 or f.shape != (atoms, 3)
                        or not e.is_floating_point() or not f.is_floating_point()):
                    raise ValueError(f"Incomplete energy or forces for {key} at pass {trial}, frame {k}.")
                # A following route may reuse output storage. Copy outside the timer.
                out[key] = e.detach().reshape(1).clone(), f.detach().clone()
                del e, f
            # Agreement with a third implementation is not transitive.
            for control in ("recipe", "upstream"):
                if control in out:
                    for key in routes.keys() - {control}:
                        worst = rows[key].setdefault("vs_" + control, {})
                        _compare_outputs(out, key, control, worst, trial, k, tolerance)
        for row in rows.values():
            row["pass_ms"].append(sum(row["samples_ms"][-frames:]))
    for row in rows.values():
        ts = row["samples_ms"]
        row.update(median_ms=median(ts), mean_ms=sum(ts) / len(ts))
        if "misses" in row:
            row["hits"] = len(ts) - row["misses"]
    return rows


def measure(name, args, data):
    dtype = getattr(torch, args.dtype)
    if args.source:
        ref = None
        model = load_model(args.source, checkpoint=args.checkpoint, init_seed=None if args.checkpoint else 43,
                           device="cuda", dtype=dtype)
        compile_layers(model.requires_grad_(False))
    else:
        ref, models = _models(name, ["upstream", "recipe"], "cuda", dtype, False)
        model = models["recipe"][0]
    cutoff = float(model.pre_sequence[1].cutoff_sr)
    numbers, xyz, cell = read_frames(data)
    torch.cuda.synchronize()
    started = perf_counter()
    batches = [graph(numbers, x, cell=cell, cutoff=cutoff + args.skin, dtype=dtype, device="cuda")
               for x in xyz[:args.frames]]
    torch.cuda.synchronize()
    build_ms = 1000 * (perf_counter() - started)
    if not batches:
        raise ValueError("Supply at least one frame.")
    digests = sha256()
    for batch in batches:
        digests.update(tensor_digest((k, v) for k, v in batch.items() if torch.is_tensor(v)).encode())
    counts = [len(g["idx_i"]) for g in batches]
    capacity = args.capacity or math.ceil(1.125 * counts[0] / 32) * 32
    routes = {"recipe": lambda k: force_step(model, batches[k], consume=True)}
    if ref is not None:
        upstream = [_runner(name, "upstream", ref, models, g)[0] for g in batches]
        routes["upstream"] = lambda k: upstream[k]()
    for _ in range(3):
        for fn in routes.values():
            fn(0)
    rows, plans = {}, {}

    def run(plan, k):
        g = batches[k]
        return plan(g["Ra"], g["idx_i"], g["idx_j"], g.get("offsets"))

    for key, size in (("fixed", None), ("masked", capacity)):
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_allocated()
        reserved = torch.cuda.memory_reserved()
        start = perf_counter()
        plans[key] = plan = RadiusGraphReplay(model, batches[0], edge_capacity=size)
        routes[key] = lambda k, plan=plan: run(plan, k)
        run(plan, 0)
        torch.cuda.synchronize()
        rows[key] = dict(setup_ms=(perf_counter()-start) * 1000,
                         capture_peak_mib=(torch.cuda.max_memory_allocated()-before) / 2**20,
                         retained_mib=(torch.cuda.memory_reserved()-reserved) / 2**20)
        plan.hits = plan.misses = 0

    measured = measure_passes(
        routes, len(batches), len(numbers), args.repeats, batches[0]["Ra"].device,
        missed={name: lambda count, plan=plan: plan.misses > count for name, plan in plans.items()},
    )
    for key, stats in measured.items():
        rows.setdefault(key, {}).update(stats)
    return dict(model=name, dtype=args.dtype, recipe_readout="single", tensors_sha256=model_digest(model), inputs=digests.hexdigest(),
                target=numerical_target(torch.device("cuda")), cutoff=cutoff, skin=args.skin, edges=counts,
                capacity=capacity, frames=len(batches), repeats=args.repeats, build_ms=build_ms, routes=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--source", help="model definition instead of a matched upstream pair")
    mode.add_argument("--models", nargs="+", choices=NAMES, default=NAMES)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float32")
    parser.add_argument("--frames", type=int)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--capacity", type=int)
    parser.add_argument("--skin", type=float, default=0.)
    args = parser.parse_args()
    if (args.repeats < 1 or args.checkpoint and not args.source or args.frames is not None and args.frames < 1
            or args.capacity is not None and args.capacity < 1 or not 0 <= args.skin < math.inf
            or args.skin and not args.source):
        parser.error("Use positive counts. Checkpoints and a nonnegative skin require --source.")
    with np.load(args.data, allow_pickle=False) as data:
        for name in ([args.source] if args.source else args.models):
            print(json.dumps(measure(name, args, data), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
