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

from enerzyme.certification import load_model
from enerzyme.certification.inputs import model_digest, tensor_digest
from enerzyme.diagnostics.harness import force_step
from enerzyme.models.mp.fusion import compile_layers
from enerzyme.models.mp.precision_identity import numerical_target
from enerzyme.models.mp.replay import RadiusGraphReplay
from .bench_references import _models, _runner
from .references import NAMES, graph, read_frames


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

    times = {k: [] for k in routes}
    worst = {}
    for trial in range(args.repeats):
        for k in range(len(batches)):
            order = list(routes)
            if (trial + k) % 2:
                order.reverse()
            out = {}
            for key in order:
                torch.cuda.synchronize()
                start = perf_counter()
                out[key] = routes[key](k)
                torch.cuda.synchronize()
                times[key].append(1000 * (perf_counter() - start))
            if trial == 0:
                for key in routes.keys() - {"recipe"}:
                    for field, x, y in zip(("E", "Fa"), out["recipe"], out[key], strict=True):
                        delta = (x.reshape(-1).double() - y.reshape(-1).double()).abs()
                        value = float(delta.max())
                        if not math.isfinite(value):
                            raise ValueError("Nonfinite replay difference.")
                        if value >= worst.setdefault(key, {}).get(field, {}).get("max_abs", -1):
                            worst[key][field] = dict(frame=k, max_abs=value)
    for key, ts in times.items():
        row = rows.setdefault(key, {})
        row.update(median_ms=median(ts), mean_ms=sum(ts)/len(ts), samples_ms=ts)
        if key in plans:
            row.update(hits=plans[key].hits, misses=plans[key].misses)
        if key != "recipe":
            row["vs_recipe"] = worst[key]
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
