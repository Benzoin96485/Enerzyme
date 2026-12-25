"""Measure matched fixed-graph energy and force steps on recorded coordinates."""

import argparse
import gc
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch

from enerzyme.certification.inputs import tensor_digest
from enerzyme.models.mp.fusion import compile_layers
from enerzyme.models.mp.nn.md_kernels import CHANNEL_SCHEDULES, channel_product_kernels
from enerzyme.models.mp.calibration import _copy_model, _details
from enerzyme.models.mp.fusion_cost import FusionPolicy
from enerzyme.models.mp.precision_identity import numerical_target
from .references import NAMES, build, graph, prepare, read_frames, reference, transfer


COUPLINGS = ("nequip-s", "nequip-m", "mace")
PRODUCTS = ("products", *(s for s in CHANNEL_SCHEDULES if s != "joint"))


def _adapter(name):
    if name == "mace":
        from . import mace_reference as adapter
    else:
        from . import nequip_reference as adapter
    return adapter


def _couplings(name, routes, dtype):
    adapter = _adapter(name)
    saved = torch.get_default_dtype()
    try:
        torch.set_default_dtype(dtype)
        if name == "mace":
            ref, ours, pullback = adapter.models()
        else:
            ref, ours, pullback = adapter.models(name[-1].upper(), dtype)
        nets = {k: (ours, pullback) for k in routes if k in ("recipe", *PRODUCTS)}
        if any(k.startswith("tile") for k in routes):
            nets["recipe"] = ours, pullback
        if "oeq" in routes:
            nets["oeq"] = adapter.optimized(ref), None
        return ref, nets
    finally:
        torch.set_default_dtype(saved)


def _models(name, routes, device, dtype, train):
    torch.manual_seed(43)
    if name in COUPLINGS:
        ref, models = _couplings(name, routes, dtype)
        for net in {ref, *(v[0] for v in models.values())}:
            net.to(device=device, dtype=dtype)
        for route, (model, _) in models.items():
            if route != "oeq":
                compile_layers(model)
                break
    else:
        ref = reference(name).to(device=device, dtype=dtype)
        models = {}
    for route in routes:
        if route in models or route in ("upstream", "api"):
            continue
        if route.startswith("tile") and "recipe" in models:
            original, pullback = models["recipe"]
            model = _copy_model(original)
        else:
            model = build(name, "native" if route == "native" else "recipe").to(device=device, dtype=dtype)
            pullback = transfer(name, ref, model)
        options = None
        if route.startswith("tile"):
            count, _, retain = route[4:].partition("/")
            options = FusionPolicy(receiver_tile_edges=int(count),
                                   retain_regions=list(map(int, retain.split(","))) if retain else ())
        compile_layers(model, enabled=route != "native", policy=options)
        models[route] = model, pullback
    for net in [ref, *(v[0] for v in models.values())]:
        net.train(train)
        if not train:
            net.requires_grad_(False)
    return ref, models


def _runner(name, route, upstream, models, batch, per_atom=False, tile_schedule=None):
    def finish(net, e, f):
        if net.training:
            y = e / len(batch["Ra"]) if per_atom else e
            (y.square().mean() + f.square().mean()).backward()
        return e.detach(), f.detach()

    if route in ("upstream", "api", "oeq"):
        if route == "oeq":
            upstream = models[route][0]
        if name in COUPLINGS:
            call = _adapter(name).prepare(upstream, batch, upstream.training)
        else:
            call = prepare(name, upstream, batch, upstream.training, api=route == "api")

        def run():
            upstream.zero_grad(set_to_none=True)
            return finish(upstream, *call(batch["Ra"].detach().requires_grad_()))

        return run, upstream, lambda x: x

    net, pullback = models[route]

    def step():
        net.zero_grad(set_to_none=True)
        out = net({**batch, "Ra": batch["Ra"].detach().requires_grad_()})
        return finish(net, out["E"], out["Fa"])

    if route in PRODUCTS or (route.startswith("tile") and tile_schedule):
        schedule = tile_schedule if route.startswith("tile") else ("joint" if route == "products" else route)

        def fused():
            with channel_product_kernels(schedule) as dispatch:
                fused.events = dispatch
                return step()

        return fused, net, pullback
    return step, net, pullback


def _arrays(out, model, pullback):
    e, f = out
    values = dict(E=e.flatten(), Fa=f)
    if model.training:
        params = pullback({k: p.grad for k, p in model.named_parameters() if p.requires_grad})
        layout = [(k, params[k].shape if params[k] is not None else None) for k in sorted(params)]
        values["dL"] = torch.cat([params[k].flatten() for k, shape in layout if shape is not None])
    result = {k: v.detach().cpu().double().clone() for k, v in values.items()}
    if not all(torch.isfinite(v).all() for v in result.values()):
        raise ValueError("Nonfinite prediction or derivative.")
    return result, layout if model.training else None


def _deltas(outputs, ref, tolerance):
    (outputs, actual), (ref, expected) = outputs, ref
    if actual != expected:
        raise ValueError("Different parameters contributed to the force loss.")
    diff = {}
    for k, value in outputs.items():
        if value.shape != ref[k].shape:
            raise ValueError(f"Inconsistent {k} shapes")
        delta = value - ref[k]
        diff[k] = dict(max_abs=float(delta.abs().max()), rms=float(delta.square().mean().sqrt()),
                       ref_rms=float(ref[k].square().mean().sqrt()))
        # A small global RMS can hide large relative errors in individual
        # gradients. Reuse the compiler's pointwise check and name the site.
        def fields(tensor):
            if k != "dL":
                return {k: tensor}
            sizes = {name: shape.numel() for name, shape in expected if shape is not None}
            return dict(zip(sizes, tensor.split(list(sizes.values())), strict=True))

        diff[k].update(_details(fields(ref[k]), fields(value), tolerance))
    return diff


def _capture(name, steps, rows, batch):
    from enerzyme.models.mp.replay import ForceLossReplay, RadiusGraphReplay
    from .capture import ReferenceReplay

    device = batch["Ra"].device
    for route in ("upstream", "recipe"):
        fn, model, pullback = steps[route]
        fn()  # exclude lazy module initialization from capture time
        gc.collect()
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
        base = torch.cuda.memory_allocated(device)
        reserved = torch.cuda.memory_reserved(device)
        torch.cuda.reset_peak_memory_stats(device)
        start = perf_counter()
        if route == "upstream":
            ref = ReferenceReplay(name, model, batch)
            def step():
                return ref.step(batch)
        elif model.training:
            compiled = ForceLossReplay(model, batch, edge_capacity=len(batch["idx_i"]))
            model = compiled.model
            y = batch["Ra"].new_zeros(1)
            dy = torch.zeros_like(batch["Ra"])

            def step():
                return compiled(batch["Ra"], batch["idx_i"], batch["idx_j"], y, dy, batch.get("offsets"))[1:]
        else:
            compiled = RadiusGraphReplay(model, batch)

            def step():
                return compiled(batch["Ra"], batch["idx_i"], batch["idx_j"], batch.get("offsets"))
        step()
        torch.cuda.synchronize(device)
        label = route + "_replay"
        steps[label] = step, model, pullback
        rows[label] = dict(samples_ms=[], peak_mib=None, capture_ms=1e3 * (perf_counter() - start),
                           capture_peak_mib=(torch.cuda.max_memory_allocated(device) - base) / 2**20,
                           retained_mib=(torch.cuda.memory_reserved(device) - reserved) / 2**20)
    return compiled


def _ooms(device):
    return torch.cuda.memory_stats(device).get("num_ooms", 0) if device.type == "cuda" else 0


def _allocation_failure(error, device, before):
    # Stable-ABI extensions can turn an allocator failure into a generic
    # dispatcher error. Do not hide unrelated errors during recovery.
    return (isinstance(error, torch.cuda.OutOfMemoryError)
            or "CUDA out of memory" in str(error) or _ooms(device) > before)


def _recover_reference(steps, rows, results):
    # Check a failed publisher route outside timing. Large unsaved
    # intermediates may still exceed device capacity even with offload.
    for ref in ("upstream", "oeq"):
        if ref in results:
            break
        if ref not in rows:
            continue
        fn, upstream, identity = steps[ref]
        device = next(upstream.parameters()).device
        before = _ooms(device)
        try:
            with torch.autograd.graph.save_on_cpu():
                results[ref] = _arrays(fn(), upstream, identity)
            rows[ref]["correctness_only"] = "saved tensors offloaded to CPU"
            break
        except RuntimeError as error:
            if not _allocation_failure(error, device, before):
                raise
            rows[ref]["offload_error"] = "CUDA OOM"
        upstream.zero_grad(set_to_none=True)
        gc.collect()
        torch.cuda.empty_cache()


def _measure(name, routes, nets, batch, warmup, repeats, offload_reference, replay=False, per_atom=False,
             tile_schedule=None):
    device = batch["Ra"].device
    cuda = device.type == "cuda"
    steps = {r: _runner(name, r, *nets, batch, per_atom, tile_schedule) for r in routes}
    rows = {r: dict(samples_ms=[], peak_mib=None) for r in routes}
    if replay:
        captured = _capture(name, steps, rows, batch)
        routes = list(steps)
    results = {}

    def run(route, measure):
        fn, model, pullback = steps[route]
        model.zero_grad(set_to_none=True)
        if cuda:
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            base = torch.cuda.memory_allocated(device)
        start = perf_counter()
        out = fn()
        if cuda:
            torch.cuda.synchronize(device)
        elapsed = (perf_counter() - start) * 1e3
        if measure:
            row = rows[route]
            row["samples_ms"].append(elapsed)
            if cuda:
                peak = torch.cuda.max_memory_allocated(device) - base
                row["peak_mib"] = max(row["peak_mib"] or 0., peak / 2**20)
            if route not in results:
                results[route] = _arrays(out, model, pullback)
                if route.startswith("tile"):
                    row["receiver_plan"] = model.layer_plan.receiver_plan.describe()
                    row["tile_schedule"] = tile_schedule
                if hasattr(fn, "events"):
                    row["forward_dispatch"] = fn.events
            if "forward_dispatch" in row and row["forward_dispatch"] != fn.events:
                raise ValueError("The channel product dispatch changed between timed steps.")

    # Reverse the order on alternate trials. Never time a failed path.
    for i in range(warmup + repeats):
        for route in (routes if i % 2 == 0 else routes[::-1]):
            if "error" in rows[route]:
                continue
            before = _ooms(device)
            try:
                run(route, i >= warmup)
            except RuntimeError as error:
                if not cuda or not _allocation_failure(error, device, before):
                    raise
                rows[route] = dict(error="CUDA OOM")
            if "error" in rows[route]:
                steps[route][1].zero_grad(set_to_none=True)
                results.pop(route, None)
                gc.collect()
                torch.cuda.empty_cache()
    if replay and captured.misses:
        raise ValueError("Static replay fell back to eager evaluation.")
    if offload_reference:
        _recover_reference(steps, rows, results)
    tolerance = 1.e-8 if batch["Ra"].dtype == torch.float64 else 1.e-4
    for route, outputs in results.items():
        if "error" in rows[route]:
            continue
        rows[route]["median_ms"] = median(rows[route]["samples_ms"])
        for ref in ("upstream", "native", "recipe", "oeq"):
            if ref in results and ref != route:
                rows[route]["pointwise_tolerance"] = tolerance
                rows[route][f"vs_{ref}"] = _deltas(outputs, results[ref], tolerance)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", nargs="+", type=Path, help="NPZ containing z, R (or r), optional fixed cell")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--models", nargs="+", choices=NAMES + COUPLINGS, default=NAMES)
    parser.add_argument("--routes", nargs="+", choices=("upstream", "api", "recipe", "native", "oeq", *PRODUCTS),
                        default=["upstream", "recipe"])
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float32")
    parser.add_argument("--tile", action="append", default=[], metavar="EDGES[/KEEP]",
                        help="receiver edge budget and optional retained regions, e.g. 65536/0,2")
    parser.add_argument("--tile-schedule", choices=CHANNEL_SCHEDULES,
                        help="combine a channel schedule with each receiver tile run")
    parser.add_argument("--frames", nargs="+", type=int, default=[0])
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--replay", action="store_true", help="also capture upstream and recipe for CUDA runs")
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--per-atom", action="store_true",
                        help="in training, square energy per atom to isolate amplification by system size")
    parser.add_argument("--offload-reference", action="store_true",
                        help="after publisher OOM use host storage to check outputs outside timing, in upstream then OEQ order")
    args = parser.parse_args()
    args.routes.extend("tile" + spec for spec in args.tile)
    if min(args.warmup, args.repeats) < 1 or min(args.frames) < 0:
        parser.error("Use positive counts and nonnegative frame indices.")
    if len(set(args.frames)) != len(args.frames):
        parser.error("Use distinct frame indices.")
    if len(set(args.routes)) != len(args.routes):
        parser.error("Use each route once")
    if args.per_atom and (not args.train or args.replay):
        parser.error("--per-atom requires --train without replay.")
    if args.replay and (args.device != "cuda" or set(args.routes) != {"upstream", "recipe"}):
        parser.error("--replay requires CUDA and the two default routes")
    if args.tile_schedule and not args.tile:
        parser.error("--tile-schedule requires --tile")
    if set(args.models).intersection(COUPLINGS):
        if args.replay or set(args.routes).intersection({"api", "native"}):
            parser.error("Use upstream, recipe, a product schedule, tiles or oeq without replay for NequIP and MACE.")
    if args.tile_schedule or set(args.routes).intersection({*PRODUCTS, "oeq"}):
        if set(args.models) - set(COUPLINGS) or args.device != "cuda" or args.dtype != "float32":
            parser.error("Use CUDA FP32 and the NequIP or MACE models for product schedules and oeq.")
    device, dtype = torch.device(args.device), getattr(torch, args.dtype)
    target = numerical_target(device)
    for name in args.models:
        nets = _models(name, args.routes, device, dtype, args.train)
        weights = tensor_digest(nets[0].named_parameters())
        for path in args.data:
            with np.load(path, allow_pickle=False) as data:
                z, positions, cell = read_frames(data)
            for frame in args.frames:
                batch = graph(z, positions[frame], cell=cell, device=device, dtype=dtype)
                if cell is not None and name in COUPLINGS:
                    batch["cell"] = batch["Ra"].new_tensor(cell)
                row = dict(model=name, target=target, dtype=args.dtype, train=args.train,
                           seed=123 if name.startswith("nequip-") else 43, parameters=weights, system=path.stem, frame=frame, atoms=len(z), edges=len(batch["idx_i"]),
                           periodic=cell is not None, image_adapter=cell is not None and name == "equiformer",
                           inputs=tensor_digest((k, v) for k, v in batch.items() if torch.is_tensor(v)))
                if args.train:
                    row["energy_loss"] = "per_atom" if args.per_atom else "total"
                row["routes"] = _measure(name, args.routes, nets, batch, args.warmup, args.repeats,
                                         args.offload_reference, args.replay, args.per_atom, args.tile_schedule)
                print(json.dumps(row, allow_nan=False), flush=True)
                del batch
        del nets
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
