"""Measure matched fixed-graph energy and force steps on recorded coordinates."""

import argparse
from contextlib import nullcontext
import gc
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch

from enerzyme._execution import measurement_order
from enerzyme.certification.inputs import tensor_digest
from enerzyme.models.mp.fusion import compile_layers
from enerzyme.models.mp.nn.md_kernels import CHANNEL_SCHEDULES, channel_product_kernels
from enerzyme.models.mp.calibration import _copy_model, _details
from enerzyme.models.mp.fusion_cost import FusionPolicy, trace_fusions
from enerzyme.models.mp.precision_identity import numerical_target
from . import references, vector_reference
from .references import FIXED_GRAPH_MODELS, NAMES, graph, read_frames


COUPLINGS = ("nequip-s", "nequip-m", "mace", "allegro")
OPTIMIZED = ("oeq", "cueq")
PRODUCTS = ("products", "polynomial_lift", *(s for s in CHANNEL_SCHEDULES if s != "joint"))


MOMENTS = ("moments", "polynomial_moments")
STATIC_CG = ("packed_cg", "indexed_cg")
VECTORS = ("et", "visnet")
VECTOR_TRIALS = {
    "transport": ["cuda_transport_sum"],
    "rejection": ["cuda_rejection_inner"],
    "transport_rejection": ["cuda_transport_sum", "cuda_rejection_inner"],
    "projected_transport": ["radial_projection", "cuda_transport_sum"],
    "projected_transport_rejection": ["radial_projection", "cuda_transport_sum", "cuda_rejection_inner"],
}
TRIALS = {
    **VECTOR_TRIALS,
    **{name: [name] for name in STATIC_CG},
    "angular_bmm": ["angular_bmm"],
    "moments": ["receiver_moments_bmm"],
    "polynomial_moments": ["polynomial_channel_products", "receiver_moments_bmm"],
}


class _RecipeTrial(FusionPolicy):
    """Time a requested compiler candidate. Never create an accepted profile."""

    def decide(self, hardware, workload, workspace, **kwargs):
        wanted = workload.get("operations") == self.operations
        return wanted and workspace <= self.workspace_bytes, "requested control", None


def _adapter(name):
    if name == "mace":
        from . import mace_reference as adapter
    else:
        from . import nequip_reference as adapter
    return adapter


def _couplings(name, routes, dtype, seed, allegro_lmax=1, release=None):
    adapter = _adapter(name)
    saved = torch.get_default_dtype()
    try:
        torch.set_default_dtype(dtype)
        if release is not None:
            ref, ours, pullback = release.comparison(dtype)
        elif name == "mace":
            ref, ours, pullback = adapter.models()
        else:
            size = name if name == "allegro" else name[-1].upper()
            options = {"allegro_lmax": allegro_lmax} if name == "allegro" and allegro_lmax != 1 else {}
            ref, ours, pullback = adapter.models(size, dtype, seed=seed, **options)
        nets = {k: (ours, pullback) for k in routes if k in ("recipe", *PRODUCTS) or k.startswith("local")}
        if any(k.startswith("tile") or k in MOMENTS + STATIC_CG for k in routes):
            nets["recipe"] = ours, pullback
        if "oeq" in routes:
            nets["oeq"] = adapter.optimized(ref), None
        if "cueq" in routes:
            nets["cueq"] = adapter.cueq(ref), None
        return ref, nets
    finally:
        torch.set_default_dtype(saved)


def _seed(name, seed):
    if seed is not None:
        return seed
    return 123 if name.startswith("nequip-") or name in ("allegro", *VECTORS) else 43


def _models(name, routes, device, dtype, train, seed=None, *, allegro_lmax=1, match_basis=False, release=None):
    adapter = vector_reference if name in VECTORS else references
    if name in VECTORS:
        seed = _seed(name, seed)
    torch.manual_seed(43 if seed is None else seed)
    if name == "spookynet":
        ref, models = release.comparison(routes, device, dtype)
    elif name in COUPLINGS:
        ref, models = _couplings(name, routes, dtype, _seed(name, seed), allegro_lmax, release)
        for net in {ref, *(v[0] for v in models.values())}:
            # The published models keep FP64 species tables and basis frequencies.
            net.to(device=device, dtype=dtype if release is None else None)
        for route, (model, _) in models.items():
            if route not in OPTIMIZED:
                compile_layers(model)
                break
    else:
        ref = release.reference() if release is not None else adapter.reference(name)
        ref.to(device=device, dtype=dtype)
        models = {}
    for route in routes:
        if route in models or route in ("upstream", "api"):
            continue
        if "recipe" in models and (route.startswith("tile") or route in MOMENTS + STATIC_CG
                                   or route in VECTOR_TRIALS):
            original, pullback = models["recipe"]
            model = _copy_model(original)
        elif name == "et" and release is not None:
            model, pullback = release.convert(ref, "native" if route == "native" else "recipe")
        else:
            model = adapter.build(name, "native" if route == "native" else "recipe").to(device=device, dtype=dtype)
            pullback = adapter.transfer(name, ref, model)
            if match_basis:
                from .gemnet_reference import match_basis_constants

                match_basis_constants(ref, model)
        options = None
        if route in TRIALS:
            limit = 1 if route == "angular_bmm" else 4 if route in VECTOR_TRIALS else 12
            options = _RecipeTrial(algebra=True, max_variants=limit, workspace_bytes=32 << 30)
            options.operations = TRIALS[route]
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


def _runner(name, route, upstream, models, batch, per_atom=False, tile_schedule=None, *, reset=True):
    """Standalone calls clear gradients. Paired timers clear them once outside the step."""
    supervised = name == "et" and "E" in batch
    if supervised:
        from .et_release import AspirinRelease

        if per_atom:
            raise ValueError("Published ET uses the labeled total energy loss.")
        batch = batch.copy()
        target, forces = batch.pop("E"), batch.pop("Fa")
        weights = AspirinRelease.loss_weights
    counts = batch.get("N", ())
    sizes = batch["Ra"].new_tensor(counts) if per_atom and len(counts) > 1 else None

    def finish(net, e, f):
        if net.training and supervised:
            if e.numel() != target.numel() or f.shape != forces.shape:
                raise ValueError("ET energy and force labels must match their predictions.")
            (weights["E"] * (e.reshape_as(target) - target).square().mean()
             + weights["Fa"] * (f - forces).square().mean()).backward()
        elif net.training:
            y = e
            if per_atom:
                y = e / len(batch["Ra"]) if sizes is None else e.reshape_as(sizes) / sizes
            (y.square().mean() + f.square().mean()).backward()
        return e.detach(), f.detach()

    if route in ("upstream", "api", *OPTIMIZED):
        if route in OPTIMIZED:
            upstream = models[route][0]
        if name == "spookynet":
            from . import spookynet_release

            call = spookynet_release.prepare(upstream, batch, upstream.training)
        elif name in VECTORS:
            call = vector_reference.prepare(name, upstream, batch, upstream.training)
        elif name in COUPLINGS:
            call = _adapter(name).prepare(upstream, batch, upstream.training)
        else:
            call = references.prepare(name, upstream, batch, upstream.training, api=route == "api")

        def run():
            if reset:
                upstream.zero_grad(set_to_none=True)
            return finish(upstream, *call(batch["Ra"].detach().requires_grad_()))

        return run, upstream, vector_reference.complete if name in VECTORS else (lambda x: x)

    net, pullback = models[route]

    if route.startswith("local"):
        from functools import partial
        from enerzyme.models.mp.recipe import local_energy_forces

        evaluate = partial(local_energy_forces, net, tile_edges=int(route[5:]))
    else:
        evaluate = net

    def step():
        if reset:
            net.zero_grad(set_to_none=True)
        out = evaluate({**batch, "Ra": batch["Ra"].detach().requires_grad_()})
        return finish(net, out["E"], out["Fa"])

    if route in TRIALS:
        def trial():
            with trace_fusions() as events:
                result = step()
            chosen = [e for e in events if e["selected"] and e["workload"].get("operations") == TRIALS[route]]
            if len(chosen) != 1:
                raise RuntimeError(f"{route} unavailable or declined for this graph.")
            event, = chosen
            trial.events = dict(sites=event["workload"]["sites"],
                                workspace_bound=max(event["workspace_bytes"], event.get("backend_workspace_bytes", 0)))
            if route in VECTOR_TRIALS:
                trial.events["operations"] = event["workload"]["operations"]
            return result

        return trial, net, pullback
    tiled = route.startswith(("tile", "local"))
    if route in PRODUCTS or (tiled and tile_schedule):
        schedule = tile_schedule if tiled else ("joint" if route == "products" else route)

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
            if k not in ("dL", "mixed"):
                return {k: tensor}
            sizes = {name: shape.numel() for name, shape in expected if shape is not None}
            return dict(zip(sizes, tensor.split(list(sizes.values())), strict=True))

        diff[k].update(_details(fields(ref[k]), fields(value), tolerance))
    return diff


def _require_dispatch(route, counts, name=None):
    """Do not report a refused contraction as an optimized measurement."""
    if not counts["attempts"] or counts["executed"] != counts["attempts"] or counts.get("backward_fallback"):
        raise ValueError(f"Incomplete {route} dispatch: {counts}")
    if name == "allegro" and route == "grouped" and counts.get("packed_cg") != counts["executed"]:
        raise ValueError(f"Incomplete packed coupling dispatch: {counts}")
    if route in ("polynomial", "polynomial_lift") and counts.get("polynomial") != counts["executed"]:
        raise ValueError(f"Incomplete polynomial dispatch: {counts}")
    if route == "polynomial_lift" and (
        not counts.get("lift") or counts["lift"] != counts.get("lift_attempts") or counts.get("lift_fallback")
    ):
        raise ValueError(f"Incomplete weighted lift dispatch: {counts}")
    check = {"direct": "launches", "channels_last": "reordered", "segmented": "segmented"}.get(route)
    if check and not counts[check]:
        raise ValueError(f"The requested {route} schedule did not execute: {counts}")


def _capture_route(name, route, model, batch, weight):
    from enerzyme.models.mp.replay import ForceLossReplay, RadiusGraphReplay
    from .capture import ReferenceReplay

    if route in ("upstream", *OPTIMIZED):
        adapter = _adapter(name) if name in COUPLINGS else None
        ref = ReferenceReplay(name, model, batch, adapter=adapter, energy_weight=weight)
        return ref.step, model, None

    # Keep the same channel request during capture and every invocation.
    # Each route owns its snapshot and, for training, its own gradients.
    def context():
        if route in PRODUCTS:
            return channel_product_kernels("joint" if route == "products" else route)
        return nullcontext()

    x, i, j = batch["Ra"], batch["idx_i"], batch["idx_j"]
    inputs = {k: v for k, v in batch.items() if k != "cell"}
    with context() as counts:
        if model.training:
            capacity = None if name in COUPLINGS else len(i)
            capture = ForceLossReplay(model, inputs, edge_capacity=capacity, energy_weight=weight)
            model = capture.model
            labels = x.new_zeros(1), torch.zeros_like(x)
        else:
            capture = RadiusGraphReplay(model, inputs)
            labels = ()
        if counts is not None:
            _require_dispatch(route, counts, name)

    def step():
        with context():
            out = capture(x, i, j, *labels, batch.get("offsets"))
            return out[-2:]

    if counts is not None:
        step.capture_dispatch = counts.copy()
    return step, model, capture


def _capture(name, route, base_step, batch, per_atom):
    device = batch["Ra"].device
    weight = 1. / len(batch["Ra"])**2 if per_atom else 1.
    fn, model, pullback = base_step
    model.zero_grad(set_to_none=True)
    fn()  # exclude lazy module initialization from capture time
    model.zero_grad(set_to_none=True)
    gc.collect()
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    base = torch.cuda.memory_allocated(device)
    reserved = torch.cuda.memory_reserved(device)
    torch.cuda.reset_peak_memory_stats(device)
    start = perf_counter()
    step, model, capture = _capture_route(name, route, model, batch, weight)
    step()
    torch.cuda.synchronize(device)
    row = dict(samples_ms=[], peak_mib=None, capture_ms=1e3 * (perf_counter() - start),
               capture_peak_mib=(torch.cuda.max_memory_allocated(device) - base) / 2**20,
               retained_mib=(torch.cuda.memory_reserved(device) - reserved) / 2**20)
    if hasattr(step, "capture_dispatch"):
        row["capture_dispatch"] = step.capture_dispatch
    return (step, model, pullback), row, capture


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
    for ref in ("upstream", *OPTIMIZED):
        if ref in results:
            break
        if ref not in rows:
            continue
        fn, upstream, identity = steps[ref]
        device = next(upstream.parameters()).device
        before = _ooms(device)
        try:
            def observe():
                upstream.zero_grad(set_to_none=True)
                with torch.autograd.graph.save_on_cpu():
                    results[ref] = _arrays(fn(), upstream, identity)

            if ref == "cueq":
                rows[ref]["offload_dispatch"] = _adapter("allegro").cueq_dispatch(upstream, observe)
            else:
                observe()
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
             tile_schedule=None, check_repeats=False, *, model_dtype=None):
    device = batch["Ra"].device
    cuda = device.type == "cuda"
    steps = {r: _runner(name, r, *nets, batch, per_atom, tile_schedule, reset=False) for r in routes}
    rows = {r: dict(samples_ms=[], peak_mib=None) for r in routes}
    results = {}
    # The input precision may exceed that of the network being compared.
    tolerance = 1.e-8 if (model_dtype or batch["Ra"].dtype) == torch.float64 else 1.e-4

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
                if check_repeats:
                    row.update(repeat_checks=[], pointwise_tolerance=tolerance)
                if route.startswith("tile"):
                    row["receiver_plan"] = model.layer_plan.receiver_plan.describe()
                    row["tile_schedule"] = tile_schedule
                if route.startswith("local"):
                    row.update(local_edges=int(route[5:]), tile_schedule=tile_schedule)
                if hasattr(fn, "events"):
                    if route in PRODUCTS:
                        _require_dispatch(route, fn.events, name)
                    elif tile_schedule in ("bmm", "polynomial", "segmented"):
                        _require_dispatch(tile_schedule, fn.events)
                    row["forward_dispatch"] = fn.events
            elif check_repeats:
                # Copy only this sample, after timing and peak measurement.
                # Keep the first control fixed so both sides can show drift.
                current = _arrays(out, model, pullback)
                check = dict(sample=len(row["samples_ms"]), vs_first=_deltas(current, results[route], tolerance))
                for control in ("upstream", *OPTIMIZED):
                    if control in results:
                        if control != route:
                            check[f"vs_{control}_first"] = _deltas(current, results[control], tolerance)
                        break
                row["repeat_checks"].append(check)
            if "forward_dispatch" in row and row["forward_dispatch"] != fn.events:
                raise ValueError("The channel product dispatch changed between timed steps.")

    # Restart the design after warmups. Record actual timed positions
    # even when a competing path exhausts device memory.
    for i in range(warmup + repeats):
        position = 0
        for route in measurement_order(routes, i if i < warmup else i - warmup):
            if "error" in rows[route]:
                continue
            before = _ooms(device)
            try:
                if i == 0 and route == "cueq":
                    rows[route]["warmup_dispatch"] = _adapter(name).cueq_dispatch(
                        steps[route][1], lambda: run("cueq", False)
                    )
                    if warmup:
                        continue
                run(route, i >= warmup)
                if i >= warmup:
                    rows[route].setdefault("sample_positions", []).append(position)
                    position += 1
            except RuntimeError as error:
                if not cuda or not _allocation_failure(error, device, before):
                    raise
                rows[route] = dict(error="CUDA OOM")
            if "error" in rows[route]:
                steps[route][1].zero_grad(set_to_none=True)
                results.pop(route, None)
                gc.collect()
                torch.cuda.empty_cache()

    def replay_one(route, label):
        # A graph retains its activation pool. Recording all routes at
        # once can exhaust the device even when each fits comfortably.
        steps[label], rows[label], capture = _capture(name, route, steps[route], batch, per_atom)
        for i in range(warmup + repeats):
            run(label, i >= warmup)
        if capture is not None and capture.misses:
            raise ValueError("Static replay fell back to eager evaluation.")

    if replay:
        for _, model, _ in steps.values():
            model.zero_grad(set_to_none=True)
        for route in routes:
            label = route + "_replay"
            if "error" in rows[route]:
                rows[label] = dict(error="Skipped after eager OOM")
                continue
            before = _ooms(device)
            try:
                replay_one(route, label)
            except RuntimeError as error:
                if not _allocation_failure(error, device, before):
                    raise
                rows[label] = dict(error="CUDA OOM during capture or replay")
                results.pop(label, None)
            finally:
                if label in steps:
                    steps.pop(label)[1].zero_grad(set_to_none=True)
                gc.collect()
                torch.cuda.empty_cache()
    if offload_reference:
        _recover_reference(steps, rows, results)
    for route, outputs in results.items():
        if "error" in rows[route]:
            continue
        rows[route]["median_ms"] = median(rows[route]["samples_ms"])
        controls = (route.replace("polynomial_lift", "polynomial"),) if route.startswith("polynomial_lift") else ()
        for ref in ("upstream", "native", "recipe", *OPTIMIZED, *controls):
            if ref in results and ref != route:
                rows[route]["pointwise_tolerance"] = tolerance
                rows[route][f"vs_{ref}"] = _deltas(outputs, results[ref], tolerance)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", nargs="+", type=Path, help="NPZ containing z, R (or r), optional fixed cell")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--models", nargs="+", default=NAMES,
                        choices=FIXED_GRAPH_MODELS + COUPLINGS + VECTORS + ("spookynet",))
    parser.add_argument("--routes", nargs="+", choices=("upstream", "api", "recipe", "native",
                                                        *TRIALS, *OPTIMIZED, *PRODUCTS),
                        default=["upstream", "recipe"])
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float32")
    parser.add_argument("--match-basis-constants", action="store_true",
                        help="FP64 GemNet-T diagnostic. Use the author's rounded constants on both sides.")
    parser.add_argument("--tile", action="append", default=[], metavar="EDGES[/KEEP]",
                        help="receiver edge budget and optional retained regions, e.g. 65536/0,2")
    parser.add_argument("--local-edges", action="append", type=int, default=[], metavar="EDGES",
                        help="train with complete local energies by receiver, one tile budget per run")
    parser.add_argument("--tile-schedule", choices=CHANNEL_SCHEDULES,
                        help="combine a channel schedule with each receiver tile run")
    parser.add_argument("--et-release", type=Path, help="pinned TorchMD-ET MD17 aspirin ZIP")
    parser.add_argument("--center-energy", action="store_true",
                        help="subtract the published ET molecular offset from both predictions and targets")
    parser.add_argument("--spookynet-release", type=Path,
                        help="OUnke/SpookyNet public parameters.pth. Supply molecular Q and S in each NPZ")
    parser.add_argument("--allegro-release", type=Path,
                        help="pinned OAM-L (16980200) or OAM-S (23472045) .nequip.zip")
    parser.add_argument("--allegro-fp32-geometry", action="store_true",
                        help="diagnostic only, downcast the publisher's usual FP64 inputs on both sides")
    parser.add_argument("--allegro-lmax", type=int, choices=(1, 2, 3),
                        help="set the same maximum degree in both Allegro implementations")
    parser.add_argument("--frames", nargs="+", type=int, default=[0])
    parser.add_argument("--seed", type=int,
                        help="publisher seed, default 123 for NequIP, Allegro, ET and ViSNet, 43 otherwise")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--check-repeats", action="store_true",
                        help="check each later sample against the first sample of its route and of a publisher control when available")
    parser.add_argument("--replay", action="store_true", help="time a separate CUDA graph for each route")
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--per-atom", action="store_true",
                        help="in training, square energy per atom to isolate amplification by system size")
    parser.add_argument("--offload-reference", action="store_true",
                        help="after publisher OOM use host storage to check outputs outside timing, starting with upstream")
    args = parser.parse_args()
    if args.allegro_fp32_geometry and (args.allegro_release is None or args.dtype != "float32"):
        parser.error("--allegro-fp32-geometry requires --allegro-release with a float32 model.")
    release = None
    if args.allegro_release is not None:
        if args.models != ["allegro"] or args.seed is not None or args.allegro_lmax is not None or args.tile:
            parser.error("Use --allegro-release with --models allegro without seed, lmax or --tile.")
        from .allegro_release import AllegroRelease

        release = AllegroRelease(args.allegro_release, fp32_geometry=args.allegro_fp32_geometry)
        args.allegro_lmax = release.lmax
    elif args.allegro_lmax is None:
        args.allegro_lmax = 1
    if args.spookynet_release is not None or "spookynet" in args.models:
        if (args.models != ["spookynet"] or args.spookynet_release is None or args.seed is not None
                or args.tile or args.replay or set(args.routes) - {"upstream", "native", "recipe"}):
            parser.error("Use --models spookynet --spookynet-release with upstream, native or recipe and no seed.")
        from . import spookynet_release

        release = spookynet_release.SpookyNetRelease(args.spookynet_release)
    if args.et_release is not None:
        if args.models != ["et"] or args.seed is not None or args.per_atom or args.tile or args.replay:
            parser.error("Use --et-release with --models et and no seed, --per-atom, --tile or --replay.")
        from .et_release import AspirinRelease

        release = AspirinRelease(args.et_release, centered=args.center_energy)
    elif args.center_energy:
        parser.error("--center-energy requires --et-release.")
    args.routes.extend("tile" + spec for spec in args.tile)
    local = [f"local{n}" for n in args.local_edges]
    if local:
        if (args.models != ["allegro"] or not args.train or min(args.local_edges) <= 0
                or args.tile_schedule not in (None, "polynomial")):
            parser.error("Use positive --local-edges with Allegro --train and optional --tile-schedule polynomial.")
        args.routes.extend(local)
    vector_trials = set(args.routes).intersection(VECTOR_TRIALS)
    if vector_trials and (args.device != "cuda" or set(args.models) - set(VECTORS)):
        parser.error("Use CUDA and ET or ViSNet for vector contraction trials.")
    if any("rejection" in route for route in vector_trials) and args.models != ["visnet"]:
        parser.error("Use rejection trials with --models visnet.")
    if "projected_transport" in vector_trials and args.models != ["et"]:
        parser.error("Use projected_transport with ET and projected_transport_rejection with ViSNet.")
    if set(args.models).intersection(VECTORS) and (
        args.replay or set(args.routes) - {"upstream", "native", "recipe", *VECTOR_TRIALS}
    ):
        parser.error("Use eager upstream, native, recipe or vector trials for ET and ViSNet.")
    if set(args.routes).intersection(STATIC_CG) and (args.models != ["allegro"] or args.device != "cpu"):
        parser.error("Use the shared angular projection controls with Allegro on CPU.")
    if set(args.routes).intersection(MOMENTS) and (args.models != ["allegro"] or args.replay):
        parser.error("Use moment controls with eager Allegro.")
    if "angular_bmm" in args.routes and args.models != ["gemnet-t"]:
        parser.error("Only gemnet-t in this suite has a compatible angular_bilinear contraction.")
    if args.match_basis_constants and (args.models != ["gemnet-t"] or args.dtype != "float64"):
        parser.error("--match-basis-constants requires --models gemnet-t --dtype float64")
    if min(args.warmup, args.repeats) < 1 or min(args.frames) < 0:
        parser.error("Use positive counts and nonnegative frame indices.")
    if args.check_repeats and args.repeats < 2:
        parser.error("--check-repeats requires at least two timed samples.")
    if len(set(args.frames)) != len(args.frames):
        parser.error("Use distinct frame indices.")
    if len(set(args.routes)) != len(args.routes):
        parser.error("Use each route once")
    if args.per_atom and not args.train:
        parser.error("--per-atom requires --train.")
    if args.replay:
        if args.device != "cuda" or args.tile or local or "upstream" not in args.routes:
            parser.error("--replay requires a CUDA comparison with upstream and no tiles.")
        if set(args.models) - set(COUPLINGS) and set(args.routes) != {"upstream", "recipe"}:
            parser.error("For molecular controls use --replay with the two default routes.")
    if args.tile_schedule and not (args.tile or local):
        parser.error("--tile-schedule requires --tile or --local-edges")
    if args.allegro_lmax != 1 and args.models != ["allegro"]:
        parser.error("Use --allegro-lmax only for Allegro.")
    if "allegro" in args.models:
        choices = {"upstream", "recipe", "cueq", "polynomial", "polynomial_lift", "moments", *local}
        if args.allegro_lmax > 1 and args.device == "cuda" and args.dtype == "float32":
            choices.add("polynomial_moments")
        if args.allegro_lmax == 1:
            choices.update(("products", "direct"))
        elif args.device == "cpu":
            choices.update(("grouped", *STATIC_CG))
        if args.models != ["allegro"] or set(args.routes) - choices:
            parser.error("Run Allegro separately with " + ", ".join(sorted(choices)))
        if ({"cueq", "direct", "polynomial", "polynomial_lift"}.intersection(args.routes) or args.tile_schedule == "polynomial") and (
            args.device != "cuda" or args.dtype != "float32"
        ):
            parser.error("Use CUDA FP32 for direct, polynomial, polynomial_lift and cueq.")
    elif {"cueq", "direct", "polynomial", "polynomial_lift"}.intersection(args.routes) or args.tile_schedule in ("direct", "polynomial"):
        parser.error("Use direct, polynomial, polynomial_lift and cueq in the Allegro comparison.")
    elif set(args.models).intersection(COUPLINGS) and set(args.routes).intersection({"api", "native"}):
        parser.error("Use upstream, recipe, a product schedule, tiles or oeq for NequIP and MACE.")
    elif "bmm" in args.routes or args.tile_schedule == "bmm":
        incompatible = set(args.routes).intersection({*PRODUCTS, "oeq"}) - {"bmm"}
        if (args.device != "cpu" or set(args.models) - set(COUPLINGS)
                or incompatible or args.tile_schedule not in (None, "bmm")):
            parser.error("Use bmm with CPU NequIP or MACE and no CUDA schedules.")
    elif args.tile_schedule or set(args.routes).intersection({*PRODUCTS, "oeq"}):
        schedules = set(args.routes).intersection({*PRODUCTS, "oeq"})
        if args.tile_schedule:
            schedules.add(args.tile_schedule)
        if set(args.models) - set(COUPLINGS) or args.device != "cuda":
            parser.error("Use CUDA and the NequIP or MACE models for these product schedules and oeq.")
        if args.dtype != "float32" and schedules - {"segmented", "oeq"}:
            parser.error("Use segmented and/or oeq for CUDA FP64 product schedules.")
    device, dtype = torch.device(args.device), getattr(torch, args.dtype)
    for name in args.models:
        nets = _models(name, args.routes, device, dtype, args.train, args.seed, allegro_lmax=args.allegro_lmax,
                       match_basis=args.match_basis_constants, release=release)
        target = numerical_target(device)
        weights = tensor_digest(nets[0].named_parameters())
        for path in args.data:
            with np.load(path, allow_pickle=False) as data:
                z, positions, cell = read_frames(data)
                if args.et_release is not None:
                    if cell is not None or sorted(z) != [1] * 8 + [6] * 9 + [8] * 4:
                        parser.error("Use nonperiodic MD17 aspirin inputs for the published ET model.")
                    positions = positions.astype(np.float32)
                    if args.train:
                        if "E" not in data or "F" not in data:
                            parser.error("Include E and F labels in MD17 units with --et-release --train.")
                        energy, forces = release.labels(data, positions)
                if name == "spookynet":
                    if cell is not None:
                        parser.error("Use isolated molecular inputs for SpookyNet.")
                    charges, spins = spookynet_release.electronic_inputs(data, len(positions))
            if name == "allegro" and release is not None:
                release.validate(z)
            for frame in args.frames:
                if cell is not None and name == "gemnet-t":
                    parser.error("Use isolated molecular inputs for the GemNet-T reference.")
                if name == "spookynet":
                    batch = spookynet_release.molecular_graph(
                        z, positions[frame], charges[frame], spins[frame], device=device, dtype=dtype,
                    )
                    short_edges = spookynet_release.short_pairs(batch, release.config["cutoff"], args.train)
                else:
                    input_dtype = release.geometry if name == "allegro" and release is not None else dtype
                    batch = graph(z, positions[frame], cell=cell, device=device, dtype=input_dtype,
                                  cutoff=5.0 if release is None else release.cutoff)
                if name in VECTORS:
                    batch = vector_reference.fixed_graph(name, batch)
                    if args.et_release is not None and args.train:
                        batch.update(E=batch["Ra"].new_tensor(energy[frame]), Fa=batch["Ra"].new_tensor(forces[frame]))
                if name == "allegro" and release is not None and args.train and not len(batch["idx_i"]):
                    parser.error("An edgeless training graph has different unused-gradient conventions "
                                 "in Allegro and Enerzyme. Compare E/F without --train.")
                if cell is not None and name in COUPLINGS:
                    batch["cell"] = batch["Ra"].new_tensor(cell)
                row = dict(model=name, target=target, dtype=args.dtype, train=args.train,
                           seed=_seed(name, args.seed),
                           parameters=weights, system=path.stem, frame=frame, atoms=len(z), edges=len(batch["idx_i"]),
                           periodic=cell is not None, image_adapter=cell is not None and name == "equiformer",
                           inputs=tensor_digest((k, v) for k, v in batch.items() if torch.is_tensor(v)))
                if name in VECTORS:
                    row.update(self_edges=len(z), image_adapter=cell is not None, uncapped=True)
                if name == "spookynet":
                    row.update(seed=None, release=spookynet_release.SHA256, charge=float(charges[frame]),
                               unpaired=float(spins[frame]), dropout=False, all_pairs=True, short_edges=short_edges)
                if name == "gemnet-t":
                    from .gemnet_reference import _indices

                    indices = _indices(batch)
                    row.update(active_edges=len(indices["id_a"]), triplets=len(indices["Kidx3"]),
                               prepared_indices="upstream",
                               basis_constants="matched" if args.match_basis_constants else "original")
                    del indices
                if name == "allegro":
                    row["lmax"] = args.allegro_lmax
                    if release is not None:
                        import nequip
                        import allegro

                        row.update(seed=None, release=release.sha256, zenodo=release.record, size=release.size,
                                   cutoff=release.cutoff, nequip=nequip.__version__, allegro=allegro.__version__,
                                   geometry_dtype=str(input_dtype).split(".")[-1],
                                   precision="release" if dtype == torch.float32 else "rebuilt64")
                if args.train:
                    row["energy_loss"] = "per_atom" if args.per_atom else "total"
                if args.et_release is not None:
                    row.update(seed=None, release=release.sha256, molecular_shift=release.mean,
                               centered=release.centered, input_precision="float32")
                    if args.train:
                        row.update(energy_loss="supervised_total", mean_square=release.loss_weights)
                row["routes"] = _measure(name, args.routes, nets, batch, args.warmup, args.repeats,
                                         args.offload_reference, args.replay, args.per_atom, args.tile_schedule,
                                         check_repeats=args.check_repeats, model_dtype=dtype)
                print(json.dumps(row, allow_nan=False), flush=True)
                del batch
        del nets
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
