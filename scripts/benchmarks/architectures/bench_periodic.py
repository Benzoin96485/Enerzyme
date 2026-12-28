"""Paired periodic energy, force and stress measurements on one fixed graph at a time."""

import argparse
from contextlib import ExitStack, contextmanager
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from enerzyme.certification.inputs import tensor_digest
from enerzyme.diagnostics.harness import measure_steps
from enerzyme.models.mp.calibration import _step_fields, _stress
from enerzyme.models.mp.nn.md_kernels import (
    CHANNEL_SCHEDULES, channel_product_kernels, frozen_irrep_layouts, frozen_irrep_rms,
    frozen_spherical_harmonics,
    grouped_irrep_linears, md_inference_kernels,
)
from enerzyme.models.mp.stress import _stress_output, _validate_stress_batch
from scripts.audits.contacts.check_crystal_releases import (
    _FLASH, _MP, _frames, _gg_graph, _port_fields, _release, load_port, material_graph,
)


def _step(net, batch, joint, symmetric, *, per_atom=False):
    def run():
        if net.training:
            net.zero_grad(set_to_none=True)
            for key in ("Ra", "cell", "offsets"):
                if key in batch:
                    batch[key].grad = None
        if joint:
            out = _stress_output(net, batch)
        else:
            out = net(batch)
            out["stress"] = _stress(batch, out, net.training)
        stress = out["stress"]
        if symmetric:
            stress = (stress + stress.T) / 2
        result = dict(E=out["E"].reshape(1), Fa=out["Fa"], stress=stress)
        if net.training:
            y = result["E"] / len(batch["Ra"]) if per_atom else result["E"]
            (y.square().mean() + result["Fa"].square().mean() + stress.square().mean()).backward()
        return result

    return run


def _difference(ref, out):
    result = {}
    if out.keys() != ref.keys():
        raise ValueError("Different output or gradient sets.")
    for k, value in ref.items():
        if value.shape != out[k].shape or not torch.isfinite(out[k]).all() or not torch.isfinite(value).all():
            raise ValueError(f"Incompatible or nonfinite {k}.")
        d = (out[k].double() - value.double()).abs()
        scaled = d / (1 + value.double().abs())
        result[k] = dict(max_abs=d.max().item(), max_scaled=scaled.max().item(), components=d.numel(),
                         outside_1e_4=int((scaled > 1.e-4).sum()), worst_index=scaled.argmax().item(),
                         reference_norm=value.double().norm().item(), error_norm=d.norm().item())
    return result


def _require_linears(counts):
    if not counts["attempts"] or counts["executed"] != counts["attempts"]:
        raise ValueError(f"Incomplete multi-output linear dispatch {counts}")


def _with_linears(step):
    def run():
        with grouped_irrep_linears() as counts:
            result = step()
        _require_linears(counts)
        run.dispatch = counts
        return result

    return run


def _check_polynomial(schedule, counts):
    if schedule in ("polynomial", "polynomial_segmented") and (
        not counts.get("polynomial") or counts["polynomial"] != counts.get("polynomial_attempts")
        or counts["executed"] != counts["attempts"]
    ):
        raise ValueError(f"Incomplete polynomial dispatch {counts}")
    if schedule == "polynomial_segmented" and (
        not counts.get("segmented") or counts["segmented"] + counts["polynomial"] != counts["executed"]
    ):
        raise ValueError(f"Incomplete segmented dispatch {counts}")


_FROZEN = {"rms": frozen_irrep_rms, "sh": frozen_spherical_harmonics, "layouts": frozen_irrep_layouts}


def _require_frozen(name, counts):
    # Warmup alone does not show that both kernels made it into the graph.
    fwd, bwd = counts.get("captured"), counts.get("captured_vjp")
    batches = counts.get("bmm", 0)
    captured_batches = counts.get("captured_bmm", 0) + counts.get("captured_bmm_vjp", 0)
    if (not fwd or not bwd or counts.get("unavailable") or counts["higher"]
            or counts["attempts"] != counts["forward"] or counts["forward"] % fwd
            or counts["forward"] * bwd != counts["vjp"] * fwd
            or counts.get("bmm_attempts", 0) != batches
            or counts["forward"] * captured_batches != batches * fwd):
        raise ValueError(f"Incomplete frozen {name} dispatch {counts}")


@contextmanager
def _replay_options(schedule, linears, frozen):
    # The replay key includes every execution setting active during capture.
    with ExitStack() as scope:
        scope.enter_context(md_inference_kernels())
        dispatch = scope.enter_context(channel_product_kernels(schedule))
        counts = scope.enter_context(grouped_irrep_linears()) if linears else None
        probes = {name: scope.enter_context(_FROZEN[name]()) for name in frozen}
        yield dispatch, counts, probes


def _replay(model, batch, schedule, *, linears=False, **trials):
    from enerzyme.models.mp.replay import PeriodicStressReplay

    args = ("Ra", "idx_i", "idx_j", "offsets", "cell")
    frozen = [k for k, value in trials.items() if value]
    with _replay_options(schedule, linears, frozen) as (dispatch, counts, probes):
        graph = PeriodicStressReplay(model, _port_fields(batch))
    if linears:
        _require_linears(counts)
    for name, counter in probes.items():
        _require_frozen(name, counter)
    _check_polynomial(schedule, dispatch)
    if schedule == "channels_last" and not dispatch["reordered"]:
        raise ValueError("The capture did not use channels_last.")
    if schedule == "segmented" and not dispatch["segmented"]:
        raise ValueError("The capture did not use segmented reduction.")

    def step():
        with _replay_options(schedule, linears, frozen):
            e, f, s = graph(*(batch[k] for k in args))
        if graph.misses:
            raise ValueError("Unexpected fallback on a fixed input.")
        return dict(E=e.reshape(1), Fa=f, stress=(s + s.T) / 2)

    step.dispatch = dispatch
    step.projection_dispatch = counts
    step.rms_dispatch = probes.get("rms")
    step.frozen_dispatch = probes
    step.graph = graph
    return step


def _publisher_replay(call, batch):
    # Supply fresh coordinates, lattice, endpoints and images on each call.
    fields = ("Ra", "idx_i", "idx_j", "offsets", "cell", "cell_offsets")
    static = dict(batch, **{k: batch[k].clone() for k in fields})
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            call(static)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        result = call(static)

    def step():
        for k in fields:
            static[k].copy_(batch[k])
        graph.replay()
        return {k: v.clone() for k, v in result.items()}

    return step


def _capture(steps, net, batch, upstream, publisher, schedule, frozen=()):
    setups = {}
    base = "md_linears" if "md_linears" in steps else "md"
    targets = {"md": (), base: ()}
    # Keep each ablation cumulative and directly compare its own predecessor.
    for i in range(1, len(frozen) + 1):
        targets[base + "_" + "_".join(frozen[:i])] = frozen[:i]
    for k in [*targets, *([publisher] if publisher else [])]:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        baseline = torch.cuda.memory_allocated()
        reserved = torch.cuda.memory_reserved()
        start = perf_counter()
        name = k + "_replay"
        # A failed CUDA capture can invalidate all graphs in this process.
        # Propagate the original error before collecting any timings.
        linears = k.startswith("md_linears")
        steps[name] = (_replay(net, batch, schedule, linears=linears, **dict.fromkeys(targets[k], True))
                       if k in targets else _publisher_replay(upstream[k], batch))
        steps[name]()
        torch.cuda.synchronize()
        setups[name] = dict(capture_s=perf_counter() - start,
                            peak_mib=(torch.cuda.max_memory_allocated() - baseline) / 2**20,
                            allocated_delta_mib=(torch.cuda.memory_allocated() - baseline) / 2**20,
                            reserved_delta_mib=(torch.cuda.memory_reserved() - reserved) / 2**20)
        if k in targets:
            setups[name]["dispatch"] = steps[name].dispatch
            for op, counter in steps[name].frozen_dispatch.items():
                setups[name][op + "_dispatch"] = counter
            if linears:
                setups[name]["projection_dispatch"] = steps[name].projection_dispatch
    return setups


def _check_cpu_schedule(schedule, dispatch):
    if (not dispatch["attempts"] or dispatch["attempts"] != dispatch["executed"]
            or (schedule == "grouped" and not dispatch.get("shared_right"))):
        raise ValueError(f"Incomplete CPU {schedule} dispatch {dispatch}")


def _tiles(args, net, batch):
    """Hold the product schedule and joint derivative fixed as the tile budget changes."""
    from enerzyme.models.mp.calibration import _snapshot, compare_snapshots
    from enerzyme.models.mp.fusion import compile_layers
    from enerzyme.models.mp.fusion_cost import FusionPolicy

    device = batch["Ra"].device
    cuda = device.type == "cuda"
    budgets = [None, *(limit for limit in args.tile if limit < len(batch["idx_i"]))]
    rows, controls = {}, {}

    def compare(first, later):
        diff = _difference(first[0], later[0])
        if net.training:
            if not first[1]:
                raise ValueError("Empty parameter gradient set.")
            check = compare_snapshots(first, later, 1.e-4)
            if "gradients" not in check:
                raise ValueError(check["errors"]["reason"])
            diff["dL"] = check["gradients"]
        return diff

    def run(limit, index, row):
        policy = None if limit is None else FusionPolicy(receiver_tile_edges=limit)
        compile_layers(net, policy=policy)
        fields = _step_fields(_port_fields(batch), True)
        net.zero_grad(set_to_none=True)
        step = _step(net, fields, True, True, per_atom=True)
        with channel_product_kernels(args.schedule) as dispatch:
            if cuda:
                torch.cuda.synchronize(device)
                base = torch.cuda.memory_allocated(device)
                torch.cuda.reset_peak_memory_stats(device)
            start = perf_counter()
            result = step()
            if cuda:
                torch.cuda.synchronize(device)
            elapsed = (perf_counter() - start) * 1e3
        _check_polynomial(args.schedule, dispatch)
        if not cuda and args.schedule in ("bmm", "grouped"):
            _check_cpu_schedule(args.schedule, dispatch)
        if index >= 0:
            row["times"].append(elapsed)
            if cuda:
                peak = (torch.cuda.max_memory_allocated(device) - base) / 2**20
                row["peak_mib"] = max(row["peak_mib"] or 0., peak)
        if index == 0:
            controls[limit] = _snapshot(net, result)
            row["dispatch"] = dispatch
        elif index == 1:
            row["repeat"] = compare(controls[limit], _snapshot(net, result))

    for index in range(-args.warmup, args.repeats):
        for limit in budgets if index % 2 == 0 else reversed(budgets):
            row = rows.setdefault(limit, dict(times=[], peak_mib=None, schedule=args.schedule))
            if "error" in row:
                continue
            try:
                run(limit, index, row)
            except torch.cuda.OutOfMemoryError:
                if not cuda:
                    raise
                rows[limit] = dict(error="CUDA OOM")
                controls.pop(limit, None)
            if "error" in rows[limit]:
                net.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
    for limit, values in controls.items():
        rows[limit]["median_ms"] = median(rows[limit]["times"])
        if limit is not None and None in controls:
            rows[limit]["comparison"] = compare(controls[None], values)
    return {"plain" if k is None else str(k): v for k, v in rows.items()}


def _cpu_step(joint, schedule):
    def run():
        with channel_product_kernels(schedule) as dispatch:
            result = joint()
        _check_cpu_schedule(schedule, dispatch)
        run.dispatch = dispatch
        return result
    return run


def _pair(args, net, batch, upstream, name):
    fields = _step_fields(_port_fields(batch), True)
    _validate_stress_batch(fields)
    device = fields["Ra"].device
    per_atom = getattr(args, "per_atom", False)
    steps = {r: _step(net, fields, r == "joint", name == _FLASH, per_atom=per_atom) for r in ("separate", "joint")}
    if args.md_kernels:
        def md():
            with md_inference_kernels(), channel_product_kernels(args.schedule) as dispatch:
                result = steps["joint"]()
            _check_polynomial(args.schedule, dispatch)
            md.dispatch = dispatch
            return result

        steps["md"] = md
    elif device.type == "cpu" and args.schedule in ("bmm", "grouped"):
        steps["bmm"] = _cpu_step(steps["joint"], "bmm")
        if args.schedule == "grouped":
            steps["grouped"] = _cpu_step(steps["joint"], "grouped")
    if getattr(args, "grouped_linears", False):
        base = "md" if args.md_kernels else "joint"
        steps[base + "_linears"] = _with_linears(steps[base])
    for key, evaluator in upstream.items():
        steps[key] = lambda call=evaluator: call(batch)
    first = {}
    for key, run in steps.items():
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = perf_counter()
        run()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        first[key] = perf_counter() - start
    capture = "compiled" if args.ggnn_compiled else "publisher"
    setups = {}
    frozen = tuple(op for op in _FROZEN if getattr(args, "frozen_" + op, False))
    if args.replay:
        setups = _capture(steps, net, batch, upstream, capture if args.ggnn_replay else None,
                          args.schedule, frozen)
    times = {k: [] for k in steps}
    memory = {k: [] for k in steps}
    delta = {k: [] for k in steps}
    ref = active = receiver = None
    against_bmm = []
    # Keep one CPU snapshot per arm per order on the publisher benchmark.
    # Compare the same sweeps directly, outside the timed region. A common
    # native reference alone does not establish the pairwise residual.
    sweeps = [{}, {}]
    for position, key in enumerate([*steps, *reversed(steps)]):
        stats = {}
        _, _, result = measure_steps(steps[key], device, args.repeats, warmup=args.warmup,
                                     samples=times[key], memory_stats=stats)
        memory[key].append(stats["incremental_peak_mib"])
        snapshot = {k: t.detach().cpu() for k, t in result.items()}
        if net.training:
            grads = {k: p.grad for k, p in net.named_parameters() if p.grad is not None}
            if active is None:
                active = tuple(grads)
            if not active or active != tuple(grads):
                raise ValueError("Empty or different parameter gradient sets.")
            snapshot["grad"] = torch.cat([g.detach().cpu().flatten() for g in grads.values()])
        if upstream or frozen:
            sweeps[position // len(steps)][key] = snapshot
        if key == "bmm" and "grouped" in steps and receiver is None:
            receiver = snapshot
        if key == "grouped":
            against_bmm.append(_difference(receiver, snapshot))
        if ref is None:
            ref = snapshot
        else:
            delta[key].append(_difference(ref, snapshot))
        del result
    report = {k: dict(first_call_s=first.get(k), capture=setups.get(k), median_ms=median(t), times_ms=t,
                      incremental_peak_mib=memory[k], differences=delta[k])
              for k, t in times.items()}
    for key, step in steps.items():
        if key in setups and hasattr(step, "graph"):
            setups[key]["misses"] = step.graph.misses
        for op in frozen:
            if key.endswith("_" + op + "_replay"):
                baseline = key.removesuffix("_" + op + "_replay") + "_replay"
                report[key]["against_unfused_" + op] = [_difference(row[baseline], row[key]) for row in sweeps]
                if op == frozen[-1] and len(frozen) > 1:
                    control = "md_linears_replay" if "md_linears_replay" in setups else "md_replay"
                    report[key]["against_unfused"] = [_difference(row[control], row[key]) for row in sweeps]
        if upstream and key.removesuffix("_replay") not in upstream:
            controls = [k + "_replay" for k in upstream if k + "_replay" in steps] if key in setups else upstream
            if controls:
                report[key]["against"] = {k: [_difference(row[k], row[key]) for row in sweeps] for k in controls}
    if args.md_kernels:
        report["md"].update(schedule=args.schedule, forward_dispatch=md.dispatch)
    if getattr(args, "grouped_linears", False):
        name = base + "_linears"
        report[name].update(control=base, projection_dispatch=steps[name].dispatch)
    for k in ("bmm", "grouped"):
        if k in steps:
            report[k].update(schedule=k, forward_dispatch=steps[k].dispatch)
    if against_bmm:
        report["grouped"]["against_bmm"] = against_bmm
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path)
    parser.add_argument("trajectory", type=Path, nargs="+")
    parser.add_argument("--frames", nargs="+", type=int, default=[0])
    parser.add_argument("--cells", nargs="+", type=int, default=[1], help="repeat each crystal k times along each axis")
    parser.add_argument("--mp-variables", type=Path, help="variables exported with the MP reference")
    parser.add_argument("--native", action="store_true")
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--per-atom", action="store_true",
                        help="square energy per atom in the loss and retain the total energy in reports")
    parser.add_argument("--schedule", choices=(*CHANNEL_SCHEDULES, "polynomial_segmented"), default="joint")
    parser.add_argument("--tile", type=int, nargs="+", help="compare OAM receiver budgets with per-atom energy loss")
    parser.add_argument("--md-kernels", action="store_true", help="also measure MD kernels on CUDA in evaluation mode")
    parser.add_argument("--grouped-linears", action="store_true",
                        help="also combine eligible projections on the joint or MD route and its replay")
    parser.add_argument("--ggnn", type=Path, help="also time GGNN with uniform_1d, inference only")
    parser.add_argument("--ggnn-compiled", action="store_true", help="include the publisher's fullgraph wrapper")
    parser.add_argument("--replay", action="store_true", help="also replay the fixed-size Enerzyme OAM step")
    parser.add_argument("--frozen-rms", action="store_true",
                        help="also replay fused flat RMS on the last MD route, with both derivative kernels checked")
    parser.add_argument("--frozen-sh", action="store_true",
                        help="append fused solid harmonics to the last MD replay, checking both kernels")
    parser.add_argument("--frozen-layouts", action="store_true",
                        help="also pack projection layouts within the grouped MD replay")
    parser.add_argument("--ggnn-replay", action="store_true",
                        help="also replay GGNN. Stage species indices and any scalar fills lifted during tracing")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()
    if args.frozen_layouts and not args.grouped_linears:
        parser.error("--frozen-layouts requires --grouped-linears.")
    if args.grouped_linears and args.tile:
        parser.error("--grouped-linears measures untiled calls.")
    if args.per_atom and not args.train:
        parser.error("--per-atom requires --train.")
    if min(args.repeats, args.warmup) < 1 or min(args.frames) < 0:
        parser.error("Use positive counts and nonnegative frame indices.")
    if len(set(args.frames)) != len(args.frames) or len(set(args.cells)) != len(args.cells):
        parser.error("Use distinct frame indices and distinct cell sizes.")
    if args.ggnn_compiled and not args.ggnn:
        parser.error("--ggnn-compiled requires --ggnn.")
    if any(getattr(args, "frozen_" + op) for op in _FROZEN) and (
            not args.replay or args.device != "cuda" or args.train):
        parser.error("Frozen kernels require --device cuda and --replay in evaluation mode.")
    if args.ggnn_replay and (not args.replay or not args.ggnn):
        parser.error("--ggnn-replay requires --ggnn and --replay.")
    if args.md_kernels and (args.device != "cuda" or args.train):
        parser.error("--md-kernels needs CUDA inference.")
    name, digest = _release(args.release)
    if args.tile and (args.repeats < 2 or name != _FLASH or args.native or args.md_kernels
                      or args.ggnn or args.replay or min(args.tile) < 1 or len(set(args.tile)) != len(args.tile)):
        parser.error("Use at least two repeats and distinct positive budgets on bound OAM without MD, GGNN or replay.")
    if args.schedule in ("polynomial", "polynomial_segmented") and args.device != "cuda":
        parser.error("The polynomial schedule requires CUDA.")
    if args.schedule == "bmm" or (args.schedule == "grouped" and args.device == "cpu"):
        if args.device != "cpu" or name != _FLASH:
            parser.error("Use CPU product schedules for OAM comparisons.")
    elif args.schedule != "joint" and (name != _FLASH or not (args.md_kernels or args.tile)):
        parser.error("Product schedules require OAM and --md-kernels or --tile.")
    if args.replay and (name != _FLASH or not args.md_kernels):
        parser.error("--replay requires an OAM checkpoint and --md-kernels.")
    if name is None or bool(args.mp_variables) != (name == _MP) or min(args.cells) < 1:
        parser.error("Choose a release and positive repeat sizes. Supply --mp-variables for MP only.")
    net = load_port(name, args.release, args.device, not args.native, args.mp_variables)
    net.train(args.train).requires_grad_(args.train)
    extra = {}
    upstream = {}
    if args.ggnn:
        if name != _FLASH or args.device != "cuda" or args.train:
            parser.error("Use --ggnn for the OAM CUDA evaluation.")
        from scripts.audits.contacts.ggnn_reference import publisher

        raw = torch.load(args.release, map_location="cpu", weights_only=True, mmap=True)
        upstream["publisher"], extra = publisher(args.ggnn, raw, args.device, stage_species=args.ggnn_replay)
        if args.ggnn_compiled:
            upstream["compiled"], compiled = publisher(
                args.ggnn, raw, args.device, compiled=True, stage_species=args.ggnn_replay)
            extra.update(compiled=compiled["compiled"], staged_constants=args.ggnn_replay)
    for source, atoms in _frames(args.trajectory, args.frames):
        for k in args.cells:
            key = dict(source, cells=k)
            structure = atoms.repeat(k)
            graph = (_gg_graph(key, structure, args.device) if name == _FLASH
                     else material_graph(structure, args.device))
            key["graph_tensors_sha256"] = tensor_digest((k, v) for k, v in graph.items() if torch.is_tensor(v))
            rows = _tiles(args, net, graph) if args.tile else _pair(args, net, graph, upstream, name)
            key.update(pairs=len(graph["idx_i"]), atoms=len(structure))
            if args.tile:
                key.update(energy_loss="per_atom" if args.train else None, tile_budgets=args.tile)
            info = dict(model=name, release=digest, device=args.device, torch=torch.__version__,
                        gpu=torch.cuda.get_device_name() if args.device == "cuda" else None,
                        threads=torch.get_num_threads(), training=args.train, native=args.native, **extra)
            if args.train:
                info["energy_loss"] = "per_atom" if args.per_atom or args.tile else "total"
            print(json.dumps(dict(**key, **info, results=rows), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
