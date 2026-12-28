"""Calibrate complete force steps on a synthetic control or a selected molecular or periodic graph."""

import argparse
from collections import Counter
from contextlib import nullcontext
import json
import math
from pathlib import Path
import random
from statistics import fmean, median
from time import perf_counter

import numpy as np
import torch
import yaml

from enerzyme._execution import measurement_order
from enerzyme.models.mp.calibration import (
    LOSS_FIELDS, _double_snapshot, _loss_weights, _step_timer, _unselected, calibrate_layers, compare_snapshots, loss_label,
)
from enerzyme.models.mp.fusion import compile_layers
from enerzyme.models.mp.fusion_cost import DEFAULT_MAX_VARIANTS, FORMAT, SEARCH_STRATEGIES, FusionPolicy, trace_fusions
from enerzyme.models.mp.precision_identity import numerical_target
from enerzyme.models.mp.precision_tables import _control_double
from enerzyme.certification.frames import DATASET_HELP, frames
from enerzyme.certification.cli import _limits
from enerzyme.certification.inputs import _load_checkpoint, edge_multiset_digest, model_digest, tensor_digest
from enerzyme.diagnostics.harness import (
    build, hcg_batch, make_batch, random_molecules, recipe_pipeline, role_probe_inputs,
    with_core_params,
)
from .labels import graph_and_labels, label_arguments, model_targets, training_batch, units


def _transfer(data, device, dtype):
    return {
        k: (v.to(device, dtype=dtype if v.is_floating_point() else v.dtype) if torch.is_tensor(v) else v)
        for k, v in data.items()
    }


def _batch_digest(batch):
    """Identify the actual dataset tensors, including selected labels in model units."""
    return tensor_digest((k, torch.as_tensor(v) if k == "N" else v) for k, v in batch.items())


def _baseline_pipeline(args, *, report=None):
    """Probe a fresh baseline for either YAML flag, ignoring any deployed fusion plan."""
    from enerzyme.models.mp.recipe.ir import load_model_document

    if args.recipe:
        name = "recipe"
        layers, params = recipe_pipeline(args.recipe)
    else:
        _, entry = load_model_document(args.config, args.ff or "FF01")
        if entry is None:
            raise ValueError("--config needs a Modelhub document (use --recipe for a standalone recipe)")
        name, layers, params = entry["architecture"], entry.get("layers"), entry.get("build_params")
    if params and "fuse_layers" in params:
        if report is not None:
            if params["fuse_layers"] is True:
                report["static_layer_control"] = True
            elif isinstance(params["fuse_layers"], dict):
                report["prior_policy_ignored"] = True
        params = dict(params, fuse_layers=False)
    return name, layers, params


def _batch_rows(indices, size):
    return [i for start in indices for i in range(start, start + size)]


def _frame_splits(args):
    # All inspected frames informed endpoint selection, even if discarded.
    calibration = [args.frame, *(args.calibration_frames or ()), *args.edge_frame]
    for split, starts in (("calibration", calibration), ("holdout", args.holdout), ("test", args.test_frames)):
        for i in _batch_rows(starts or (), args.train_batch_size):
            yield split, i


def _split_matches(args, keys):
    """Keep one cross-split witness per affected group, including interior batch rows."""
    seen, matches = {}, {}
    for split, i in _frame_splits(args):
        if i not in keys:  # A veto can stop the run before test inputs are read.
            continue
        prior, row = seen.setdefault(keys[i], (split, i))
        if prior != split:
            matches.setdefault(split, dict(frame=i, other_split=prior, other_frame=row))
    return matches


def _radius_input(raw, *, md=False):
    """Keep the real box used to build the image list, including partial PBC."""
    from ..certification.inputs import _real, molecular_graph

    if "cell" not in raw:
        graph = molecular_graph(raw)
        if md:
            # ASE's cutoff calculator includes an empty box and three
            # disabled flags for isolated structures.
            graph.update(cell=graph["Ra"].new_zeros(3, 3), pbc=graph["Za"].new_zeros(3))
        return graph
    # The radius builder checked the lattice, PBC flags and their rank.
    cell = _real(raw.pop("cell"), "cell")
    pbc = torch.as_tensor(raw.pop("pbc"), device="cpu", dtype=torch.long)
    return dict(molecular_graph(raw), cell=cell, pbc=pbc.expand(3).clone())


def _dataset_batches(args, model, indices, dtype, targets, graph_hashes, *, source_ids=None):
    # Each CLI index is a batch start. Read in dataset order, collate
    # local indices on CPU, then transfer the complete graph once.
    size = args.train_batch_size
    selected = _batch_rows(indices, size)
    pending = []
    from ..models.mp.recipe.contacts import requires_cell
    from .assessment import _periodic_graph
    from ..certification.inputs import embedding_inputs, molecular_graph

    # Match ASE cutoff inputs even if the requested observable is just
    # energy and forces. Only stress requires gradients on the box.
    keep = size == 1 and args.graph_radius is not None
    graph_builder = _periodic_graph if args.stress else molecular_graph
    if keep and not args.stress:
        from functools import partial

        graph_builder = partial(_radius_input, md=args.mode == "md")
    needs_cell = requires_cell(model)
    scalars = embedding_inputs(model)
    stream = frames(args.dataset, selected, False, with_labels=True, source_ids=source_ids,
                    graph_radius=args.graph_radius, stress=args.stress,
                    keep_cell=keep, allow_images=keep or not needs_cell, scalars=scalars)
    for index, data in stream:
        graph, labels = graph_and_labels(data, ("E", "Fa", "stress"), index, graph_builder,
                                         needs_cell=needs_cell, scalars=scalars)
        terms = None
        if targets:
            terms = model_targets(labels, targets["mean_square"], targets["scale"], targets["shift"], index)
        if graph_hashes is not None and index not in graph_hashes:
            ordered = tensor_digest((k, v) for k, v in graph.items() if torch.is_tensor(v))
            graph_hashes[index] = (
                ordered, edge_multiset_digest(graph), edge_multiset_digest(graph, input_dtype=dtype),
                tensor_digest((k, y) for k, _, y in terms) if terms else None,
            )
        if size > 1:
            pending.append((index, graph, terms))
            if len(pending) < size:
                continue
            indices_in_batch, graph, terms = training_batch(pending, scalars=scalars)
            index = indices_in_batch["frames"][0]
            pending.clear()
        batch = _transfer(graph, args.device, dtype)
        if terms:
            batch.update({loss_label(k): y for k, _, y in terms})
        yield index, batch


def _edge_endpoints(batches):
    """Keep the smallest and largest input graphs from a calibration stream.

    Equal counts prefer the first frame. This only selects examples. The
    policy still checks the actual workload at each site inside the model.
    """
    counts = {}
    lo = hi = None
    for frame, batch in batches:
        if frame in counts:
            raise ValueError("Edge calibration needs distinct frame indices.")
        coords = batch["Ra"]
        signature = (coords.shape, coords.dtype, coords.device)
        if not counts:
            target = signature
        elif signature != target:
            raise ValueError("Edge calibration frames need the same atom count, dtype and device.")
        counts[frame] = batch["idx_i"].numel()
        if lo is None or counts[frame] < counts[lo]:
            lo, small = frame, batch
        if hi is None or counts[frame] > counts[hi]:
            hi, large = frame, batch
    if not counts:
        raise ValueError("No edge calibration frames.")
    endpoints = [lo] if lo == hi else [lo, hi]
    return small, None if lo == hi else large, dict(input_edges=counts, endpoints=endpoints)


def _validation_inputs(args, model, dtype, targets, graph_hashes):
    """Stream ordinary replays. Only a precision search needs them before timing."""
    if args.dataset and args.holdout:
        for frame, data in _dataset_batches(args, model, args.holdout, dtype, targets, graph_hashes):
            yield "holdout", frame, data
    else:
        for frame in dict.fromkeys(args.holdout or ()):
            yield "holdout", frame, _transfer(hcg_batch(frame, "cpu", args.hcg_data), args.device, dtype)
    for seed in dict.fromkeys(args.holdout_seeds or ()):
        sample = make_batch(random_molecules(seed, [args.atoms]), dtype)
        yield "holdout_seeds", seed, role_probe_inputs(model, _transfer(sample, args.device, dtype))


def _replay(model, batch, policy, repeats, *, tolerance=None, loss_weights=None, reference="native", stress=False,
            configured_plan=...):
    """Replay without refitting. An independent test also times the supplied model.

    None is an actual plan (no layer fusion). Omit configured_plan for a
    calibration control, where only the unselected graph and candidate run.
    """

    device = batch["Ra"].device
    if tolerance is None:
        tolerance = 1e-8 if batch["Ra"].dtype == torch.float64 else 1e-4
    setup_losses = []
    step = _step_timer(batch, stress, total_peak=True, loss_weights=loss_weights, setup_losses=setup_losses)
    failures, errors, configured_errors = {}, {}, {}
    wide = {}
    gold = None

    def verify(left, right, route, index):
        limit = min(tolerance, 1.e-8) if route == "float64_repeat" else tolerance
        check = compare_snapshots(left, right, limit, details=False)
        if route in ("float64_repeat", "plain_vs_float64", "configured_vs_float64", "candidate_vs_float64"):
            summary = wide.setdefault(route, dict(tolerance=limit))
            for key in ("outputs_elementwise", "gradients_elementwise"):
                if key in check["errors"]:
                    summary[key] = max(summary.get(key, 0.), check["errors"][key])
        if not check["verified"] and route not in failures:
            failures[route] = dict(step=index, errors=check["errors"])
        if route in ("vs_plain", "vs_configured"):
            summary = errors if route == "vs_plain" else configured_errors
            for key, value in check["errors"].items():
                summary[key] = max(value, summary.get(key, 0.)) if isinstance(value, (int, float)) else value

    def setup(route, index):
        step(model, check=False)
        if setup_losses and not math.isfinite(setup_losses.pop()):
            failures.setdefault(route, dict(step=index, errors={"reason": "training loss is nonfinite"}))

    with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
        if reference == "float64":
            # Both timed arms can agree while sharing the same FP32 error.
            # Build and release this independent control outside both timers.
            high = _unselected(_control_double(model)[0], policy)
            gold = step(high, promote=True)[2]
            for i in (1, 2):
                verify(gold, step(high, promote=True)[2], "float64_repeat", i)
            del high
        # An empty measured policy can turn off static recipe rewrites.
        # Keep its numerical control separate from what the user runs.
        plain = _unselected(model, policy).layer_plan
        plans = {"reference": plain}
        if configured_plan is not ... and configured_plan is not plain:
            plans["configured"] = configured_plan
        plans["candidate"] = compile_layers(model, policy=policy).layer_plan
        times, peaks, first, samples = {}, {}, {}, []
        for route, plan in plans.items():
            model.layer_plan = plan
            times[route], peaks[route] = [], 0
            for i in range(3):
                setup(route + "_warmup", i)
        # The first round must establish both controls before the candidate.
        for i in range(repeats):
            for route in measurement_order(plans, i):
                model.layer_plan = plans[route]
                ms, memory, observation = step(model)
                times[route].append(ms)
                if configured_plan is not ...:
                    arm = {"reference": "plain", "candidate": "auto"}.get(route, route)
                    samples.append(dict(round=i, arm=arm, ms=ms))
                peaks[route] = max(peaks[route], memory)
                if not i:
                    first[route] = observation
                else:
                    verify(first[route], observation, route, i)
                if route == "candidate":
                    verify(first["reference"], observation, "vs_plain", i)
                    if "configured" in plans:
                        verify(first["configured"], observation, "vs_configured", i)
                if gold is not None:
                    key = "plain" if route == "reference" else route
                    verify(gold, _double_snapshot(observation), key + "_vs_float64", i)
        model.layer_plan = plans["candidate"]
        with trace_fusions() as events:
            setup("trace", 0)

    def timing(name, route):
        peak = peaks[route] / 2**20 if device.type == "cuda" else None
        return {name + "_ms": median(times[route]), name + "_peak_mib": peak}

    return dict(
        **timing("plain", "reference"),
        **timing("auto", "candidate"),
        **(dict(**timing("configured", "configured"), errors_vs_configured=configured_errors)
           if "configured" in plans else {}),
        **({"samples": samples} if samples else {}),
        verified=not failures,
        checked_steps=repeats,
        **({"float64_controls": wide} if wide else {}),
        failures=failures,
        errors=errors,
        abs_error_vs_plain={k: errors.get(k) for k in (("E", "Fa", "stress") if stress else ("E", "Fa"))},
        choices=[
            dict(
                rule=e["workload"]["rule"],
                operations=e["workload"].get("operations"),
                sites=e["workload"].get("sites"),
                graph_id=e["workload"].get("graph_id"),
                node_local=e.get("node_local"),
                layout=e["workload"].get("layout"),
                **({"reciprocal": True} if e["workload"].get("reciprocal") else {}),
                source_edges=e.get("source_edges"),
                **({"source_triplets": e["source_triplets"]} if "source_triplets" in e else {}),
                **({"startup_alternative": e["startup_alternative"]} if "startup_alternative" in e else {}),
                selected=e["selected"],
                reason=e["reason"],
            )
            for e in events
        ],
    )


def _guard_replay(records, trials):
    """Veto selected rules for this model when their joint replay fails.

    A failing composite step cannot identify a single guilty rewrite.
    Timings stay visible, including runners-up with no independent evidence.
    """
    failed, by_rule = [], {}
    for label, replay in trials.items():
        if replay["verified"]:
            continue
        selected = {e["rule"] for e in replay["choices"] if e["selected"]}
        if selected:
            failed.append(label)
        for rule in selected:
            by_rule.setdefault(rule, []).append(label)
    for row in records:
        labels = by_rule.get(row["workload"]["rule"])
        if labels:
            row.update(verified=False, failed_replays=labels)
    return failed


def _added_operations(records, trials):
    """Compare admitted nested graphs using fit data only. Never change the winner."""
    pairs = {}
    for label, trial in trials.items():
        if not trial["verified"]:
            continue
        choices = [e for e in trial["choices"] if e["rule"] == "recipe_contractions"
                   and not e.get("node_local") and not e.get("source_triplets")
                   and len(e.get("source_edges") or ()) == 2]
        for winner in choices:
            if not winner["selected"]:
                continue
            for other in choices:
                if (other["selected"] or other["reason"] != "another variant saves more"
                        or other["source_edges"] != winner["source_edges"]):
                    continue
                key = winner["graph_id"], other["graph_id"], tuple(winner["source_edges"])
                pairs.setdefault(key, []).append(str(label))
    if not pairs:
        return []

    rows = {}
    for row in records:
        w = row["workload"]
        if w["rule"] == "recipe_contractions":
            key = w["graph_id"], w["shape"][0]
            rows[key] = None if key in rows else row
    result = []
    for (graph, smaller, edges), labels in pairs.items():
        rounds = []
        operation = None
        for n in edges:
            a, b = (rows.get((g, n)) for g in (graph, smaller))
            if not all(r and r["verified"] and r.get("edge_kernel") and r.get("confirmation") for r in (a, b)):
                break
            x, y = a["workload"], b["workload"]
            extra = Counter(x["operations"]) - Counter(y["operations"])
            delta = a["workspace_bytes"] - b["workspace_bytes"]
            if operation is None:
                operation = next(iter(extra), None)
            if (delta <= 0 or a["target"] != b["target"] or extra != {operation: 1}
                    or len(x["operations"]) != len(y["operations"]) + 1
                    or not Counter(y["sites"]) < Counter(x["sites"])
                    or any(w.get("radial_rows", "edges") != "edges" for w in (x, y))
                    or any(x.get(k) != y.get(k) for k in x.keys() | y.keys()
                           if k not in {"graph_id", "operations", "sites", "radial_rows"})):
                break
            for phase, left, right in (("fit", a, b), ("confirmation", a["confirmation"], b["confirmation"])):
                rounds.append(dict(edges=n, phase=phase, extra_workspace_bytes=delta,
                                   selected_ms=median(left["candidate_ms"]), smaller_ms=median(right["candidate_ms"])))
        else:
            wins = sum(r["selected_ms"] < r["smaller_ms"] for r in rounds)
            result.append(dict(operation=operation, graph_id=graph, smaller_graph_id=smaller,
                               trials=labels, wins=wins, rounds=rounds))
    return result


def _test_profile(model, report, args, dtype, targets, options, budget, graph_hashes):
    """Reload after vetoes. Never select a runner-up or refit on the test set."""
    policy = FusionPolicy(report, expected_calls=args.expected_calls, workspace_bytes=budget)
    trials = {k: _replay(model, batch, policy, **options)
              for k, batch in _dataset_batches(args, model, args.test_frames, dtype, targets, graph_hashes)}
    failed = [k for k, trial in trials.items() if not trial["verified"]]
    selected = [{item["rule"] for item in t["choices"] if item["selected"]} for t in trials.values()]
    active_by_rule = Counter(rule for batch in selected for rule in sorted(batch))
    baseline = "configured" if "configured_ms" in next(iter(trials.values())) else "plain"
    ratios = [t[baseline + "_ms"] / t["auto_ms"] for t in trials.values()]
    considered = sum(bool(t["choices"]) for t in trials.values())
    return dict(status="fail" if failed else "pass", failed=failed, settings=policy.replay_settings(),
                active=sum(map(bool, selected)), active_by_rule=active_by_rule, batches=len(trials),
                with_choices=considered, faster_batches=sum(r > 1. for r in ratios),
                baseline=baseline, median_speedup=median(ratios), trials=trials,
                added_operations=_added_operations(report["records"], trials))


def _search_clock(device):
    """Synchronize only at the boundaries of a complete search."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return perf_counter()


def _search_payback(test, seconds, overlap):
    """Charge a one-time cost to the observed mix of warm test batches."""
    if test["status"] != "pass":
        return dict(reason="test not verified")
    if overlap:
        return dict(reason="test inputs repeated across splits")
    if not test["active"]:
        return dict(reason="test covered fallback only")
    trials = test["trials"].values()
    plain = fmean(t[test.get("baseline", "plain") + "_ms"] for t in trials)
    auto = fmean(t["auto_ms"] for t in trials)
    return _payback(plain, auto, seconds, test.get("settings", {}).get("expected_calls"))


def _payback(plain, auto, seconds, calls):
    """Count the first integer number of calls with a positive net saving."""
    saving = plain - auto
    if saving <= 0:
        return dict(reason="no mean saving", mean_saving_ms=saving)
    if type(calls) is not int or calls < 1:
        return dict(reason="missing deployment horizon")
    cost = 1000 * seconds
    if not math.isfinite(cost / saving):
        return dict(reason="break-even outside numerical range")
    return dict(mean_saving_ms=saving, break_even_calls=math.floor(cost / saving) + 1,
                speedup_at_expected_calls=plain / (auto + cost / calls))


def _dataset_options(parser, *, components=()):
    label_arguments(parser, stress=True, components=components)
    parser.add_argument("--graph-radius", type=float, help="build a radius graph before the model input cast")
    parser.add_argument("--stress", action="store_true", help="include strain derivatives for a single periodic cell")
    parser.add_argument("--frame", type=int, help="zero-based dataset index (default 0)")
    parser.add_argument("--train-batch-size", type=int, default=1, metavar="N",
                        help="treat each dataset index as the start of N consecutive training samples")


def _dataset_loss(parser, args):
    if args.train_batch_size < 1 or (args.train_batch_size > 1 and (not args.dataset or args.mode != "train")):
        parser.error("Use a positive --train-batch-size and a training dataset for batches.")
    if args.loss and (not args.dataset or args.mode != "train"):
        parser.error("Weighted --loss requires --dataset and training mode.")
    if not args.loss and (args.energy_scale != 1. or args.energy_shift != 0.):
        parser.error("Use --energy-scale and --energy-shift only with --loss.")
    if (args.stress or args.graph_radius is not None) and not args.dataset:
        parser.error("--stress and --graph-radius require --dataset.")
    if args.stress and args.train_batch_size != 1:
        parser.error("Use one cell per batch for --stress.")
    fields = LOSS_FIELDS if args.stress else LOSS_FIELDS[:-1]
    return _loss_weights(_limits(args.loss, fields), True, args.stress) if args.loss else None


def main(argv=None):
    from .._execution import deterministic_argument, execution

    parser = argparse.ArgumentParser(prog="enerzyme calibrate", description=__doc__)
    deterministic_argument(parser)
    models = parser.add_mutually_exclusive_group(required=True)
    models.add_argument("--only", nargs="+")
    models.add_argument("--recipe", type=Path, help="standalone recipe or the FF01 pipeline in a Modelhub file")
    models.add_argument("--config", type=Path, help="Modelhub YAML with the model settings to calibrate")
    parser.add_argument("--ff", help="force field ID in --config (default FF01)")
    parser.add_argument("--checkpoint", type=Path, help="load a tensor checkpoint for one model")
    parser.add_argument("--weights", choices=("inference", "stored"), default="inference")
    parser.add_argument("--core-params", type=json.loads, help="JSON overrides for a single named preset Core.")
    parser.add_argument("--block-backend", choices=("native", "recipe"), help="block implementation for --only")
    parser.add_argument("--mode", choices=("train", "eval", "frozen", "md"), default="frozen",
                        help="md freezes weights and uses the default ASE inference kernels")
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
    source.add_argument("--dataset", type=Path, help=DATASET_HELP)
    _dataset_options(parser)
    parser.add_argument("--hcg-data", type=Path, help="path to the historical HcgC benchmark NPZ")
    parser.add_argument("--holdout", type=int, nargs="+", help="replay on separate dataset or HcgC frames")
    parser.add_argument("--test-frames", type=int, nargs="+",
                        help="test the final profile on disjoint batches and estimate fusion search payback")
    parser.add_argument("--edge-frame", type=int, nargs="+", default=[], metavar="I",
                        help="second endpoint, or several dataset frames to select edge-count extrema with --frame")
    parser.add_argument("--calibration-frames", type=int, nargs="+",
                        help="additional dataset frames for --auto-precision, disjoint from holdouts")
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
                        help="Probe initially dormant projections with the same seeded weights as enerzyme audit forces.")
    parser.add_argument("--algebra", action="store_true", help="try algebraic rewrites, including shared radial rows, angle reductions, irreps and SO(2)")
    parser.add_argument("--search-strategy", choices=SEARCH_STRATEGIES,
                        help="candidate order (coverage with --algebra, otherwise breadth_first)")
    parser.add_argument("--tolerance", type=float, help="positive validation error limit, default follows dtype")
    parser.add_argument("--expected-calls", type=int, default=1, help="call horizon for selection and replay")
    parser.add_argument("--search-fraction", type=float, metavar="F",
                        help="soft fusion search limit as a fraction of expected unoptimized runtime (0 < F <= 1)")
    parser.add_argument("--workspace-mib", type=int, default=32)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    from ..models.mp.nn.md_kernels import md_inference_kernels

    kernels = md_inference_kernels() if args.mode == "md" else nullcontext()
    with execution(args.deterministic), kernels:
        try:
            return _run(parser, args)
        except ValueError as error:
            parser.error(str(error))


def _run(parser, args):
    weights = _dataset_loss(parser, args)
    if args.checkpoint and (args.activate_zero_matrices is not None or (args.only and len(args.only) != 1)):
        parser.error("Use --checkpoint with one model and unmodified weights.")
    if args.weights == "stored" and not args.checkpoint:
        parser.error("--weights stored requires --checkpoint.")
    if args.hcg_data and args.hcg_frame is None:
        parser.error("--hcg-data requires --hcg-frame.")
    if args.dataset is None and (args.frame is not None or args.calibration_frames):
        parser.error("--frame and --calibration-frames need --dataset.")
    if args.test_frames and (not args.dataset or args.only and len(args.only) != 1):
        parser.error("--test-frames needs one model and --dataset.")
    if args.dataset and (args.calibration_seeds or args.holdout_seeds):
        parser.error("Use --calibration-frames and --holdout with a dataset.")
    if args.dataset and args.frame is None:
        args.frame = 0
    if args.calibration_frames and not args.auto_precision:
        parser.error("--calibration-frames needs --auto-precision.")
    if any(p and p.resolve() == args.out.resolve() for p in (args.dataset, args.checkpoint, args.hcg_data)):
        parser.error("The output must differ from the input files.")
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
    index = args.frame if args.dataset else args.hcg_frame
    requested = [index, *(args.holdout or ()), *(args.calibration_frames or ()), *(args.test_frames or ())]
    if args.edge_frame:
        if not args.algebra or index is None:
            parser.error("--edge-frame needs --algebra and --dataset or --hcg-frame.")
        if len(args.edge_frame) > 1 and not args.dataset:
            parser.error("Multiple --edge-frame indices require --dataset.")
        requested.extend(args.edge_frame)
    if len(requested) > 1 and index is None:
        parser.error("--holdout needs --dataset or --hcg-frame")
    if index is not None and (min(requested) < 0 or len(set(requested)) != len(requested)
                              or (args.hcg_frame is not None and max(requested) >= 7)):
        parser.error("Use distinct in-range calibration, holdout and test indices.")
    if args.train_batch_size > 1:
        starts = sorted(requested)
        if any(b - a < args.train_batch_size for a, b in zip(starts, starts[1:])):
            parser.error("Use disjoint training batches for calibration, holdouts and tests.")
    if args.holdout_seeds and (args.hcg_frame is not None or any(s < 0 or s == 25 for s in args.holdout_seeds)):
        parser.error("--holdout-seeds needs synthetic inputs and nonnegative seeds other than calibration seed 25")
    seeds = tuple(dict.fromkeys(args.calibration_seeds or ()))
    if seeds and (not args.auto_precision or args.hcg_frame is not None
                  or any(s < 0 or s == 25 or s in (args.holdout_seeds or ()) for s in seeds)):
        parser.error("--calibration-seeds needs synthetic --auto-precision inputs distinct from 25 and holdouts")
    if args.atoms < 2 or args.repeats < 3 or args.workspace_mib < 1 or args.expected_calls < 1:
        parser.error("need >=2 atoms, >=3 repeats and positive budget and calls")
    if args.search_fraction is not None and not 0 < args.search_fraction <= 1:
        parser.error("--search-fraction must be positive and at most one")
    if args.activate_zero_matrices is not None and not 0 < args.activate_zero_matrices < float("inf"):
        parser.error("--activate-zero-matrices expects a positive finite standard deviation")
    started = perf_counter() if args.test_frames else None
    dtype = getattr(torch, args.dtype)
    if args.dataset:
        source = f"{args.dataset.name}, frame {args.frame}"
    elif args.hcg_frame is not None:
        data = hcg_batch(args.hcg_frame, "cpu", args.hcg_data)
        source = f"HcgC 545 frame {args.hcg_frame}"
    else:
        data = make_batch(random_molecules(25, [args.atoms]), dtype)
        source = f"{args.atoms} atoms, seed 25"
    endpoints = [index, *args.edge_frame]
    edge_batch = None
    if not args.dataset:
        base_batch = _transfer(data, args.device, dtype)
        if args.edge_frame:
            other = hcg_batch(args.edge_frame[0], "cpu", args.hcg_data)
            edge_batch = _transfer(other, args.device, dtype)
    budget = args.workspace_mib * 1024**2
    report = dict(
        format=FORMAT,
        target=numerical_target(args.device),
        records=[],
        skipped=[],
        mode=args.mode,
        reference=args.reference,
        source=source,
        weights="Initialized defaults, seed 241",
        expected_calls=args.expected_calls,
        workspace_bytes=budget,
    )
    if args.graph_radius is not None:
        report["graph_radius"] = args.graph_radius
    if args.stress:
        report["stress"] = True
    if args.train_batch_size > 1:
        report.update(train_batch_size=args.train_batch_size,
                      frame_batches={i: list(range(i, i + args.train_batch_size)) for i in starts})
    layers = params = None
    if args.block_backend:
        report["block_backend"] = args.block_backend
    if args.only:
        names = dict.fromkeys(args.only)
    else:
        try:
            name, layers, params = _baseline_pipeline(args, report=report)
        except (OSError, ValueError, yaml.YAMLError) as error:
            parser.error(str(error))
        names = [name]
        if args.recipe:
            report["recipe"] = args.recipe.name
        else:
            report.update(
                config=args.config.name, ff=args.ff or "FF01", architecture=name,
                weights="Initialized from model configuration, seed 241",
            )
    graph_hashes = {} if args.dataset and (len(names) == 1 or args.holdout) else None
    source_ids = {} if args.dataset and (args.holdout or args.test_frames) else None
    if graph_hashes is not None:
        report["frame_checks"] = dict(source_ids="unavailable")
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
        # Optional layers determine which columns are required. Read all
        # splits in the same mode as the program that will be calibrated.
        model = build(name, layers, params).train(args.mode == "train")
        if args.config and name != "recipe":
            report["block_backend"] = "recipe" if hasattr(model, "block_recipe") else "native"
        normalization = {}
        if args.checkpoint:
            report["weights"] = _load_checkpoint(model, args.checkpoint, weights=args.weights, dtype=dtype,
                                                  normalization=normalization)
            report["tensors_sha256"] = tensor_digest([*model.named_parameters(), *model.named_buffers()])
        targets = None
        if weights:
            scale, shift = units(args.energy_scale, args.energy_shift, normalization)
            targets = report["training_loss"] = dict(mean_square=weights, scale=scale, shift=shift)
        if args.dataset:
            from .assessment import _input_radius
            from ..certification.inputs import embedding_inputs

            if scalars := embedding_inputs(model):
                report["embedding_inputs"] = scalars

            _input_radius(model, args.graph_radius, None, args.dataset)
            selected = [index, *args.edge_frame]
            stream = _dataset_batches(args, model, selected, dtype, targets, graph_hashes, source_ids=source_ids)
            if len(selected) > 2:
                batch, edge_batch, sample = _edge_endpoints(stream)
                endpoints = sample["endpoints"]
                report.update(edge_sample=sample, source=f"{args.dataset.name}, frame {endpoints[0]}")
                print(name, "input edge endpoints", [(i, sample["input_edges"][i]) for i in endpoints])
            else:
                # A single explicit pair retains its original order and can
                # differ in angle counts even if both edge counts are equal.
                batches = dict(stream)
                batch = batches[index]
                edge_batch = batches[selected[1]] if len(selected) == 2 else None
            if source_ids is not None:
                ids = source_ids.get("index")
                if ids is not None:
                    if max(requested) + args.train_batch_size > len(ids):
                        raise ValueError("Missing requested frame indices.")
                    keys = {i: int(ids[i]) for i in _batch_rows(requested, args.train_batch_size)}
                    for split, hit in _split_matches(args, keys).items():
                        raise ValueError(f"Source index {keys[hit['frame']]} appears in both "
                                         f"{hit['other_split']} and {split} batches.")
                    report["frame_checks"]["source_ids"] = "disjoint"
                source_ids = None
        else:
            batch = role_probe_inputs(model, base_batch) if index is None else base_batch
        if args.activate_zero_matrices is not None:
            from enerzyme.diagnostics.audit.forces import _activate_zero_matrices

            report["activation_std"] = args.activate_zero_matrices
            report.setdefault("activated_matrices", {})[name] = _activate_zero_matrices(model, args.activate_zero_matrices)
        model.to(device=args.device, dtype=dtype)
        if args.mode in ("frozen", "md"):
            model.requires_grad_(False)
        validation = _validation_inputs(args, model, dtype, targets, graph_hashes)
        if args.auto_precision:
            from enerzyme.models.mp.precision import compile_precision

            validation = list(validation)
            extra = [role_probe_inputs(model, _transfer(make_batch(random_molecules(seed, [args.atoms]), dtype),
                                                        args.device, dtype)) for seed in seeds]
            if args.calibration_frames:
                extra.extend(b for _, b in _dataset_batches(args, model, args.calibration_frames, dtype, targets, graph_hashes))
            if edge_batch is not None:
                extra.append(edge_batch)
            start = _search_clock(batch["Ra"].device)
            model, precision = compile_precision(
                model, batch, calibration_batches=extra, holdouts=[data for _, _, data in validation],
                loss_weights=weights, stress=args.stress,
                tolerance=1e-4 if args.tolerance is None else args.tolerance, max_variants=args.max_variants,
            )
            precision["search_seconds"] = _search_clock(batch["Ra"].device) - start
            precision["calibration_seeds"] = list(seeds)
            if args.dataset:
                precision["calibration_frames"] = [
                    endpoints[0], *sorted(args.calibration_frames or ()), *endpoints[1:],
                ]
            precision["validation_inputs"] = [f"{kind}.{key}" for kind, key, _ in validation]
            report.setdefault("precision", {})[name] = precision
            print(name, "precision", precision["status"], precision.get("reason", precision["selected"]), flush=True)
            if not precision["verified"]:
                if args.test_frames:
                    report["independent_test"] = dict(status="not_run", reason="unverified precision",
                                                      requested=args.test_frames)
                continue
        if len(names) == 1:
            from ..models.mp.precision_identity import calibration_source_digest

            report["execution_source_sha256"] = calibration_source_digest(model)
        if args.test_frames:
            # Record effective tensors after conversion and precision
            # selection. A fixed seed can still give different tables.
            report["execution_tensors_sha256"] = model_digest(model)
            # Holdouts below install measured plans in place. Save the
            # actual execution plan before the first such change.
            if report.get("static_layer_control"):
                from enerzyme.models.mp.fusion import plan_layers

                configured_plan = plan_layers(model)
            else:
                configured_plan = getattr(model, "layer_plan", None)
        start = _search_clock(batch["Ra"].device)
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
            edge_batch=edge_batch,
            stress=args.stress,
            loss_weights=weights,
            max_search_calls=None if args.search_fraction is None else args.search_fraction * args.expected_calls,
            keep_recipe=report.get("static_layer_control", False),
        )
        search_seconds = _search_clock(batch["Ra"].device) - start
        for key in ("keep_recipe", "keep_projections"):
            if result.get(key):
                report[key] = True
        report.update(max_variants=result["max_variants"], algebra=result["algebra"],
                      search_strategy=result["search_strategy"])
        if "search" in result:
            search = result["search"]
            print(name, len(search["candidates"]), "graphs", "truncated" if search["truncated"] else "complete")
            # A combined profile must not replace the first model's search
            # size or reference checks with those of the last model.
            details = report if len(names) == 1 else report.setdefault("searches", {}).setdefault(name, {})
            details["search"] = result["search"]
        else:
            details = report if len(names) == 1 else report.setdefault("controls", {}).setdefault(name, {})
        details["fusion_search_seconds"] = search_seconds
        if args.dataset:
            details["batch_sha256"] = _batch_digest(batch)
        if "search_budget" in result:
            details["search_budget"] = result["search_budget"]
            report["search_fraction"] = args.search_fraction
        print(name, f"fusion search {search_seconds:.4g} s")
        if "edge_controls" in result:
            report.update(interpolate_edges=True, edge_frame=endpoints[1])
            if result.get("indexed_padding"):
                report["indexed_padding"] = True
            details["edge_controls"] = result["edge_controls"]
            if args.dataset:
                details["edge_controls"]["batch_sha256"] = _batch_digest(edge_batch)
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
                "reciprocal" if row["workload"].get("reciprocal") else row["workload"].get("sites", ""),
                "eligible",
                use,
                reason,
                "minimum calls",
                cost.break_even_calls if cost is not None else None,
                flush=True,
            )
        for row in result["skipped"]:
            reason = row["reason"]
            if reason == "workspace budget":
                size = max(row["workspace_bytes"], row.get("backend_workspace_bytes", 0))
                reason += f" (estimated {size} bytes, budget {budget})"
            print(name, row["workload"]["rule"], row["workload"].get("sites", ""), reason, flush=True)
        if not result["records"] and not result["skipped"]:
            print(name, "no candidate on this workload", flush=True)
        report["records"].extend(result["records"])
        report["skipped"].extend(result["skipped"])
        report["tolerance"] = result["tolerance"]
        replay_options = dict(repeats=args.repeats, tolerance=result["tolerance"], loss_weights=weights,
                              reference=args.reference, stress=args.stress)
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
        failed = _guard_replay(result["records"], checks)
        if failed:
            print(name, "disabled selected rules after failed verification on", ", ".join(failed))
        if args.test_frames:
            replay_options["configured_plan"] = configured_plan
            if report.get("prior_policy_ignored"):
                print(name, "test baseline excludes the existing fuse_layers mapping")
            test = _test_profile(model, report, args, dtype, targets, replay_options, budget, graph_hashes)
            report["independent_test"] = test
            print(name, "test replay", test["status"], "failed", test["failed"], "active", test["active"],
                  "of", test["batches"], "with choices", test["with_choices"],
                  "faster", test["faster_batches"], "median warm ratio vs", test["baseline"], test["median_speedup"])
            sensitive = [str(k) for k, t in test["trials"].items()
                         if t["verified"] and any("startup_alternative" in e for e in t["choices"])]
            if sensitive:
                print(name, "first-call cost changes the ranking on", ", ".join(sensitive),
                      "compare warm plans before deployment")
            for pair in test["added_operations"]:
                if pair["wins"] < len(pair["rounds"]):
                    print(name, "check added", pair["operation"], "on", ", ".join(pair["trials"]),
                          "faster than the smaller plan in", pair["wins"], "of", len(pair["rounds"]), "fit rounds")
        del model
    if graph_hashes is not None:
        exact = _split_matches(args, {i: pair[0] for i, pair in graph_hashes.items()})
        matches = _split_matches(args, {i: pair[1] for i, pair in graph_hashes.items()})
        rounded = _split_matches(args, {i: pair[2] for i, pair in graph_hashes.items()})
        scope = ("All checks exclude labels. Edge multiset matches ignore edge order. "
                 "Input matches also account for the input dtype and signed zeros. "
                 "A mismatch cannot establish independence.")
        report["frame_checks"].update(graphs=len(graph_hashes), exact_graph_matches=exact,
                                      edge_multiset_matches=matches, input_matches=rounded, scope=scope)
        # Each named network can read a different set of scalar inputs.
        # Only a single-model run can attribute these graph keys to a plan.
        if len(names) == 1:
            inputs = {}
            for split, i in _frame_splits(args):
                if i in graph_hashes:
                    ordered, multiset, rounded_key, labels = graph_hashes[i]
                    inputs[i] = dict(split=split, graph_sha256=ordered, edge_multiset_sha256=multiset,
                                     input_multiset_sha256=rounded_key)
                    if labels is not None:
                        inputs[i]["targets_sha256"] = labels
            cell_input = "none"
            if args.stress:
                cell_input = "stress"
            elif args.graph_radius is not None and args.train_batch_size == 1:
                cell_input = "md" if args.mode == "md" else "radius"
            report["frame_checks"].update(input_dtype=args.dtype, cell_input=cell_input, frames=inputs)
        if matches or rounded:
            print("Repeated input graphs across splits", matches, rounded, scope)
        if args.test_frames and "trials" in report["independent_test"]:
            test = report["independent_test"]
            overlap = "test" in matches or "test" in rounded
            # Only the test mix can support a projected net saving. Count
            # fitting and verification separately from graph search alone.
            elapsed = _search_clock(torch.device(args.device)) - started
            report["calibration_seconds"] = elapsed
            test["search_payback"] = _search_payback(test, report["fusion_search_seconds"], overlap)
            payback = test["calibration_payback"] = _search_payback(test, elapsed, overlap)
            if "reason" in payback:
                print("No calibration payback estimate,", payback["reason"])
            else:
                payback["net_seconds_at_expected_calls"] = payback["mean_saving_ms"] * args.expected_calls / 1000 - elapsed
                print("Estimated calibration payback on this test mix including fallbacks",
                      payback["break_even_calls"], "calls,",
                      f"{payback['speedup_at_expected_calls']:.4g}x at {args.expected_calls} calls")
    args.out.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
    if args.test_frames:
        return int(report["independent_test"]["status"] != "pass")


if __name__ == "__main__":
    raise SystemExit(main())
