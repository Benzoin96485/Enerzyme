"""Benchmark operators in pairs or complete steps on a fixed molecular graph."""

import json
import math
from collections import Counter
from contextlib import closing, nullcontext

from ..certification.cli import _model_options, model_arguments
from ..certification.frames import frames
from ..certification.inputs import (
    _construction, _embedding_graph, _fixed_scope, _with_precision, embedding_inputs, load_model, molecular_graph,
)


def benchmark_pair(reference, candidate, example, cycles=10, *, rtol=None, atol=None):
    """Check two fixed computations and alternate their timings on the same device.

    Both zero-argument callables must return a floating or complex tensor or
    a flat sequence of them on the device of the example tensor. Include
    gradients in the return value to check and time the backward pass.
    The caller owns the inputs, synchronization across streams and RNG state.
    Each cycle runs reference, candidate, candidate, reference. Report median
    milliseconds and, on CUDA, peak incremental bytes for each implementation.
    This resets the peak allocation counters on the measured CUDA device.
    """
    from statistics import median
    from time import perf_counter

    import torch

    if type(cycles) is not int or cycles < 1:
        raise ValueError("Use at least one timing cycle.")
    if not torch.is_tensor(example) or example.device.type not in ("cpu", "cuda"):
        raise ValueError("Supply an example tensor on CPU or CUDA.")
    device = example.device
    cuda = device.type == "cuda"

    def outputs(fn):
        values = fn()
        if torch.is_tensor(values):
            values = (values,)
        if not isinstance(values, (tuple, list)) or not values or not all(
            torch.is_tensor(v) and v.device == device and (v.is_floating_point() or v.is_complex())
            for v in values
        ):
            raise ValueError("Return floating or complex tensors on the measured device.")
        return tuple(v.detach().clone() for v in values)

    def check():
        a, b = outputs(reference), outputs(candidate)
        torch.testing.assert_close(b, a, rtol=rtol, atol=atol)
        delta = 0.0
        for u, v in zip(a, b):
            if u.numel():
                error = (u - v).abs().max()
                if not torch.isfinite(error):
                    raise ValueError("Non-finite error during benchmark warmup.")
                delta = max(delta, float(error))
        return delta

    delta = max(check(), check())
    samples = [[], []]
    peaks = [0, 0]
    functions = (reference, candidate)
    for method in (0, 1, 1, 0) * cycles:
        if cuda:
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            baseline = torch.cuda.memory_allocated(device)
        start = perf_counter()
        functions[method]()
        if cuda:
            torch.cuda.synchronize(device)
        samples[method].append(1000 * (perf_counter() - start))
        if cuda:
            peaks[method] = max(peaks[method], torch.cuda.max_memory_allocated(device) - baseline)
    old, new = map(median, samples)
    result = dict(reference_ms=old, candidate_ms=new, speedup=old / new, max_abs_delta=delta)
    if cuda:
        result["incremental_peak_bytes"] = peaks
    return result


def _profile(run, device, count):
    import torch

    activities = [torch.profiler.ProfilerActivity.CPU]
    cuda = device.type == "cuda"
    if cuda:
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    with torch.profiler.profile(activities=activities) as profile:
        run()
        if cuda:
            torch.cuda.synchronize(device)
    rows = [dict(operator=e.key, calls=e.count, self_cpu_us=e.self_cpu_time_total,
                 self_device_us=e.self_device_time_total if cuda else None)
            for e in profile.key_averages()]
    metric = "self_device_us" if cuda and any(row["self_device_us"] for row in rows) else "self_cpu_us"
    return dict(ranked_by=metric, operations=sorted(rows, key=lambda row: -row[metric])[:count])


def benchmark(model, data, *, mode="eval", repeats=10, warmup=3, profile=0, seed=419, breakdown=None):
    """Measure an isolated model copy. Input construction and profiling are outside the timed loop.

    Modes are eval, frozen (disable parameter gradients) and train (include
    a backward pass on mean(E²)+mean(Fa²), without an optimizer update).
    Use self-contained modules without hooks. Training applies one mode
    to the full copy and rejects mixed train/eval settings.
    CUDA timing synchronizes each sample and resets peak allocation counters.
    The process peak includes the source and benchmark model copies.
    The incremental CUDA peak subtracts allocations live after warmup.
    A breakdown by layers or approximate stages collects CUDA activities
    on an extra step. Its percentages represent summed device activity.
    """
    import torch

    if mode not in ("eval", "frozen", "train") or type(profile) is not int or profile < 0:
        raise ValueError("Check the benchmark mode and nonnegative profile count.")
    if torch.is_inference_mode_enabled():
        raise ValueError("Computing forces needs coordinate gradients. Leave inference_mode first.")
    from ..models.mp.calibration import _check_probe_model

    _check_probe_model(model, mode == "train", reset_mode=True)
    net = _benchmark_copy(model, mode)
    return _measure(net, data, mode, repeats, warmup, seed, profile, breakdown)


def _benchmark_copy(model, mode):
    from ..models.mp.calibration import _copy_model

    net = _copy_model(model).eval()
    if mode == "frozen":
        net.requires_grad_(False)
    elif mode == "train" and not any(p.requires_grad for p in net.parameters()):
        raise ValueError("Training requires trainable parameters.")
    return net


class NonfiniteTraining(ValueError):
    """A concrete fault on one fixed training control."""

    def __init__(self, kind, name, index, value, repetition):
        self.witness = dict(kind=kind, name=name, index=index, value=str(value), repetition=repetition)
        super().__init__(f"Non-finite training {kind} {name}[{index}] = {value}.")


def _check_loss(loss, repetition):
    value = float(loss)
    if not math.isfinite(value):
        raise NonfiniteTraining("loss", "loss", 0, value, repetition)


def _check_training_values(outputs, grads, repetition):
    import torch
    from ..models.mp.recipe.precision_report import MutableExecution

    for kind, tensors in (("output", outputs), ("gradient", grads)):
        for name, tensor in tensors.items():
            if kind == "output" and name == "_training_loss":
                _check_loss(tensor, repetition)
                continue
            finite = torch.isfinite(tensor).flatten()
            if not finite.all():
                k = int((~finite).nonzero()[0, 0])
                raise NonfiniteTraining(kind, name, k, float(tensor.flatten()[k]), repetition)
    if not grads:
        raise MutableExecution("The training probe produced no parameter gradients.")


def _same_predictions(first, current):
    """Equal total gradients alone do not identify the loss derivative."""
    import torch

    return all(k in current and current[k].dtype == x.dtype and torch.equal(x, current[k].detach().cpu())
               for k, x in first.items())


def _training_gradients(model, graph, *, repeats, terms=None, require_double=False, predictions=None):
    """Differentiate the benchmark objective with the original trainable subset."""
    import torch

    from ..models.mp.calibration import DisconnectedLoss, _force_step, _snapshot, _step_fields, _targets, loss_label
    from ..models.mp.recipe.precision_report import _fixed_execution, _format, _prepare

    fmt = _format(model)
    data = _prepare(graph, *fmt, torch.eye(3, dtype=torch.double))
    stress = "cell" in data
    targets = _targets(terms, *fmt, data)
    net = _benchmark_copy(model, "train").train()
    # Dropout and moving statistics make the two experiments incomparable.
    # Seeding two different devices need not give coupled random masks.
    with _fixed_execution(fmt, models=(net,)):
        for index in range(repeats):
            net.zero_grad(set_to_none=True)
            try:
                out = _force_step(net, _step_fields(data, stress), stress, targets=targets)
            except DisconnectedLoss as exc:
                _check_loss(exc.loss, index)
                raise
            outputs, grads = _snapshot(net, out)
            _check_training_values(outputs, grads, index)
            if predictions is not None and index == 0:
                predictions.update((loss_label(k), outputs[loss_label(k)]) for k, _, _ in terms)
            elif predictions and not _same_predictions(predictions, outputs):
                predictions.clear()
            if require_double and any(x.is_floating_point() and x.dtype != torch.float64
                                      for x in (*outputs.values(), *grads.values())):
                from ..models.mp.recipe.precision_report import MutableExecution

                raise MutableExecution("The FP64 control returned lower precision tensors.")
            snapshot = {k: x.double() for k, x in grads.items()}
            del out, outputs, grads
            yield snapshot


def _loss_signals(model, graph, terms, signals, ids):
    """Find one nonzero target VJP per term, independent of the combined backward."""
    import torch

    from ..models.mp.calibration import _loss_terms, _step_fields, _stress_output, _targets
    from ..models.mp.recipe.precision_report import _fixed_execution, _format, _prepare

    # A successful single-term comparison already witnesses a nonzero gradient.
    if (terms is not None and len(terms) == 1) or (signals and all(row["active"] for row in signals.values())):
        return
    fmt = _format(model)
    data = _prepare(graph, *fmt, torch.eye(3, dtype=torch.double))
    stress = "cell" in data
    fields = _step_fields(data, stress)
    net = _benchmark_copy(model, "train").train()
    params = {k: p for k, p in net.named_parameters() if p.requires_grad}
    with _fixed_execution(fmt, models=(net,)):
        out = _stress_output(net, fields) if stress else net(fields)
        parts = _loss_terms(out, stress, "mean", _targets(terms, *fmt, data))
        pending = {k: loss for k, loss in parts.items() if not signals.get(k, {}).get("active")}
        # The last VJP can release saved tensors as it traverses the graph.
        # Retaining the whole force backward can exceed the actual training peak.
        remaining = sum(loss.requires_grad for loss in pending.values())
        for key, loss in pending.items():
            grads = ()
            if loss.requires_grad:
                remaining -= 1
                grads = torch.autograd.grad(loss, tuple(params.values()), retain_graph=remaining > 0, allow_unused=True)
            peaks = {k: g.detach().abs().amax() for k, g in zip(params, grads) if g is not None and g.numel()}
            row = signals[key] = dict(**ids, active=False)
            if not peaks:
                row["reason"] = "No trainable parameter receives this term."
                continue
            peak, index = torch.stack(list(peaks.values())).max(dim=0)
            if not torch.isfinite(peak):
                row["reason"] = "Non-finite isolated gradient."
            elif not peak:
                row["reason"] = "All gradients of this term are zero on the checked inputs."
            else:
                row.update(active=True, peak=float(peak), parameter=list(peaks)[int(index)])


def _gradient_split(model, high, graph, terms, predictions, high_predictions, worst):
    """Apply the observed loss derivative to the FP64 predictor at one parameter."""
    import torch

    from ..models.mp.calibration import _loss_terms, _step_fields, _stress_output, _targets
    from ..models.mp.recipe.precision_report import _fixed_execution, _format, _prepare

    # Differentiate the loss on independent leaves. A hook on E or Fa can
    # also see paths between predictions, including the force derivative.
    stress = "cell" in graph
    if not predictions or predictions.keys() != high_predictions.keys():
        raise ValueError("Supervised predictions changed across training repeats.")
    # A prediction can feed multiple losses, e.g. E and E_per_atom.
    # Replace one physical output at a time, independent of CLI order.
    names = [k for k in ("E", "Fa", "stress") if k in predictions]
    if len(names) != len(predictions):
        raise ValueError("Unexpected supervised output in gradient replay.")

    def seeds(values, fmt):
        leaves = {k: values[k].to(fmt[0]).detach().requires_grad_() for k in names}
        loss = sum(_loss_terms(leaves, stress, "mean", _targets(terms, *fmt, graph)).values())
        return torch.autograd.grad(loss, tuple(leaves.values()))

    observed = seeds(predictions, _format(model))
    wide = _format(high)
    # Reuse the rounded target geometry of the original FP64 control.
    data = _prepare(graph, *wide, torch.eye(3, dtype=torch.double))

    def replay(incoming):
        # A fresh graph also supports custom backwards that release saved
        # intermediates. Never retain multiple training graphs for this probe.
        net = _benchmark_copy(high, "train").train()
        with _fixed_execution(wide, models=(net,)):
            fields = _step_fields(data, stress)
            out = _stress_output(net, fields) if stress else net(fields)
            if not _same_predictions(high_predictions, out):
                raise ValueError("Supervised FP64 predictions changed on replay.")
            # Total energy may be a scalar or a length-one vector.
            leaves = [(out[k], v.to(out[k]).reshape_as(out[k])) for k, v in zip(names, incoming)
                      if out[k].requires_grad]
            if not leaves:
                raise ValueError("No differentiated outputs in the FP64 replay.")
            values, signals = zip(*leaves)
            net.zero_grad(set_to_none=True)
            # Run the full backward including accumulation hooks.
            torch.autograd.backward(values, signals)
            grad = net.get_parameter(worst["name"]).grad
            if grad is None or grad.dtype != torch.float64:
                raise ValueError("Missing FP64 parameter gradient on replay.")
            result = float(grad.flatten()[worst["index"]])
            if not math.isfinite(result):
                raise ValueError("Nonfinite FP64 parameter gradient on replay.")
            return result

    ref = worst["reference"]
    scale = 1 + abs(ref)
    mixed = replay(observed)
    signal = (mixed - ref) / scale
    response = (worst["candidate"] - mixed) / scale
    if not all(math.isfinite(x) for x in (signal, response)):
        return None
    result = dict(fp64_with_target_seed=mixed, loss_signal=signal, model_response=response)
    if len(names) > 1:
        # Retain the joint measurement even if a partially replaced seed
        # would overflow or a user-defined backward cannot handle it.
        try:
            original = seeds(high_predictions, wide)
            parts, previous = {}, ref
            for i, name in enumerate(names, 1):
                value = mixed if i == len(names) else replay(observed[:i] + original[i:])
                parts[name] = (value - previous) / scale
                if not math.isfinite(parts[name]):
                    raise ValueError("Nonfinite contribution from a loss derivative.")
                previous = value
        except Exception as exc:
            result["by_output_unavailable"] = str(exc) or type(exc).__name__
        else:
            result["loss_signal_by_output"] = parts
    return result


def _compare_training_gradients(model, reference, graph, repeats, terms=None, *, high=None, limits=None):
    """Separate repeated calls, reordered inputs, device changes and promotion."""
    from ..certification.controls import _reverse_edges
    from ..models.mp.calibration import DisconnectedLoss, _details
    from ..models.mp.recipe.precision_report import MutableExecution, _format, _prepare

    limits = limits or {}
    result, controls, samples, gaps = {}, {}, {}, {}
    split_requested = terms and high is not None and "fp64_dL" in limits
    predictions, high_predictions = ({}, {}) if split_requested else (None, None)

    def unavailable(name, reason):
        gaps[name] = str(reason)
        result.pop(name, None)
        samples.pop(name, None)

    def compare(name, before, after, index):
        if name in gaps:
            return
        if before.keys() != after.keys() or any(t.shape != after[k].shape for k, t in before.items()):
            return unavailable(name, "Different active parameters in the gradient comparison.")
        details = _details(before, after, limits.get(name, float("inf")))
        # An unrepresentably large norm ratio still has a component witness.
        if details["worst"] is None or (details["relative_l2"] is None and not any(
                g.count_nonzero().item() for g in before.values())):
            return unavailable(name, "A zero training gradient gives no control for this graph.")
        # The worst component can move even on a single device.
        row = dict(repetition=index, error=details["worst"]["error"])
        if name in limits:
            row.update(outside=details["outside"], sign_changes_outside=details["sign_changes_outside"])
        samples.setdefault(name, []).append(row)
        if name not in result or details["worst"]["error"] > result[name]["worst"]["error"]:
            result[name] = dict(repetition=index, elements=details["elements"], relative_l2=details["relative_l2"],
                                worst=details["worst"])

    def reference_control(key, repeat, net, data, count, *, wide=False):
        # A generator owns the RNG scope until exhausted or closed. Never
        # leave one suspended across a different control or a caller's draw.
        try:
            with closing(_training_gradients(net, data, repeats=count, terms=terms, require_double=wide,
                                             predictions=high_predictions if wide else None)) as trials:
                for index, grads in enumerate(trials):
                    if index == 0:
                        first = grads
                    else:
                        compare(repeat, first, grads, index)
        except (DisconnectedLoss, NonfiniteTraining, MutableExecution) as exc:
            unavailable(repeat if count > 1 else key, f"Reference control unavailable. {exc}")
        else:
            if repeat not in gaps:
                controls[key] = first

    if reference is not None:
        count = max(2, repeats) if "device_repeat_dL" in limits else 1
        reference_control("device_dL", "device_repeat_dL", reference, graph, count)
    if high is not None:
        rounded = _prepare(graph, *_format(model), None)
        reference_control("fp64_dL", "fp64_repeat_dL", high, rounded, 3, wide=True)
    count = max(2, repeats)
    with closing(_training_gradients(model, graph, repeats=count, terms=terms, predictions=predictions)) as trials:
        for index, after in enumerate(trials):
            for name, before in controls.items():
                compare(name, before, after, index)
            if index == 0:
                controls["repeat_dL"] = after
    if "reverse_edges_dL" in limits:
        reverse = _reverse_edges(graph, _format(model)[1])
        if reverse is not None:
            try:
                with closing(_training_gradients(model, reverse, repeats=count, terms=terms)) as trials:
                    for index, after in enumerate(trials):
                        compare("reverse_edges_dL", controls["repeat_dL"], after, index)
            except (DisconnectedLoss, MutableExecution) as exc:
                unavailable("reverse_edges_dL", exc)
            except NonfiniteTraining as exc:
                exc.witness["phase"] = "reverse_edges"
                raise
    # A disconnected or zero target is no test of its parameter gradient.
    # Preserve independent reference repeats, but omit every comparison
    # that needs a live target (including the reversed ordering).
    if "repeat_dL" in gaps:
        for name in (*controls, "reverse_edges_dL"):
            result.pop(name, None)
            samples.pop(name, None)
    for name, observations in samples.items():
        result[name]["samples"] = observations
    # Split a stable, out-of-budget component only. This extra replay is
    # outside the timer and cannot change the measurement or its verdict.
    row = result.get("fp64_dL")
    if split_requested and row and row["worst"]["error"] > limits["fp64_dL"]:
        try:
            if any(k not in result or result[k]["worst"]["error"] for k in ("repeat_dL", "fp64_repeat_dL")):
                raise ValueError("Gradient repeats are missing or differ.")
            split = _gradient_split(model, high, rounded, terms, predictions, high_predictions, row["worst"])
        except Exception as exc:  # The optional replay may invoke user-defined backward code.
            row["split_unavailable"] = str(exc) or type(exc).__name__
        else:
            if split is not None:
                row["split"] = split
            else:
                row["split_unavailable"] = "No finite FP64 response to the observed loss derivative."
    return result, gaps


def _measure(net, data, mode, repeats, warmup=3, seed=419, profile=0, breakdown=None, *, compact=False, terms=None,
             stress=None):
    """Measure a private model. Compact assessment streams supply an already prepared graph."""
    import torch

    from ..certification.api import _metadata
    from ..models.mp.calibration import _targets
    from ..models.mp.precision_identity import numerical_target
    from ..models.mp.recipe.precision_report import _format, _prepare
    from .harness import force_step, measure_steps

    device, dtype = _format(net)
    if breakdown is not None and (device.type != "cuda" or breakdown not in ("layers", "stages")):
        raise ValueError("Use breakdown='layers' or 'stages' on a CUDA model with Kineto support.")
    if mode == "train":
        net.train()
    if not compact:
        # The training and evaluation paths may read different embeddings.
        scalars = embedding_inputs(net)
        data = _embedding_graph(data, scalars)
    batch = _prepare(data, device, dtype, torch.eye(3, dtype=torch.double))
    periodic = "cell" in batch if stress is None else stress
    targets = _targets(terms, device, dtype, batch)
    if periodic or net.training:
        from ..models.mp.calibration import _force_step, _step_fields

        batch = _step_fields(batch, periodic)
    devices = [device.index] if device.type == "cuda" else []
    samples = []

    def run():
        if periodic or net.training:
            if net.training:
                net.zero_grad(set_to_none=True)
                for key in ("Ra", "cell", "offsets"):
                    if key in batch and torch.is_tensor(batch[key]):
                        batch[key].grad = None
            out = _force_step(net, batch, periodic, targets=targets)
            result = out["E"].detach(), out["Fa"].detach()
            if periodic:
                result += (out["stress"].detach(),)
            return (*result, out["_training_loss"]) if net.training else result
        return force_step(net, batch)

    # Observe an existing call on the same batch and mode. Keep the
    # timed loop free of tracing, including when the policy falls back.
    evidence = {}

    def observe():
        from ..models.mp.fusion_cost import trace_fusions

        with trace_fusions(include_unmeasured=False) as calls:
            out = run()
        choices = []
        for call in calls:
            if call["selected"]:
                fields = call["workload"]
                selected = {key: fields[key] for key in ("rule", "operations", "graph_id") if key in fields}
                for key in ("source_edges", "source_triplets", "startup_alternative"):
                    if call.get(key):
                        selected[key] = call[key]
                choices.append(selected)
        declined = Counter(c["reason"] for c in calls if not c["selected"])
        evidence["fusion_warmup"] = dict(considered=len(calls), selected=choices, declined=dict(declined))
        return out

    policy = getattr(getattr(net, "layer_plan", None), "policy", None)
    with torch.enable_grad(), torch.random.fork_rng(devices=devices), _construction(seed):
        if devices:
            with torch.cuda.device(device):
                torch.cuda.manual_seed(seed)
        meta = None if compact else _metadata(net, data)
        if not compact and scalars:
            meta["embedding_inputs"] = scalars
        memory = {}
        median, peak, (energy, forces, *extra) = measure_steps(
            run, device, repeats, warmup=warmup, samples=samples, memory_stats=memory,
            last_warmup=observe if policy is not None else None,
            after_step=(lambda result, index: _check_loss(result[-1], index)) if net.training else None,
        )
        grads = {k: p.grad for k, p in net.named_parameters() if p.grad is not None}
        if mode == "train":
            outputs = dict(E=energy, Fa=forces)
            if periodic:
                outputs["stress"] = extra[0]
            _check_training_values(outputs, grads, warmup + repeats - 1)
        elif not all(torch.isfinite(x).all() for x in (energy, forces, *extra, *grads.values())):
            raise ValueError("Non-finite benchmark outputs or gradients.")
        if compact:
            return dict(median_ms=median, samples_ms=samples, **memory, **evidence)
        result = dict(metadata=meta, target=numerical_target(device), mode=mode, seed=seed, warmup=warmup,
                      repeats=repeats, median_ms=median, samples_ms=samples, process_peak_mib=peak, **memory, **evidence,
                      gradients=len(grads), last_energy=energy.flatten().tolist(),
                      last_force_norm=float(forces.double().norm()))
        if profile:
            result["profile"] = _profile(run, device, profile)
        if breakdown:
            from .profiling import cuda_breakdown

            result["breakdown"] = dict(group=breakdown, **cuda_breakdown(net, run, device, breakdown))
        return result


def add_arguments(subparsers):
    from pathlib import Path

    parser = subparsers.add_parser("benchmark", description=__doc__, help="time energy, forces and training steps")
    model_arguments(parser)
    parser.set_defaults(benchmark_parser=parser)
    parser.add_argument("--atoms", type=int, help="synthetic graph size instead of --dataset")
    parser.add_argument("--seed", type=int, default=419, help="synthetic coordinates and step RNG")
    parser.add_argument("--mode", choices=("eval", "frozen", "train"), default="eval")
    parser.add_argument("--precision-policy", type=Path, help="apply a saved inference precision selection")
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--profile", type=int, default=0, metavar="N", help="report the N costliest operators")
    parser.add_argument("--breakdown", choices=("layers", "stages"),
                        help="attribute CUDA activity to execution layers or approximate computation stages")


def _inputs(args, model):
    if args.atoms is None:
        model.train(args.mode == "train")
        yield from frames(args.dataset, None if args.all_frames else args.frames or [0], args.all_frames,
                          scalars=embedding_inputs(model))
    else:
        from .harness import random_molecules, role_probe_inputs

        yield 0, role_probe_inputs(model, molecular_graph(random_molecules(args.seed, [args.atoms])[0]))


def run(args):
    import yaml

    parser = args.benchmark_parser
    if (args.atoms is None) == (args.dataset is None) or (args.atoms is not None and (args.frames or args.all_frames)):
        parser.error("Use --dataset with optional frame selection, or --atoms for a synthetic example.")
    if args.precision_policy and args.mode != "eval":
        parser.error("The precision policy is valid for evaluation only.")
    if args.test_mode and args.mode == "train":
        parser.error("Choose evaluation mode for --test-mode.")
    try:
        model = _with_precision(load_model(args.source, **_model_options(args)), args.precision_policy)
        with args.output.open("x", encoding="utf8") if args.output else nullcontext() as file:
            for frame, graph in _inputs(args, model):
                result = benchmark(model, graph, mode=args.mode, repeats=args.repeats, warmup=args.warmup,
                                   profile=args.profile, seed=args.seed, breakdown=args.breakdown)
                meta = result["metadata"]
                meta.update(frame=frame, input="synthetic" if args.atoms else "dataset")
                if args.output or args.json:
                    print(json.dumps(result, allow_nan=False), file=file, flush=True)
                else:
                    print(f"{meta['architecture']} [{frame}]  {args.mode}  {result['median_ms']:.4g} ms median  "
                          f"{args.repeats} steps  {meta['weights']}" + _fixed_scope(meta.get("embedding_inputs")))
                    if result["process_peak_mib"] is not None:
                        print(f"Process peak  {result['process_peak_mib']:.4g} MiB allocated")
                    if args.profile:
                        key = result["profile"]["ranked_by"]
                        for row in result["profile"]["operations"]:
                            print(f"{row['operator']}  {row['calls']} calls  {row[key]:.4g} {key}")
                    if args.breakdown:
                        print("Percent of summed CUDA activity")
                        for key, value in result["breakdown"]["percent"].items():
                            print(f"{key}  {value:.3g}%")
    except (OSError, ValueError, TypeError, RuntimeError, KeyError, ImportError, yaml.YAMLError) as error:
        parser.error(str(error))
    return 0
