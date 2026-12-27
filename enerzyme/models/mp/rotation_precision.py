"""Offline inference precision selection with independent rotation validation."""

from itertools import chain, islice, zip_longest
import statistics
from time import perf_counter_ns

import torch

from ...certification._dyadic import DISTANCE_RULE
from ...certification.inputs import _embedding_graph, _fixed_scope, embedding_inputs
from .calibration import _copy_model
from .fusion import compile_layers
from .fusion_cost import program_signature
from .precision import _choices, _install, _plans
from .precision_core import core_regions
from .precision_identity import dispatch_digest, numerical_target, options_digest, policy_digest, runtime
from .precision_tables import _fp64_reductions, _restore_tables, _stored_double, rebuild_precision_tables
from .recipe.precision_report import (
    MIXED_CAST_RULE, _check_seed, _control, _distance, _dtypes, _first_pose, _fixed_execution, _format,
    _fp64_fields, _fp64_mode, _mixed_input_policy, _needs_split, _parameter_format, _prepare, _run,
)
from .recipe.rotation_risk import (
    _check_frame_sampling, _conflicts, _events, _probability, _validate_limits, measure_rotation_risk, rotation_pairs,
)


_FORMAT = "enerzyme.rotation_precision.v4"
_GRAPH_DIGESTS = ("graph_sha256", "edge_multiset_sha256", "input_multiset_sha256")


def _identity(model):
    from ...certification.inputs import model_digest
    from .nn.guards import can_inline

    fmt = _format(model)
    device = fmt[0]
    if any(t.device != device for t in (*model.parameters(), *model.buffers())):
        raise ValueError("All model tensors must be on the same device.")
    if any(not can_inline(m) for m in model.modules()):
        raise ValueError("Use a model without hooks or overridden forwards for precision replay.")
    return dict(program=program_signature(model), options_sha256=options_digest(model), **_dtypes(model, fmt),
                dispatch_sha256=dispatch_digest(model),
                test_mode=getattr(model, "test_mode", None),
                # Identical weights can switch the forward and force VJP from MM
                # to BMM when frozen. Program order already binds these bits to names.
                parameter_grad=[p.requires_grad for p in model.parameters()],
                tensors_sha256=model_digest(model),
                config_sha256=getattr(model, "_certification_source", {}).get("config_sha256"),
                target=numerical_target(device), runtime=runtime())


def _prior_policies(model):
    return [p["policy_sha256"] for p in getattr(model, "_certification_policies", ())]


def _bind_selected_weights(net, report):
    """Transfer provenance only across a verified source-to-policy conversion."""
    if hasattr(net, "_certification_tensors_sha256"):
        matched = net._certification_tensors_sha256 == report["source"]["tensors_sha256"]
        net._certification_tensors_sha256 = report["selected_model"]["tensors_sha256"] if matched else None
    # Keep only the selection inputs and their provenance. Passing a
    # returned model to assess must not turn calibration data into a test
    # set. Do not attach candidate timings or a historical pass.
    design = report["design"]
    evidence = dict(
        format=report["format"], policy_sha256=report["policy_sha256"], selected=report["selected"],
        input_dtype=_format(net)[1], calibration=design.get("calibration_frames", 0),
        holdout=design.get("holdout_frames", 0), hashes={k: tuple(design[k]) for k in _GRAPH_DIGESTS},
    )
    net._certification_policies = (*getattr(net, "_certification_policies", ()), evidence)
    return net


def _local_plans(net):
    if not hasattr(net, "post_sequence"):
        return
    reductions = _plans(list(_choices(net)))
    core = ((span,) for span in core_regions(net))
    # Interleave reductions and opt-in Core spans so a large family
    # of nested affine reductions cannot consume the entire pilot.
    for pair in zip_longest(reductions, core):
        yield from (plan for plan in pair if plan is not None)


def _input_policies(low, *, selected=None):
    """Preserve graph inputs, optionally ending the wide path after geometry."""
    from ..layers._base_layer import BaseFFCore
    from .precision_regions import geometry_boundary

    if not isinstance(low, BaseFFCore) or type(low).forward is not BaseFFCore.forward:
        return
    # Some pipelines cannot consume double inputs with single weights. Their
    # pilot records the incompatibility and the remaining search continues.
    if selected in (None, "fp32_fp64_inputs"):
        mixed = _copy_model(low)
        mixed.precision_input_dtype = torch.float64
        yield "fp32_fp64_inputs", mixed, dict(input_dtype="torch.float64")
        del mixed

    if selected not in (None, "fp32_fp64_geometry") or not geometry_boundary(low):
        return
    mixed = _copy_model(low)
    mixed.precision_input_dtype = torch.float64
    first = low.pre_sequence[0]
    if any(t.is_floating_point() for t in (*first.parameters(), *first.buffers())):
        mixed.pre_sequence[0] = _stored_double(first)[0]
    # Follow an explicit promotion of the control without adding checkpoint keys.
    marker = torch.empty(0, dtype=torch.float32, device=_format(low)[0])
    mixed.register_buffer("_precision_after_geometry", marker, persistent=False)
    yield "fp32_fp64_geometry", mixed, dict(
        input_dtype="torch.float64", boundary="pre_sequence.0", layer=type(first).__name__,
        geometry_dtype="torch.float64", graph_after_geometry="torch.float32",
    )


def _candidates(model, max_local, allow_downcast, try_fp64_inputs=False, *, selected=None):
    """Replay uses the pilot's eligibility rules and order, building only the selected model."""
    if selected in (None, "original"):
        yield "original", _copy_model(model), {}
    _, input_dtype = _format(model)
    if (input_dtype == torch.float32 or allow_downcast) and (
            selected is None or selected.startswith(("fp32", "local_"))):
        low = compile_layers(_copy_model(model).float(), enabled=False)
        if hasattr(low, "precision_input_dtype"):
            del low.precision_input_dtype
            if hasattr(low, "_precision_after_geometry"):
                del low._precision_after_geometry
        if input_dtype == torch.float64 and selected in (None, "fp32"):
            yield "fp32", low, {}
        if try_fp64_inputs:
            yield from _input_policies(low, selected=selected)
        for index, plan in enumerate(islice(_local_plans(low), max_local)):
            name = f"local_{index}"
            if selected not in (None, name):
                continue
            description = [r.describe(low) for r in plan]
            yield name, _install(_copy_model(low), plan), dict(regions=description)
        del low
    # Some modules rebuild canonical coefficients on .double(). A pure
    # promotion and a table rebuild are separate, auditable policies.
    # Deployment policies evaluate learned embedding projections in
    # their new format. Only measurements pin the effective lookup.
    if selected in (None, "fp64") and _parameter_format(model)[1] != torch.float64:
        yield "fp64", compile_layers(_stored_double(model)[0], enabled=False), {}
    if selected in (None, "fp64_tables"):
        # A prior execution may have mutated buffers. Do not let the
        # table policy inherit any state from the preceding pilot.
        high = compile_layers(_stored_double(model)[0], enabled=False)
        tables = _restore_tables(high)
        if tables["changes"]:
            yield "fp64_tables", high, dict(tables=tables)
        del high
    if selected in (None, "fp64_compute"):
        yield from _wide_reductions(model)


def _wide_reductions(model, order=None):
    if next(_fp64_reductions(model), None) is None:
        return
    net, tables = rebuild_precision_tables(model, quadrature_order=order, preserve_fp64=True)
    detail = dict(tables=tables)
    if order is None:
        name = "fp64_compute"
    else:
        detail["quadrature_order"] = order
        name = f"fp64_grid_{order}_compute"
    yield name, compile_layers(net, enabled=False), detail


def _refinements(model, orders):
    """An order request can select the same rule as a smaller request."""
    seen = []
    for order in orders:
        name = f"fp64_grid_{order}"
        try:
            net, tables = rebuild_precision_tables(model, quadrature_order=order)
        except ValueError as exc:
            yield name, None, dict(quadrature_order=order, skipped=str(exc).splitlines()[0])
            continue
        changes = tables["quadrature"]
        if not changes or changes in seen:
            reason = "No finer typed grid." if not changes else "Same grids as an earlier candidate."
            del net
            yield name, None, dict(quadrature_order=order, skipped=reason)
            continue
        seen.append(changes)
        yield name, compile_layers(net, enabled=False), dict(quadrature_order=order, tables=tables)
        del net
        yield from _wide_reductions(model, order)


def _retrieve(model, design, entry):
    if not isinstance(entry["name"], str):
        raise ValueError("Invalid precision policy name.")
    order = entry["policy"].get("quadrature_order")
    if order in design.get("quadrature_orders", ()):
        candidates = _refinements(model, [order])
    else:
        candidates = _candidates(model, design["max_local"], design["allow_downcast"],
                                 design.get("try_fp64_inputs", False), selected=entry["name"])
    for name, net, detail in candidates:
        if name == entry["name"] and detail == entry["policy"]:
            return net
    raise ValueError("The selected precision region is no longer available.")


def _latency(model, graphs, repeats):
    """Warm graph evaluations, excluding graph construction and host transfers."""
    fmt = _format(model)
    device = fmt[0]
    eye = torch.eye(3, dtype=torch.double)
    samples = []
    with _fixed_execution(fmt, models=(model,)):
        for _ in range(repeats):
            elapsed = 0
            for graph in graphs:
                inputs = _prepare(graph, *fmt, eye)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                start = perf_counter_ns()
                out = model(inputs)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                elapsed += perf_counter_ns() - start
                del out
            samples.append(elapsed / (1.e6 * len(graphs)))
    return samples


def _validation_order(rows, min_latency_gain):
    """Keep the source ahead of marginal alternatives while it is viable."""
    eligible = sorted((r for r in rows if "median_ms" in r), key=lambda r: r["median_ms"])
    if "median_ms" in rows[0]:
        original = rows[0]
        baseline = original["median_ms"]
        for row in eligible:
            row["latency_gain"] = 1 - row["median_ms"] / baseline
        # rows[0] is the first policy generated. Stable sorting breaks
        # equal-latency ties in its favour. Keep slower policies available
        # if the source itself fails the independent risk test.
        eligible.sort(key=lambda row: row is not original and
                      row["median_ms"] > baseline * (1 - min_latency_gain))
    return eligible


def _graphs(data, scalars):
    rows = [data] if isinstance(data, dict) else data
    return tuple(_embedding_graph(row, scalars, index=i) for i, row in enumerate(rows))


def _identity_drift(candidate, reference, graphs, limits, fp64, fp64_mode):
    """An extra deterministic veto at the supplied orientations."""
    fmt, ref = _format(candidate), _format(reference)
    eye = torch.eye(3, dtype=torch.double)
    rows = []
    promoted, control = _control(candidate, graphs, fp64, fp64_mode, split_vjp=_needs_split(fp64))
    with _fixed_execution(fmt, ref, models=(candidate, reference, promoted)):
        for graph in graphs:
            e, f, extra = _first_pose(candidate, graph, fmt, eye, promoted)
            e0, f0 = _run(reference, graph, ref, eye)
            energy, forces = _distance(e, f, e0, f0)
            rows.append(dict(E=energy, Fa=forces, **extra))
    thresholds = {**limits, **fp64}
    failed = sorted(k for k, limit in thresholds.items() if any(row[k] > limit for row in rows))
    return dict(accepted=not failed, frames=rows, failed=failed, fp64_control=control)


def _joint_limits(tolerance, change_tolerance):
    if change_tolerance is None:
        change_tolerance = tolerance
    if not isinstance(tolerance, dict) or not tolerance or not isinstance(change_tolerance, dict) or not (
            tolerance.keys() <= change_tolerance.keys() <= {"E", "Fa"}):
        raise ValueError("Give a rotation limit and a matching change limit for each requested E or Fa.")
    limits = {"rotation_" + k: v for k, v in tolerance.items()}
    limits.update({"change_" + k: v for k, v in change_tolerance.items()})
    return limits, change_tolerance


def check_rotation_budgets(model, data, *, tolerance, change_tolerance=None, pairs=64, seed=23177,
                           max_probability=.05, confidence=.95, frame_sampling="all", check_at=()):
    """Check for statistical conflicts before searching for an inference policy.

    Use an eval model and the same graphs, thresholds and frame sampling as
    compile_rotation_precision. Each source trial tests whether any requested
    rotation gap exceeds its rotation limit plus twice its change limit.
    The one-sided binomial lower limit implies a lower bound on joint
    failure probability for any fixed replacement on this population.
    Drift is tested at the first pose of a pair. With uniform sampling the
    bound is for mean risk. With all frames it covers the union event.

    Optionally predeclare increasing interim pair counts with
    ``check_at=(4, 8)``. The final count is ``pairs``. Each look reuses
    the previous draws and gets an equal share of the error probability.
    Only a conflict stops sampling early. The returned ``pairs`` is
    the actual count and ``looks`` contains the limits checked so far.

    Comparisons use exact distances between the stored aligned predictions.
    The conclusion assumes a fixed prediction per graph and pose. It does
    not cover rounding in a separate norm kernel, other graphs or the
    worst-case orbit. An undetermined result leaves feasibility open.
    Use fresh validation poses after tuning any budgets.
    """
    from ...certification.inputs import tensor_digest
    from .recipe.precision_report import _validate_graph

    _check_seed(seed)
    _check_frame_sampling(frame_sampling)
    _probability(max_probability, "max_probability")
    _probability(confidence, "confidence")
    if type(pairs) is not int or pairs < 1:
        raise ValueError("Use a positive integer pair count.")
    if (not isinstance(check_at, (tuple, list))
            or any(type(n) is not int or not 0 < n < pairs for n in check_at)
            or any(a >= b for a, b in zip(check_at, check_at[1:]))):
        raise ValueError("check_at must be an increasing list or tuple of positive integers below pairs.")
    plan = (*check_at, pairs)
    limits, _ = _joint_limits(tolerance, change_tolerance)
    _validate_limits(limits, model, "model")
    scalars = embedding_inputs(model)
    graphs = _graphs(data, scalars)
    if not graphs:
        raise ValueError("Provide at least one graph.")
    for graph in graphs:
        _validate_graph(graph, scalars)
    source = _identity(model)
    hashes = [tensor_digest((k, t) for k, t in g.items() if torch.is_tensor(t)) for g in graphs]
    result = _conflicts(_copy_model(model), graphs, limits, plan=plan, seed=seed, confidence=confidence,
                        frame_sampling=frame_sampling, max_probability=max_probability)
    conflict = result["probability_lower"] > max_probability
    return dict(format="enerzyme.rotation_budget_check.v1",
                status="statistical_conflict" if conflict else "undetermined",
                source=source, graph_sha256=hashes, seed=seed, confidence=confidence,
                frame_sampling=frame_sampling, thresholds=limits, max_probability=max_probability,
                method="clopper_pearson_source_separation", force_norm="frobenius",
                assumption="Independent Haar pairs, predeclared thresholds and fixed graphs and predictions. "
                           "Exact distances on stored aligned outputs. Change at the first pose. "
                           "Uniform sampling averages over frames. Otherwise the event covers all frames."
                           + _fixed_scope(scalars),
                **result)


def compile_rotation_precision(model, data, *, tolerance, change_tolerance=None, holdouts=(),
                               max_probability=.05, confidence=.95, pairs=None, screen_pairs=2,
                               seed=419, max_local=4, repeats=3, allow_downcast=True, min_latency_gain=0.,
                               frame_sampling="all", fp64_tolerance=None, fp64_mode="model", quadrature_orders=(),
                               try_fp64_inputs=False):
    """Pick a low-latency inference policy subject to a joint rotation and drift risk budget.

    Pass an eval model, one graph or a collection of graphs, and nonnegative
    absolute tolerances keyed by E and/or Fa. If omitted the same thresholds
    limit prediction changes against the input model. Holdouts are used only
    after screening. All pilot samples are discarded for inference. A fixed
    number of fresh Haar pairs tests a single event across the requested
    metrics, with a simultaneous correction across surviving policies.
    By default, test every graph for each pair. With frame_sampling="uniform"
    validate the average risk over the supplied graphs by drawing one graph
    uniformly with replacement per pair. The pilot still uses all calibration
    graphs. The identity check always covers all graphs including holdouts.
    Also veto changes beyond the drift tolerance at the supplied orientations.
    With fp64_tolerance, also test each candidate against a promoted copy
    on the same rounded inputs. Set separate absolute E and/or Fa limits.
    Select fp64_mode="trace" to lift ATen operations with rounded literals.
    In either trace mode, forward_Fa and reverse_Fa tolerances activate
    a second replay at the unit seed of the coordinate VJP. In eager_trace
    these apply to the eager control. Use dispatch_E and dispatch_Fa to
    check the difference between the measured and eager execution.
    Use "eager_trace" to request eager kernels and math SDPA in the control alone.
    This is an execution diagnostic, with no exact arithmetic guarantee.

    Supply quadrature_orders to also try FP64 policies that refine typed
    s2_grid and s2_project pairs. These changes can alter learned predictions.
    Use change_tolerance to limit that drift. By default the search keeps
    the original quadrature and resolution. For known internal FP32
    normalization sites, compare retaining FP64 inputs on a separate copy.

    Return an independent model and a JSON-compatible record. An unresolved
    search returns the original settings. Timing uses preconstructed inputs.
    With min_latency_gain=0.05 the search prefers a qualifying original
    unless another qualifying policy lowers measured median latency by at
    least 5%. The timing margin is a preference, with no speed guarantee.
    With try_fp64_inputs also test FP64 graph inputs on FP32 pipelines.
    One variant widens the first geometry layer and casts its output
    graph to FP32. Construct inputs in selected_model.input_dtype if
    present, otherwise in selected_model.dtype, on the selected device.
    """
    from ...certification.inputs import edge_multiset_digest, tensor_digest

    _check_seed(seed)
    _check_frame_sampling(frame_sampling)
    if not isinstance(quadrature_orders, (tuple, list)) or any(
            type(order) is not int or order < 1 for order in quadrature_orders):
        raise ValueError("Use a list or tuple of positive integer quadrature_orders.")
    quadrature_orders = sorted(set(quadrature_orders))
    if type(min_latency_gain) not in (int, float) or not 0 <= min_latency_gain < 1:
        raise ValueError("min_latency_gain must be a fraction in [0, 1).")
    if (torch.is_inference_mode_enabled() or not torch.is_grad_enabled()
            or type(max_local) is not int or not 0 <= max_local <= 128
            or type(allow_downcast) is not bool or type(try_fp64_inputs) is not bool
            or any(type(n) is not int or n < 1 for n in (screen_pairs, repeats))
            or (pairs is not None and (type(pairs) is not int or pairs < 1))):
        raise ValueError("Check precision search options and enable autograd.")
    limits, change_tolerance = _joint_limits(tolerance, change_tolerance)
    rotation_pairs(max_probability, confidence)
    if fp64_tolerance is not None and (not isinstance(fp64_tolerance, dict) or not fp64_tolerance
                                       or not fp64_tolerance.keys() <= set(_fp64_fields(fp64_mode))):
        raise ValueError(f"Use nonempty fp64_tolerance limits from {_fp64_fields(fp64_mode)}.")
    fp64 = {"fp64_" + k: v for k, v in (fp64_tolerance or {}).items()}
    _fp64_mode(fp64_mode, fp64)
    limits.update(fp64)
    _validate_limits(limits, model, fp64_mode)
    scalars = embedding_inputs(model)
    graphs, extra = _graphs(data, scalars), _graphs(holdouts, scalars)
    if not graphs:
        raise ValueError("Provide at least one calibration graph.")
    source = _identity(model)
    # Separate deterministic streams. Never choose a policy or set a
    # threshold with validation poses and then reuse those as a pilot.
    validation_seed = seed ^ 0x5D723C19
    design = dict(distance_rule=DISTANCE_RULE, max_local=max_local,
                  allow_downcast=allow_downcast, try_fp64_inputs=try_fp64_inputs,
                  screen_pairs=screen_pairs,
                  min_latency_gain=min_latency_gain,
                  validation_seed=validation_seed, seed=seed, repeats=repeats,
                  confidence=confidence, max_probability=max_probability, thresholds=limits,
                  frame_sampling=frame_sampling, fp64_mode=fp64_mode, quadrature_orders=quadrature_orders,
                  calibration_frames=len(graphs), holdout_frames=len(extra),
                  graph_sha256=[tensor_digest((k, t) for k, t in g.items() if torch.is_tensor(t))
                                for g in (*graphs, *extra)],
                  edge_multiset_sha256=[edge_multiset_digest(g) for g in (*graphs, *extra)])
    # A parent can select the original weights and still use frames that
    # must count as overlaps when the child is replayed in another process.
    if prior := _prior_policies(model):
        design["prior_policies"] = prior
    rows = []
    scope = ("Mean risk under uniform sampling of the supplied graphs."
             if frame_sampling == "uniform" else "Joint risk over all supplied graphs.")
    result = dict(format=_FORMAT, status="unresolved", source=source, design=design, candidates=rows,
                  selected=None, scope=f"Fixed-graph inference. {scope} Statistical evidence only."
                  + _fixed_scope(scalars))
    reference = _copy_model(model)
    candidates = chain(_candidates(model, max_local, allow_downcast, try_fp64_inputs),
                       _refinements(model, quadrature_orders))
    for name, candidate, policy in candidates:
        row = dict(name=name, policy=policy)
        rows.append(row)
        if candidate is None:
            row["reason"] = policy["skipped"]
            continue
        try:
            trial = _events(candidate, graphs, limits, reference=reference, pairs=screen_pairs, seed=seed,
                            stop=lambda count: count > 0, fp64_mode=fp64_mode)
            row["screen"] = trial
            if not trial["failures"]:
                samples = _latency(candidate, graphs, repeats)
                median = statistics.median(samples)
                if median <= 0:
                    raise ValueError("Invalid latency measurement.")
                row.update(samples_ms=samples, median_ms=median,
                           mad_ms=statistics.median(abs(t - median) for t in samples))
        except (ValueError, RuntimeError, NotImplementedError) as exc:
            if name == "original" or isinstance(exc, torch.OutOfMemoryError):
                raise
            row["reason"] = str(exc).splitlines()[0]
        finally:
            del candidate
    eligible = _validation_order(rows, min_latency_gain)
    design["validation_order"] = [r["name"] for r in eligible]
    if not eligible:
        result["reason"] = "No policy survived screening."
        return _copy_model(model), result

    design["comparisons"] = len(eligible)
    minimum = rotation_pairs(max_probability, confidence, comparisons=len(eligible))
    design["pairs"] = pairs if pairs is not None else minimum
    if design["pairs"] < minimum:
        result["reason"] = f"At least {minimum} validation pairs are needed even with zero failures."
        return _copy_model(model), result
    for row in eligible:
        candidate = _retrieve(model, design, row)
        try:
            drift = _identity_drift(candidate, reference, (*graphs, *extra), change_tolerance, fp64, fp64_mode)
            row["identity_drift"] = drift
            if not drift["accepted"]:
                row["reason"] = "Prediction change at a supplied orientation exceeded the limit for " + ", ".join(
                    drift["failed"])
                continue
            validation = measure_rotation_risk(
                candidate, (*graphs, *extra), thresholds=limits, reference=reference,
                pairs=design["pairs"], confidence=confidence, max_probability=max_probability,
                comparisons=len(eligible), seed=validation_seed, early_reject=True, frame_sampling=frame_sampling,
                fp64_mode=fp64_mode,
            )
        except (ValueError, RuntimeError) as exc:
            if row["name"] == "original" or isinstance(exc, torch.OutOfMemoryError):
                raise
            row["reason"] = str(exc).splitlines()[0]
        else:
            row["validation"] = validation
            if validation["accepted"]:
                result.update(status="statistical_pass", selected=row["name"], selected_model=_identity(candidate))
                dtype = _format(candidate)[1]
                design["input_multiset_sha256"] = [
                    edge_multiset_digest(g, input_dtype=dtype) for g in (*graphs, *extra)
                ]
                result["policy_sha256"] = policy_digest(result)
                return _bind_selected_weights(candidate, result), result
        finally:
            del candidate
    result["reason"] = "No policy passed independent validation."
    return _copy_model(model), result


def _validate_graph_digests(design):
    """Replays need the inputs, edge order and rounding controls for every frame."""
    import re

    counts = ("calibration_frames", "holdout_frames")
    if (not isinstance(design, dict) or any(type(design.get(k)) is not int for k in counts)
            or design["calibration_frames"] < 1 or design["holdout_frames"] < 0):
        raise ValueError("Invalid precision report frame counts.")
    total = sum(design[k] for k in counts)
    for field in _GRAPH_DIGESTS:
        values = design.get(field)
        if (not isinstance(values, list) or len(values) != total
                or any(not isinstance(v, str) or not re.fullmatch("[0-9a-f]{64}", v) for v in values)):
            raise ValueError(f"Invalid precision report graph digests in {field}.")


def apply_rotation_precision(model, report):
    """Replay a successful policy on the same source weights and target.

    The fingerprint binds weights, parameter gradient flags, structure, device
    and runtime settings. Use trusted reports. These checks catch accidental edits and
    do not authenticate reports or inspect arbitrary Python code. Revalidate
    after changing source code, custom operators or input distribution.
    """
    if isinstance(report, dict) and report.get("format") == "enerzyme.rotation_precision.v1":
        raise ValueError("Re-run precision selection. The older policy could round an exceedance down to a tie.")
    if isinstance(report, dict) and report.get("format") in ("enerzyme.rotation_precision.v2",
                                                              "enerzyme.rotation_precision.v3"):
        raise ValueError("Re-run precision selection. Older policies lack the parameter gradient mask.")
    valid = (isinstance(report, dict) and report.get("format") == _FORMAT
             and report.get("status") == "statistical_pass" and isinstance(report.get("source"), dict))
    current = _identity(model) if valid else None
    if not valid or report["source"] != current:
        changed = [key for key in current if report["source"].get(key) != current[key]] if valid else []
        detail = f" Changed fields include {', '.join(changed)}." if changed else ""
        raise ValueError("Expected a successful policy for these model tensors, program and device. "
                         "Check the runtime settings, including deterministic algorithms, and recalibrate if needed."
                         + detail)
    if report.get("policy_sha256") != policy_digest(report):
        raise ValueError("The precision report was edited or is incomplete. Re-run calibration.")
    _validate_graph_digests(report.get("design"))
    prior = report["design"].get("prior_policies")
    if prior is not None and prior != _prior_policies(model):
        raise ValueError("Replay the preceding precision policies in order before applying this policy.")
    selected = [row for row in report["candidates"] if row["name"] == report["selected"]]
    if (len(selected) != 1 or not selected[0].get("validation", {}).get("accepted")
            or not selected[0].get("identity_drift", {}).get("accepted")):
        raise ValueError("Missing accepted validation record.")
    net = _retrieve(model, report["design"], selected[0])
    if _identity(net) != report["selected_model"]:
        raise ValueError("Replaying the precision policy changed the selected model.")
    if report["design"]["fp64_mode"] in ("trace", "eager_trace") and _mixed_input_policy(net):
        for key in ("identity_drift", "validation"):
            control = selected[0][key].get("fp64_control") or {}
            if control.get("cast_rule") != MIXED_CAST_RULE:
                raise ValueError("Re-run precision selection with the current mixed-input table cast rule.")
    return _bind_selected_weights(net, report)
