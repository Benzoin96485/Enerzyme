"""High-level offline certification for Enerzyme models."""

import math
import sys
from contextlib import contextmanager
from os import PathLike
from threading import RLock

from .inputs import (_embedding_graph, _fixed_scope, _load_model, embedding_inputs, load_model as load_model,
                     model_digest, tensor_digest)
from .report import CertificationReport

METHOD_OPTIONS = {
    "static": ("permutation", "assume_spherical_activation", "gradient_consistency", "verify_rewrites",
               "bound_spherical_products", "spherical_radius", "frame_min_length"),
    "sampled": ("pairs", "confidence", "seed", "reference", "change_tolerance", "autocast_dtype",
                "permutation", "compare_fp64", "fp64_tolerance", "fp64_mode", "split_vjp"),
    "risk": ("pairs", "confidence", "seed", "reference", "change_tolerance",
             "max_probability", "frame_sampling", "fp64_tolerance", "fp64_mode"),
    "response": ("direction", "step", "seed"),
    "sensitivity": ("rotations", "seed", "resolution"),
    "rigorous": ("bits", "witness", "search_rotations", "max_response", "witness_only"),
    "trace": ("split_vjp", "fp64_mode"),
    "vjp": ("bits", "max_reference_bits", "elementary_units", "adjoint_transfer",
            "adjoint_block_size"),
    "roundoff": ("bits", "max_reference_bits", "elementary_units", "split_vjp", "adjoint_transfer",
                 "adjoint_block_size", "joint_block_size", "compare_device",
                 "compare_repeats", "compare_fp64", "fp64_mode"),
}
METHODS = tuple(METHOD_OPTIONS)
_BOOLEAN_OPTIONS = {"permutation", "assume_spherical_activation", "gradient_consistency", "verify_rewrites",
                    "bound_spherical_products", "max_response", "witness_only", "split_vjp", "adjoint_transfer",
                    "compare_fp64"}
_LOCK = RLock()


def _validate_options(method, options):
    """Reject unknown or inapplicable options before opening a checkpoint or journal."""
    if method not in METHODS:
        raise ValueError(f"Choose a method in {METHODS}.")
    extra = options.keys() - set(METHOD_OPTIONS[method]) - {"symmetry", "observables", "tolerance"}
    if extra:
        hint = " Use symmetry to select a group." if "group" in extra else ""
        raise ValueError(f"Unexpected options for {method} ({', '.join(sorted(extra))}).{hint}")
    for key in _BOOLEAN_OPTIONS.intersection(options):
        if type(options[key]) is not bool:
            raise ValueError(f"Expected a boolean for {key}.")
    if options.get("witness_only") and (options.get("max_response") or
            (options.get("witness") is None and not options.get("search_rotations"))):
        raise ValueError("witness_only needs witness seeds or search_rotations and excludes max_response.")
    for key in ("spherical_radius", "frame_min_length"):
        x = options.get(key)
        if x is not None and (type(x) not in (int, float) or not 0 <= x <= sys.float_info.max
                              or (key == "frame_min_length" and not x)):
            sign = "positive" if key == "frame_min_length" else "nonnegative"
            raise ValueError(f"{key} must be finite and {sign}.")
    if "seed" in options and not (method == "response" and options["seed"] is None):
        from ..models.mp.recipe.precision_report import _check_seed

        _check_seed(options["seed"])
    if method == "risk" and options.get("reference") is not None and not options.get("change_tolerance"):
        raise ValueError("Specify change_tolerance to include a reference in joint risk.")
    if method == "risk" and "frame_sampling" in options:
        from ..models.mp.recipe.rotation_risk import _check_frame_sampling

        _check_frame_sampling(options["frame_sampling"])
    if method == "roundoff" and options.get("compare_repeats") is not None and options.get("compare_device") is None:
        raise ValueError("compare_repeats requires compare_device.")
    if "fp64_mode" in options:
        from ..models.mp.recipe.precision_report import _fp64_mode

        _fp64_mode(options["fp64_mode"], True)
        if method == "trace":
            if options["fp64_mode"] == "model":
                raise ValueError("Use fp64_mode='trace' or 'eager_trace' for trace estimates.")
            return
        if method == "roundoff" and options["fp64_mode"] not in ("model", "trace"):
            raise ValueError("Roundoff supports fp64_mode='model' or 'trace'.")
        split = method == "sampled" and options.get("split_vjp")
        if not (options.get("compare_fp64") or options.get("fp64_tolerance") or split):
            raise ValueError("Select compare_fp64 or fp64_tolerance to use fp64_mode.")


@contextmanager
def _precision(bits):
    # Arb context precision and the interpreter's short-lived map caches
    # are shared. Keep nested evaluations at the caller's original precision.
    if type(bits) is not int or bits < 160:
        raise ValueError("Use at least 160 bits for certification.")
    try:
        from flint import ctx
    except ModuleNotFoundError as e:
        if e.name != "flint":
            raise
        raise ImportError("This method needs the optional 'enerzyme[certification]' extra.") from e
    with _LOCK, ctx.workprec(bits):
        yield


def _source_view(model):
    """Read a validated static plan's source on the same parameter owners."""
    from copy import copy

    view = copy(model)
    view.layer_plan = None
    return view


def _static(model, fields, group, *, assume_spherical_activation=False, permutation=False,
            gradient_consistency=False, verify_rewrites=False, bound_spherical_products=False,
            spherical_radius=None, frame_min_length=None):
    from ..models.mp.recipe import (analyze_rewrites, analyze_symmetry, require_gradient_consistency,
                                    require_rewrites, require_symmetry, symmetry_obligations)
    from ..models.mp.recipe.symmetry import GROUPS

    with _LOCK:
        layers = getattr(model, "layer_plan", None)
        proof = analyze_rewrites(model, layers=layers) if verify_rewrites else None
        transfer = (proof is not None and proof["status"] == "certified" and "layer_transfers" in proof
                    and layers.policy is None and layers.recipe_search is None)
        if transfer:
            model = _source_view(model)
        report = analyze_symmetry(model, stress="stress" in fields, assume_spherical_activation=assume_spherical_activation,
                                  bound_spherical_products=bound_spherical_products,
                                  spherical_radius=spherical_radius, frame_min_length=frame_min_length)
    actions = GROUPS[group] + (("permutation",) if permutation else ())
    checks = {}
    for field in fields:
        item = report["outputs"].get(field, {})
        statuses = {name: item.get("checks", {}).get(name, "unknown") for name in actions}
        try:
            require_symmetry(report, *actions, output=field)
        except ValueError as e:
            # A local contract failure need not produce an observable counterexample.
            checks[field] = dict(status="undetermined", actions=statuses, reason=str(e))
        else:
            status = "conditional" if "assumed" in statuses.values() else "certified"
            checks[field] = dict(status=status, actions=statuses, sites=item.get("assumption_sites", []))
        if item and checks[field]["status"] != "certified":
            # Keep one live path per distinct premise. A client should
            # never have to interpret the text of require_symmetry().
            issues = []
            for cause in symmetry_obligations(report, output=field):
                affected = [k for k in actions if k in cause["actions"]]
                if affected:
                    issues.append(dict(cause, actions=affected))
            if issues:
                checks[field]["issues"] = issues
    derivative = report["derivatives"]
    evidence = dict(gradient_consistency=derivative["gradient_consistency"],
                    derivative_diagnostics=derivative["diagnostics"], continuity=derivative["continuity"],
                    spherical_assumptions=report.get("spherical_activation_assumptions", {}))
    if bound_spherical_products or spherical_radius is not None or frame_min_length is not None:
        evidence["local_bounds"] = dict(
            scope="Local maps with stored coefficients in real arithmetic. No whole-model error budget.",
            spherical_radius=spherical_radius, frame_min_length=frame_min_length,
            bound_spherical_products=bound_spherical_products,
            spherical_quadrature=report.get("spherical_quadrature", {}), frames=report.get("frame_bounds", []),
        )
    if gradient_consistency:
        try:
            require_gradient_consistency(report)
        except ValueError as error:
            checks["gradient_consistency"] = dict(status="undetermined", reason=str(error))
            groups = {}
            for issue in derivative["diagnostics"]:
                key = issue["kind"], issue["operation"], issue["reason"]
                groups.setdefault(key, dict(issue, occurrences=0))["occurrences"] += 1
            if groups:
                checks["gradient_consistency"]["issues"] = list(groups.values())
        else:
            checks["gradient_consistency"] = dict(status="certified")
    assumptions = list(report["assumptions"])
    if gradient_consistency:
        assumptions.extend(derivative["assumptions"])
    if verify_rewrites:
        evidence["rewrites"] = proof
        try:
            require_rewrites(proof)
        except ValueError as error:
            checks["rewrites"] = dict(status="undetermined", reason=str(error))
            sites = [{"block": k, "reason": v.get("reason")} for k, v in proof.get("blocks", {}).items()
                     if v.get("status") != "certified"]
            if sites:
                checks["rewrites"]["issues"] = sites
        else:
            checks["rewrites"] = dict(status="certified")
            assumptions.extend(proof["assumptions"])
            if transfer:
                checks["rewrites"]["layer_transfers"] = sorted(proof["layer_transfers"])
                assumptions.append("Source checks transfer through the checked static layer plan under its runtime "
                                   "guards, including complete receiver neighborhoods when tiled.")
    status = _overall(checks) if report["outputs"] else "unsupported"
    if "unsupported" in report:
        evidence["reason"] = report["unsupported"]
    return CertificationReport("static", status, f"{group} source rules in real arithmetic, ideal tables",
                               checks, evidence, assumptions)


def _overall(checks):
    statuses = {item["status"] for item in checks.values()}
    return next(s for s in ("violated", "undetermined", "conditional", "bounded", "certified") if s in statuses)


def _fp64_limits(fields, tolerance, mode):
    from ..models.mp.recipe.precision_report import _fp64_fields

    return {f"fp64_{key}": val for key, val in _tolerances(_fp64_fields(mode, fields), tolerance).items()}


def _sampled(model, data, fields, tolerance, *, group, permutation=False, pairs=64, seed=419, confidence=.95,
             reference=None, change_tolerance=None, autocast_dtype=None, compare_fp64=False, fp64_tolerance=None,
             fp64_mode="model", split_vjp=False):
    from ..models.mp.recipe import measure_precision
    from ..models.mp.recipe.symmetry import GROUPS
    from .controls import fixed_controls

    limits = _tolerances(fields, change_tolerance)
    if limits and reference is None:
        raise ValueError("Prediction changes need a reference model.")
    if split_vjp and "Fa" not in fields:
        raise ValueError("Include Fa when sampling with split_vjp.")
    thresholds = {f"rotation_{key}": val for key, val in tolerance.items()}
    thresholds.update({f"change_{key}": val for key, val in limits.items()})
    thresholds.update(_fp64_limits(fields, fp64_tolerance, fp64_mode))
    evidence = measure_precision(model, data, pairs=pairs, seed=seed, confidence=confidence,
                                 reference=reference, thresholds=thresholds, autocast_dtype=autocast_dtype,
                                 compare_fp64=compare_fp64, fp64_mode=fp64_mode, split_vjp=split_vjp)
    probability = evidence["probability"]
    checks = {k: {**v, **probability["limits"][k]} for k, v in evidence["observed"].items()
              if k.split("_")[-1] in fields}
    scope = "SO(3) pairs on one graph, model units, no worst-case guarantee"
    if group != "SO(3)" or permutation:
        actions = GROUPS[group] + (("permutation",) if permutation else ())
        evidence["controls"] = fixed_controls(model, data, actions, seed=seed, fields=fields,
                                              autocast_dtype=autocast_dtype)
        scope += ". Additional fixed controls have no probability limits."
    return CertificationReport("sampled", "sampled", scope, checks, evidence, [probability["assumption"]])


def _risk(model, data, fields, tolerance, *, reference=None, change_tolerance=None, pairs=None,
          confidence=.95, seed=419, max_probability=.05, frame_sampling="all", fp64_tolerance=None,
          fp64_mode="model"):
    from ..models.mp.recipe import measure_rotation_risk

    thresholds = {"rotation_" + key: value for key, value in tolerance.items()}
    thresholds.update({"change_" + key: value for key, value in _tolerances(fields, change_tolerance).items()})
    thresholds.update(_fp64_limits(fields, fp64_tolerance, fp64_mode))
    evidence = measure_rotation_risk(model, data, thresholds=thresholds, reference=reference, pairs=pairs,
                                     confidence=confidence, seed=seed, max_probability=max_probability,
                                     frame_sampling=frame_sampling, fp64_mode=fp64_mode)
    checks = {k: dict(threshold=v, max=evidence["maxima"][k], exceedances=evidence["exceedances"][k])
              for k, v in thresholds.items()}
    status = "statistical_pass" if evidence["accepted"] else "inconclusive"
    quantity = "mean risk under uniform sampling" if frame_sampling == "uniform" else "joint exceedance probability"
    scope = f"SO(3) {quantity} over {evidence['frames']} fixed graph(s), model units"
    return CertificationReport("risk", status, scope,
                               checks, evidence, [evidence["assumption"]])


def _trace(model, data, fields, control, *, split_vjp=False, fp64_mode="trace"):
    from ..models.mp.recipe.roundoff.control import estimate_roundoff

    if split_vjp and "Fa" not in fields:
        raise ValueError("Include Fa when estimating split_vjp.")
    report = estimate_roundoff(model, data, mode=fp64_mode, split_vjp=split_vjp, control=control)
    device = report["target"]["device"].upper()
    scope = f"One {device} pose, FP32 vs FP64 replay of the recorded forward and coordinate VJP"
    if "input_dtype" in report:
        source = "FP64 geometry and FP32 body" if "geometry_dtype" in report else "FP64 inputs and FP32 weights"
        scope = f"One {device} pose, {source} vs FP64 replay of the forward and coordinate VJP"
    if fp64_mode == "eager_trace":
        scope += ". The total includes the change to eager kernels. The split uses those kernels."
    if report["members"] > 1:
        scope += f". Maximum over {report['members']} ensemble members."
    assumptions = ["An empirical difference in model units. It gives no upper bound against exact arithmetic."]
    if "fixed_choices" in report:
        assumptions.append(report["fixed_choices"]["scope"])
        scope += " " + assumptions[-1]
    return CertificationReport(
        "trace", "estimated", scope,
        {key: report["estimated"][key] for key in fields}, report,
        assumptions,
    )


def _arithmetic(model, data, bits, **options):
    from ..models.mp.recipe import analyze_roundoff
    from ..models.mp.recipe.precision_report import _format

    with _precision(bits):
        device, dtype = _format(model)
        if device.type != "cpu":
            raise ValueError("The roundoff trace needs a CPU model. Use roundoff with compare_device for measurements.")
        inputs = {k: v.to(dtype) if hasattr(v, "dtype") and v.is_floating_point() else v for k, v in data.items()}
        return analyze_roundoff(model, inputs, bits=bits, **options)


def _vjp(model, data, *, bits=320, max_reference_bits=None, elementary_units=None,
         adjoint_transfer=False, adjoint_block_size=None):
    """Bound the executed reverse pass conditional on the saved forward values."""
    report = _arithmetic(model, data, bits, reverse_only=True, max_reference_bits=max_reference_bits,
                         elementary_units=elementary_units, adjoint_transfer=adjoint_transfer,
                         adjoint_block_size=adjoint_block_size)
    observed = report["observed"]["reverse_Fa"]
    check = {"observed": observed}
    saved = report["saved_forward"]
    available = [saved[name]["reverse"] for name in ("propagated", "transfer")
                 if saved.get(name, {}).get("status") == "conditional_on_saved_forward"]
    if available:
        check["conditional"] = {k: min(bound[k] for bound in available) for k in ("max_abs", "frobenius")}
        status = "conditional_on_saved_forward"
    elif "propagated" in saved:
        status = "unknown"
    else:
        status = "observed" if observed["resolved"] else "undetermined"
    return CertificationReport("vjp", status,
                               "One CPU pose, reverse arithmetic only at fixed saved operands, model units",
                               {"reverse_Fa": check}, report, [report["control"]])


def _roundoff(model, data, fields, *, bits=320, elementary_units=None, split_vjp=False,
              adjoint_transfer=False, adjoint_block_size=None,
              joint_block_size=None, max_reference_bits=None, compare_device=None, compare_repeats=None,
              compare_fp64=False, fp64_mode="model"):
    report = _arithmetic(model, data, bits, elementary_units=elementary_units, split_vjp=split_vjp,
                         adjoint_transfer=adjoint_transfer,
                         adjoint_block_size=adjoint_block_size, joint_block_size=joint_block_size,
                         max_reference_bits=max_reference_bits, compare_device=compare_device,
                         compare_repeats=compare_repeats, compare_fp64=compare_fp64, fp64_mode=fp64_mode)
    checks = {field: {"observed": report["observed"][field]} for field in fields}
    propagated = report.get("propagated", {})
    if propagated.get("status") == "conditional":
        for k in fields:
            checks[k]["conditional"] = propagated[k]
    if propagated.get("reason"):
        report["reason"] = propagated["reason"]
    status = propagated.get("status", "observed")
    if status == "observed" and not all(x["observed"]["resolved"] for x in checks.values()):
        status = "undetermined"
    assumptions = [report["control"]]
    if "comparison" in report:
        assumptions.append(report["comparison"]["scope"])
    return CertificationReport("roundoff", status,
                               "One CPU pose vs real ATen trace and executed coordinate VJP, model units",
                               checks, report, assumptions)


def _sensitivity(model, data, fields, *, rotations=4, seed=419, resolution=None):
    import torch

    from ..models.mp.recipe import measure_grid_response
    from ._witness import rotations as generate
    from .binding import reference_model

    if type(rotations) is not int or rotations < 1:
        raise ValueError("Use a positive number of rotations.")
    target, binding = reference_model(model, data)
    poses = torch.stack(list(generate(rotations, seed)))
    result = measure_grid_response(target, data, poses, resolution=resolution)
    checks = {k: {metric: max(item[metric][k] for item in result) for metric in ("observed", "predicted", "residual")}
              for k in fields}
    return CertificationReport("sensitivity", "linearization", "CPU FP64 grid responses at sampled poses, model units",
                               checks, dict(rotations=result, seed=seed, binding=binding),
                               ["First-order diagnostic only. Detached quantities remain frozen."])


def _response(model, data, fields, *, direction=None, step=None, seed=None):
    """Replay the coordinate response at known stop-gradient sites."""
    import torch

    from ..models.mp.recipe import measure_force_response
    from ..models.mp.recipe.precision_report import _fixed_execution
    from .binding import cpu_source
    from .inputs import _real

    if "Fa" not in fields:
        raise ValueError("Response analysis needs the Fa observable.")
    if seed is not None and (direction is not None or step is None):
        raise ValueError("A response seed needs a positive slope step and no explicit direction.")
    if direction is not None:
        direction = _real(direction, "direction")
        if direction.shape != data["Ra"].shape or not 0 < direction.norm() < math.inf:
            raise ValueError("Use a finite nonzero direction with the same shape as Ra.")
        if step is None:
            step = 1.e-5
    if step is not None:
        if type(step) not in (int, float) or not math.isfinite(step) or step <= 0:
            raise ValueError("Use a finite positive slope step.")
        if direction is None:
            seed = 419 if seed is None else seed
            direction = torch.randn(data["Ra"].shape, dtype=torch.double, generator=torch.Generator().manual_seed(seed))
    scope = "One CPU FP64 source pose, omitted force terms on the recorded branch, model units"
    assumptions = ["Empirical first derivative diagnostic. It does not certify conservative forces.",
                   "Replay the finite isolated solver, hold singular interpolation rows fixed, keep the same branch."]
    try:
        target = cpu_source(model)
        with _fixed_execution(models=(target,)) as (digest,):
            evidence = measure_force_response(target, data, direction=direction, step=step, jacobians=False)
    except (ValueError, NotImplementedError) as error:
        return CertificationReport("response", "unsupported", scope, evidence=dict(reason=str(error)),
                                   assumptions=assumptions)
    evidence["reference_sha256"] = digest
    if direction is not None:
        evidence["slope"].update(direction=direction.tolist(), seed=seed)
    checks = {"E": {"value": evidence["energy"]}} if "E" in fields else {}
    checks["Fa"] = dict(gap=evidence["force_gap"], sites=len(evidence["sites"]),
                        held_poles=sum(site.get("held_poles", 0) for site in evidence["sites"]))
    return CertificationReport("response", "diagnostic", scope, checks, evidence, assumptions)


def _tolerances(fields, tolerance):
    if tolerance is None:
        return {}
    if not isinstance(tolerance, dict) or any(
        k not in fields or type(v) not in (float, int) or not math.isfinite(v) or v < 0 for k, v in tolerance.items()
    ):
        raise ValueError("Provide finite nonnegative tolerances keyed by requested observables.")
    return dict(tolerance)


def _graph_metadata(data):
    import torch

    return dict(atoms=len(data["Za"]), edges=len(data["idx_i"]),
                graph_sha256=tensor_digest((k, v) for k, v in data.items() if torch.is_tensor(v)))


def _loaded_tensors_match(model, digest):
    expected = getattr(model, "_certification_tensors_sha256", digest)
    if digest == expected:
        return True
    # Keep the full evaluation digest in the report. Recheck the original
    # weights and buffers separately when the compiler added derived tables.
    from ..models.mp.precision_tables import evaluation_buffers
    from ..models.mp.recipe.cubic import FrozenCubic, _SymmetricCubic

    tables = {f"{name}.{key}" for name, layer in model.named_modules()
              if type(layer) in (FrozenCubic, _SymmetricCubic)
              for key, _ in layer.named_buffers(recurse=False)}
    if not tables:
        return False
    buffers = [(name, t) for name, t in evaluation_buffers(model) if name not in tables]
    return tensor_digest([*model.named_parameters(), *buffers]) == expected


def _metadata(model, data, checked_digest=None):
    import torch

    from ..models.mp.precision_identity import runtime

    meta = dict(architecture=getattr(model, "architecture", None) or type(model).__name__,
                torch=str(torch.__version__), training=model.training,
                test_mode=getattr(model, "test_mode", None), runtime=runtime())
    meta.update(getattr(model, "_certification_source", {}))
    if hasattr(model, "precision_input_dtype"):
        meta["input_dtype"] = str(model.precision_input_dtype)
        if hasattr(model, "_precision_after_geometry"):
            meta.update(geometry_dtype=meta["input_dtype"], graph_after_geometry=str(model._precision_after_geometry.dtype))
    # Ordinary build_model users also have construction provenance. Several
    # presets share the same Core. Keep its name separate from the public
    # preset, even for a module supplied directly by a Python caller.
    if hasattr(model, "_preset_source"):
        meta.update(architecture=model._preset_source[0],
                    block_backend="recipe" if hasattr(model, "block_recipe") else "native",
                    core=type(model).__name__)
    if data is None:
        digest = model_digest(model, parts=meta)
    else:
        digest = (checked_digest or model_digest)(model)
    meta["tensors_sha256"] = digest
    # A live module may have been fine-tuned or loaded with a different
    # state_dict. Its original seed, split IDs and label units no longer apply.
    if not _loaded_tensors_match(model, digest):
        meta.pop("fit", None)
        meta.pop("normalization", None)
        meta.update(weights="caller supplied (changed since loading)", weights_changed=True)
    if data is not None:
        floats = [v for v in (*model.parameters(), *model.buffers()) if v.is_floating_point()]
        meta.update(force_norm="frobenius", units="model",
                    devices=sorted({str(v.device) for v in floats}), dtypes=sorted({str(v.dtype) for v in floats}))
        if isinstance(data, tuple):
            meta["graphs"] = [_graph_metadata(g) for g in data]
        else:
            meta.update(_graph_metadata(data))
    return meta


def _resolve(model, method, checkpoint, ff_id, init_seed, dtype, device, weights, block_backend, test_mode):
    from torch.nn import Module

    if isinstance(model, (str, PathLike, dict)):
        if method == "static" and init_seed is None and checkpoint is None:
            init_seed = 105
        return _load_model(model, checkpoint=checkpoint, ff_id=ff_id, init_seed=init_seed,
                           dtype=dtype, device=device or "cpu", weights=weights, block_backend=block_backend,
                           test_mode=test_mode)
    if not isinstance(model, Module):
        raise ValueError("Use a built model, preset name, YAML path or definition mapping.")
    if (checkpoint is not None or init_seed is not None or ff_id != "FF01" or block_backend is not None
            or dtype is not None or device is not None or weights != "inference" or test_mode is not False):
        raise ValueError("Choose weights, backend, dtype, device, ff_id and test_mode when loading a preset or file.")
    return model


def certify(model, data=None, *, method="static", symmetry="SO(3)", observables=...,
            tolerance=None, checkpoint=None, ff_id="FF01", init_seed=None, dtype=None, device=None,
            weights="inference", block_backend=None, test_mode=False, **options):
    """Check a built model, preset name, or Modelhub or recipe definition (path or mapping).

    Static checks inspect the current mode. Numerical methods require eval
    mode and a single graph. The risk method also accepts a list or tuple
    of graphs for a single joint event. Use certify_frames for one report
    per frame. For a preset or file provide a checkpoint or an explicit
    init_seed and optional torch dtype, device, weights, block_backend and
    test_mode (True for the predict command). A tolerance maps E
    and/or Fa to absolute thresholds in model output units. A rigorous
    report without a threshold provides bounds without a pass decision.
    Observables default to E and Fa, except for vjp which only accepts Fa.

    Sampled, risk and trace accept declared per-atom and per-graph embedding
    scalars. Coordinate derivatives hold these external inputs fixed.

    Additional options depend on the method. Static checks accept
    assume_spherical_activation, permutation, gradient_consistency and
    verify_rewrites. For optional local bounds on stored operators, pass
    bound_spherical_products, spherical_radius or frame_min_length. These
    leave the ideal source verdict unchanged. Sampled checks accept pairs, seed, confidence, reference,
    change_tolerance, autocast_dtype, compare_fp64 and permutation. Extra group actions
    in sampled mode are separate fixed controls without probability limits.
    Risk tests accept pairs, seed, confidence, reference, change_tolerance,
    max_probability and frame_sampling ("all" or "uniform"). Both sampled
    and risk accept fp64_tolerance for an extra comparison on the candidate's
    stored tensors and inputs. Use fp64_mode="trace" with sampled, risk
    or roundoff for a promoted ATen replay with the original scalar
    precision. For trace, sampled and risk, "eager_trace" requests eager kernels
    and math SDPA only on the control path. In both trace modes,
    forward_Fa and reverse_Fa limits or split_vjp in sampled mode add
    comparisons at the summed energy seed. Use dispatch_E and dispatch_Fa
    to limit effects of the additional dispatch change with eager_trace.
    Response accepts direction, step and seed.
    Sensitivity accepts rotations, seed and resolution. Rigorous checks
    accept bits, witness, search_rotations and max_response. Set witness_only
    to verify a pair without pursuing an all-rotation upper bound. This can
    establish a violation and cannot establish compliance. Trace estimates
    FP32 gaps on CPU or CUDA with optional split_vjp. Its default fp64_mode
    is "trace". The eager variant measures the dispatch change separately.
    Shallow ensembles use the maximum member norm. Vjp isolates CPU
    reverse arithmetic at the measured saved operands and reports
    reverse_Fa. It accepts bits, max_reference_bits, elementary_units,
    adjoint_transfer and adjoint_block_size. Roundoff accepts
    bits, max_reference_bits, elementary_units, split_vjp, adjoint_transfer, adjoint_block_size,
    joint_block_size, compare_fp64, compare_device and compare_repeats. See the certification guide for
    assumptions and supported source programs.
    """
    _validate_options(method, options)
    loading = dict(checkpoint=checkpoint, ff_id=ff_id, init_seed=init_seed, dtype=dtype, device=device,
                   weights=weights, block_backend=block_backend, test_mode=test_mode)
    return _evaluate(model, data, method, None, loading=loading, symmetry=symmetry, observables=observables,
                     tolerance=tolerance, **options)


def _evaluate(model, data, method, control, /, *, loading=None, checked_digest=None, symmetry="SO(3)", observables=...,
              tolerance=None, **options):
    """Validate the request before reading a checkpoint or running a loaded model."""
    import torch

    from ..models.mp.recipe.symmetry import GROUPS

    if not isinstance(symmetry, str) or symmetry not in GROUPS:
        raise ValueError(f"Use a symmetry in {tuple(GROUPS)}.")
    if method not in ("static", "sampled") and symmetry != "SO(3)":
        raise ValueError("Only static and sampled checks support actions beyond SO(3).")
    if observables is ...:
        observables = ("Fa",) if method == "vjp" else ("E", "Fa")
    try:
        fields = (observables,) if isinstance(observables, str) else tuple(observables)
    except TypeError:
        raise ValueError("Select E, Fa or both.") from None
    supported = ("E", "Fa", "stress") if method == "static" else ("E", "Fa")
    if not fields or any(k not in supported for k in fields) or len(set(fields)) != len(fields):
        raise ValueError("Select distinct observables from " + ", ".join(supported) + ".")
    if method == "vjp" and fields != ("Fa",):
        raise ValueError("The vjp method evaluates only reverse arithmetic for Fa.")
    limits = _tolerances(fields, tolerance)
    if limits and method not in ("sampled", "risk", "rigorous"):
        raise ValueError("Only sampled, risk and rigorous methods accept a rotation tolerance.")
    if method == "static" and data is not None:
        raise ValueError("Static checks do not consume a frame. Choose a numerical method to evaluate data.")
    if loading is not None:
        model = _resolve(model, method, **loading)
    if method == "static":
        meta = _metadata(model, None)
        report = _static(model, fields, symmetry, **options)
    else:
        if any(m.training for m in model.modules()) or torch.is_inference_mode_enabled():
            raise ValueError("Use model.eval() outside inference_mode for numerical checks.")
        scalars = embedding_inputs(model)
        if scalars and method not in ("sampled", "risk", "trace"):
            raise ValueError("Use sampled, risk or trace for fixed scalar embedding inputs.")
        if method == "risk" and isinstance(data, (list, tuple)):
            data = tuple(_embedding_graph(g, scalars, index=i) for i, g in enumerate(data))
        else:
            data = _embedding_graph(data, scalars)
        meta = _metadata(model, data, checked_digest)
        with torch.enable_grad():
            if method == "sampled":
                report = _sampled(model, data, fields, limits, group=symmetry, **options)
            elif method == "risk":
                report = _risk(model, data, fields, limits, **options)
            elif method == "roundoff":
                report = _roundoff(model, data, fields, **options)
            elif method == "vjp":
                report = _vjp(model, data, **options)
            elif method == "trace":
                report = _trace(model, data, fields, control, **options)
            elif method == "sensitivity":
                report = _sensitivity(model, data, fields, **options)
            elif method == "response":
                report = _response(model, data, fields, **options)
            else:
                from .orbit import rigorous
                report = rigorous(model, data, fields, limits, **options)
        if scalars:
            meta["embedding_inputs"] = scalars
            report.scope = report.scope.rstrip(".") + "." + _fixed_scope(scalars)
        if options.get("reference") is not None:
            ref = options["reference"]
            meta["reference_sha256"] = model_digest(ref)
    report.metadata.update(meta)
    return report
