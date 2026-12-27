"""Separate pointwise arithmetic, random-rotation risk and device observations."""

from collections.abc import Mapping
from contextlib import contextmanager
import math
import random

import numpy as np
import torch

from ....certification._dyadic import DISTANCE_RULE, distance_upper
from ..precision_identity import numerical_target
from ..precision_tables import _control_double, _widen
from .roundoff import analyze_roundoff


MIXED_CAST_RULE = "preserve_fp64_operands"


def _mixed_input_policy(model):
    """Identify explicit mixed input regions for both trace interpreters."""
    marker = getattr(model, "_precision_after_geometry", None)
    if marker is not None:
        return "fp32_fp64_geometry" if marker.dtype == torch.float32 else None
    if getattr(model, "precision_input_dtype", None) == torch.float64 and any(
            t.dtype == torch.float32 for t in (*model.parameters(), *model.buffers())):
        return "fp32_fp64_inputs"
    return None


def _parameter_format(model):
    if any(m.training for m in model.modules()):
        raise ValueError("Use evaluation mode for a precision report.")
    tensors = [t for t in (*model.parameters(), *model.buffers()) if t.is_floating_point()]
    if not tensors or tensors[0].device.type not in ("cuda", "cpu"):
        raise ValueError("Expected a CPU or CUDA model with floating-point parameters or buffers.")
    # An isolated FP64 scalar (e.g. the SpookyNet radial scale) can
    # precede the FP32 projections that consume input features.
    primary = next((p for p in model.parameters() if p.is_floating_point() and p.ndim >= 2), tensors[0])
    # A mixed policy can have a learned lift before the FP32 network.
    primary = getattr(model, "_precision_after_geometry", primary)
    device, dtype = primary.device, primary.dtype
    if dtype not in (torch.float32, torch.float64) or torch.is_autocast_enabled(device.type):
        raise ValueError("Use FP32 or FP64 parameters outside autocast.")
    return device, dtype


def _format(model):
    """Device and dtype for floating graph inputs, including mixed policies."""
    device, dtype = _parameter_format(model)
    return device, getattr(model, "precision_input_dtype", dtype)


def _dtypes(model, fmt):
    if hasattr(model, "precision_input_dtype"):
        policy = dict(dtype=str(_parameter_format(model)[1]), input_dtype=str(fmt[1]))
        if hasattr(model, "_precision_after_geometry"):
            policy.update(geometry_dtype=str(fmt[1]), graph_after_geometry=str(model._precision_after_geometry.dtype))
        return policy
    return dict(dtype=str(fmt[1]))


def _prepare(data, device, dtype, q):
    prepared = {}
    for k, x in data.items():
        if torch.is_tensor(x):
            if q is not None and k in ("Ra", "offsets", "cell"):
                x = x.detach().cpu().double() @ q
            prepared[k] = x.to(device=device, dtype=dtype if x.is_floating_point() else x.dtype)
        else:
            prepared[k] = x
    prepared["Ra"] = prepared["Ra"].detach().clone().requires_grad_()
    return prepared


def _run(model, data, fmt, q, autocast_dtype=None):
    return _evaluate(model, _prepare(data, *fmt, q), q, autocast_dtype)


def _evaluate(model, args, q, autocast_dtype=None, *, require_double=False):
    positions = args["Ra"].shape
    with torch.autocast(args["Ra"].device.type, dtype=autocast_dtype, enabled=autocast_dtype is not None):
        out = model(args)
    return _aligned(out, positions, q, require_double=require_double)


class NonfinitePrediction(ValueError):
    """A nonfinite model output on an otherwise accepted graph."""

    def __init__(self, field, values):
        bad = ~torch.isfinite(values)
        # Coordinates refer to the raw output on the evaluated pose, before
        # pulling back a permutation or a rotation.
        index = int(bad.flatten().byte().argmax())
        self.witness = dict(field=field, index=index, shape=list(values.shape), count=int(bad.sum()),
                            value=str(float(values.flatten()[index])), action="identity")
        super().__init__(f"Non-finite {field} prediction at flat index {index}.")


def _energy_forces(out, positions, counts=None):
    """Reject missing or partial outputs before tracing or computing error norms."""
    from ..ops.scatter import batch_size_from_counts

    if not isinstance(out, Mapping) or not all(torch.is_tensor(out.get(k)) for k in ("E", "Fa")):
        raise ValueError("Expected E and Fa tensor outputs.")
    e, f = out["E"], out["Fa"]
    structures = batch_size_from_counts(counts)
    if structures is None:
        structures = 1
    single = f.shape == positions and (e.shape in ((structures,), (structures, 1))
                                       or (structures == 1 and e.ndim == 0))
    ensemble = (e.ndim == 2 and e.shape[0] == structures and e.shape[1]
                and f.shape == (*positions, e.shape[1]))
    if not structures or not f.numel() or not (single or ensemble):
        raise ValueError("Expected one molecular energy and one force vector per atom per member.")
    return e, f


def _aligned(out, positions, q, *, require_double=False):
    e, f = _energy_forces(out, positions)
    if require_double and any(t.dtype != torch.float64 for t in (e, f)):
        raise ValueError("The promoted control must produce FP64 energies and forces.")
    e, f = (t.detach().cpu().double() for t in (e, f))
    if f.shape == positions:
        e, f = e.reshape(1), f.unsqueeze(0)
    else:
        # Pull the trailing ensemble dimension to the front before computing norms.
        e, f = e[0], f.movedim(-1, 0)
    if not torch.isfinite(e).all():
        raise NonfinitePrediction("E", e)
    if not torch.isfinite(f).all():
        raise NonfinitePrediction("Fa", f)
    return e, f if q is None else f @ q.T


def _promoted(model):
    """Promote the stored model without improving any quadrature tables."""
    control, restored, lookups = _control_double(model)
    if _format(control) != (_format(model)[0], torch.float64):
        raise ValueError("Cannot promote this candidate on the original device.")
    info = dict(mode="model", restored=restored, fixed_lookups=lookups,
                inputs="promoted after candidate input conversion",
                parameters="stored candidate values", dtype="torch.float64",
                scope="Measured difference from a promoted execution. No bound against exact arithmetic.")
    return control, info


def _control(model, graphs, enabled, mode, autocast_dtype=None, *, split_vjp=False):
    _fp64_mode(mode, enabled)
    if split_vjp and mode == "model":
        raise ValueError("For split_vjp use fp64_mode='trace' or 'eager_trace'.")
    if not enabled:
        return None, None
    if mode == "model":
        return _promoted(model)
    if autocast_dtype is not None:
        raise ValueError("FP64 trace control requires execution outside autocast.")
    from .roundoff.control import TraceControl

    control = TraceControl(model, graphs, _format(model), mode=mode, split_vjp=split_vjp)
    return control, control.info


def _fp64_mode(mode, enabled):
    if mode not in ("model", "trace", "eager_trace"):
        raise ValueError("Use fp64_mode='model', 'trace' or 'eager_trace'.")
    if not enabled and mode != "model":
        raise ValueError("Select an FP64 comparison or fp64_tolerance to use a trace fp64_mode.")


def _fp64_fields(mode, fields=("E", "Fa"), *, split_vjp=True):
    out = list(fields)
    if mode == "eager_trace":
        out.extend("dispatch_"+k for k in fields)
    if split_vjp and mode in ("trace", "eager_trace") and "Fa" in fields:
        out.extend(("forward_Fa", "reverse_Fa"))
    return tuple(out)


def _needs_split(thresholds):
    return bool(thresholds.keys() & {"fp64_forward_Fa", "fp64_reverse_Fa"})


def _promoted_inputs(inputs, *, widen=True):
    from copy import deepcopy

    high = {k: (_widen(t.detach()) if widen else t.detach()).clone() if torch.is_tensor(t) else deepcopy(t)
            for k, t in inputs.items()}
    high["Ra"].requires_grad_()
    return high


def _first_pose(model, data, fmt, q, promoted, autocast_dtype=None):
    """Evaluate once, optionally comparing with the same stored inputs in FP64."""
    if promoted is None:
        e, f = _run(model, data, fmt, q, autocast_dtype)
        return e, f, {}
    from .roundoff.control import TraceControl

    inputs = _prepare(data, *fmt, q)
    frozen = None
    gaps = {}
    if isinstance(promoted, TraceControl):
        shape = inputs["Ra"].shape
        candidate, low, high, frozen, _ = promoted.evaluate(data, inputs)
        e, f = _aligned(candidate, shape, q)
        if promoted.mode == "eager_trace":
            el, fl = _aligned(low, shape, q)
            maxima = promoted.info["eager_path_max"]
            for key, gap in zip(("E", "Fa"), _distance(e, f, el, fl), strict=True):
                maxima[key] = max(maxima[key], gap)
                gaps["fp64_dispatch_"+key] = gap
        else:
            el, fl = e, f
        eh, fh = _aligned(high, shape, q, require_double=True)
        if frozen is not None:
            es, fs = _aligned(frozen, shape, q, require_double=True)
            gaps["fp64_forward_Fa"] = _distance(es, fs, eh, fh)[1]
            gaps["fp64_reverse_Fa"] = _distance(el, fl, es, fs)[1]
    else:
        high = _promoted_inputs(inputs)
        e, f = _evaluate(model, inputs, q, autocast_dtype)
        eh, fh = _evaluate(promoted, high, q, require_double=True)
    energy, forces = _distance(e, f, eh, fh)
    return e, f, dict(fp64_E=energy, fp64_Fa=forces, **gaps)


def _member_rows(x):
    rows = x.reshape(len(x), -1)
    return rows.numpy(force=True) if rows.shape[1] > 64 else rows.tolist()


def _worst_member(x, y):
    """First member attaining the maximum outward-rounded Euclidean distance."""
    if x.shape != y.shape:
        raise ValueError("Expected matching numbers of energy and force members.")
    rows = zip(_member_rows(x), _member_rows(y), strict=True)
    gaps = (distance_upper(u, v) for u, v in rows)
    return max(enumerate(gaps), key=lambda pair: pair[1])


def _distance(e, f, other_e, other_f):
    """Worst-member gaps rounded upward only after the exact squared sum."""
    return _worst_member(e, other_e)[1], _worst_member(f, other_f)[1]


def _check_seed(seed):
    # The CPU generator used for rotations can replay exactly the same
    # stream for seeds separated by 2**32. Avoid aliasing validation trials.
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Use a nonnegative 32-bit seed.")


def _haar(generator):
    q, r = torch.linalg.qr(torch.randn((3, 3), generator=generator, dtype=torch.double))
    q *= r.diagonal().sign()
    q[:, -1] *= q.det().sign()
    return q


def _tail(count, n, alpha):
    """One-sided exact binomial confidence limit, with endpoint cases."""
    if count == n:
        return 1.
    if count == 0:
        return -math.expm1(math.log(alpha)/n)
    from scipy.special import betainccinv

    return float(betainccinv(count+1, n-count, alpha))


def _summary(samples, thresholds, confidence):
    # One order-statistic statement per output plus one binomial statement
    # for each predeclared threshold. No independence across outputs needed.
    claims = len(samples) + len(thresholds)
    alpha = (1-confidence)/claims
    observed, limits = {}, {}
    for name, values in samples.items():
        a = torch.tensor(values, dtype=torch.double)
        if not torch.isfinite(a).all():
            raise ValueError("Non-finite difference in precision report.")
        n = a.numel()
        observed[name] = dict(max=float(a.max()), median=float(a.quantile(.5)), p95=float(a.quantile(.95)),
                              max_pair=int(a.argmax()))
        limits[name] = dict(probability_above_sample_max_upper=_tail(0, n, alpha))
        if name in thresholds:
            threshold = float(thresholds[name])
            k = int((a > threshold).sum())
            observed[name].update(threshold=threshold, exceedances=k)
            limits[name].update(threshold=threshold, exceedance_probability_upper=_tail(k, n, alpha))
    return observed, dict(confidence=confidence, simultaneous_claims=claims, limits=limits,
                          method="order_statistic_and_one_sided_clopper_pearson_bonferroni",
                          assumption="Independent Haar pairs with a fixed input, device policy and model. "
                                     "Choose thresholds before sampling. No random rounding assumption.")


def _arithmetic(model, data, fmt, autocast_dtype, units):
    scope = "identity_pose_vs_real_trace_with_stored_inputs"
    if units is None:
        return dict(status="not_requested", scope=scope)
    if fmt[0].type != "cpu" or autocast_dtype is not None:
        return dict(status="unknown", scope=scope, reason="No device or autocast rounding contract.")
    try:
        identity = torch.eye(3, dtype=torch.double)
        result = analyze_roundoff(model, _prepare(data, *fmt, identity), elementary_units=units)
    except ModuleNotFoundError as error:
        if error.name != "flint":
            raise
        return dict(status="unknown", scope=scope, reason="Install python-flint for CPU arithmetic bounds.")
    except ValueError as error:
        return dict(status="unknown", scope=scope, reason=str(error).splitlines()[0])
    return dict(scope=scope, assumptions=result["arithmetic"], at_identity=result["observed"],
                **result["propagated"])


def _validate_graph(data):
    if (not torch.is_grad_enabled() or torch.is_inference_mode_enabled() or torch.compiler.is_compiling()
            or not set(data) <= {"Ra", "Za", "offsets", "idx_i", "idx_j", "batch_seg", "N", "Q", "S",
                                 "hoh_o_mask", "Q_init_a", "S_init_a", "cluster_ids"}
            or not torch.is_tensor(data.get("Ra")) or data["Ra"].ndim != 2 or data["Ra"].shape[1] != 3
            or not data["Ra"].is_floating_point() or not data["Ra"].numel()
            or any(k in data and (not torch.is_tensor(data[k]) or data[k].shape != (len(data["Ra"]),))
                   for k in ("Q_init_a", "S_init_a", "cluster_ids"))
            or ("cluster_ids" in data and (data["cluster_ids"].dtype not in (torch.int32, torch.int64)
                                           or (data["cluster_ids"] < 0).any()))
            or any(k in data and torch.as_tensor(data[k]).numel() != 1 for k in ("Q", "S"))
            or ("N" in data and list(data["N"]) != [len(data["Ra"])])
            or ("batch_seg" in data and data["batch_seg"].any())):
        raise ValueError("Expected one fixed graph with gradients enabled and no unhandled geometry.")


class MutableExecution(ValueError):
    """A stochastic or stateful evaluation cannot serve as a fixed control."""


@contextmanager
def _fixed_execution(*formats, models=()):
    from ....certification.inputs import model_digest

    devices = {f[0].index for f in formats if f and f[0].type == "cuda"}
    with torch.random.fork_rng(devices=sorted(devices)):
        cpu = torch.get_rng_state()
        states = {d: torch.cuda.get_rng_state(d) for d in devices}
        py, numpy = random.getstate(), np.random.get_state(legacy=False)
        try:
            fingerprints = [(m, model_digest(m)) for m in models if isinstance(m, torch.nn.Module)]
            yield tuple(digest for _, digest in fingerprints)
            if any(model_digest(m) != digest for m, digest in fingerprints):
                raise MutableExecution("Model tensors changed during a fixed execution.")
            try:
                np.testing.assert_equal(numpy, np.random.get_state(legacy=False))
            except AssertionError:
                raise MutableExecution("The evaluated program consumes NumPy random numbers.") from None
            if (py != random.getstate() or not torch.equal(cpu, torch.get_rng_state())
                    or any(not torch.equal(state, torch.cuda.get_rng_state(d)) for d, state in states.items())):
                raise MutableExecution("The evaluated program consumes random numbers.")
        finally:
            random.setstate(py)
            np.random.set_state(numpy)


def _pair(model, data, fmt, q1, q2, reference, ref, autocast_dtype=None, *, promoted=None, rotation=True):
    e, f, result = _first_pose(model, data, fmt, q1, promoted, autocast_dtype)
    if rotation:
        e2, f2 = _run(model, data, fmt, q2, autocast_dtype)
        energy, forces = _distance(e, f, e2, f2)
        result.update(rotation_E=energy, rotation_Fa=forces)
    if ref:
        er, fr = _run(reference, data, ref, q1)
        energy, forces = _distance(e, f, er, fr)
        result.update(change_E=energy, change_Fa=forces)
    if not all(map(math.isfinite, result.values())):
        raise ValueError("Non-finite difference in precision report.")
    return result, e.numel()


def measure_precision(model, data, *, reference=None, pairs=64, seed=419, confidence=.95,
                      thresholds=None, autocast_dtype=None, elementary_units=None, compare_fp64=False,
                      fp64_mode="model", split_vjp=False):
    """Evaluate a single fixed nonperiodic graph or a graph with explicit offsets.

    The candidate's energy and pulled-back forces are compared across
    independent pairs of rotations. With a reference, also measure changes
    at the first orientation of each pair. Threshold keys are rotation_E,
    rotation_Fa and, with a reference, change_E and change_Fa. Use the
    output units of the model. For a shallow ensemble use the maximum
    across members separately for each metric. Autocast applies only
    to the candidate. Set compare_fp64 or supply fp64_E or fp64_Fa
    thresholds to compare the first pose with a promoted execution on
    the candidate's own stored parameters, tables and rounded inputs.
    With fp64_mode="trace", lift the executed ATen operators and retain
    the original precision of literals. This requires a repeatable replay.
    With "eager_trace", use eager kernels and math SDPA only in the control.
    The total gap includes changes in dispatch. The fp64_dispatch_E and
    fp64_dispatch_Fa gaps isolate those changes before promotion.
    With either trace mode, split_vjp or a forward or reverse limit also
    compares with a replay widened only from the reverse seed. Use
    fp64_forward_Fa and fp64_reverse_Fa to test the saved-operand and
    reverse arithmetic effects separately within the control path.

    A positive elementary_units requests a separate conditional CPU rounding
    bound at the original pose. It does not cover the whole rotation orbit.
    The statistical confidence applies to this report, for a fixed sample
    size and thresholds chosen independently of these samples.
    """
    _check_seed(seed)
    if (type(pairs) is not int or pairs < 1 or type(confidence) not in (float, int) or not 0 < confidence < 1
            or (elementary_units is not None and (type(elementary_units) is not int or elementary_units < 1))):
        raise ValueError("Check the sample count, seed, confidence and elementary error budget.")
    _validate_graph(data)
    fmt = _format(model)
    ref = _format(reference) if reference is not None else None
    if autocast_dtype is not None and (fmt[1] != torch.float32 or autocast_dtype not in (
            torch.float16, torch.bfloat16)):
        raise ValueError("Use FP32 parameters with FP16 or BF16 autocast.")
    samples = {"rotation_E": [], "rotation_Fa": []}
    if ref:
        samples.update(change_E=[], change_Fa=[])
    thresholds = dict(thresholds or {})
    if type(compare_fp64) is not bool or type(split_vjp) is not bool:
        raise ValueError("compare_fp64 and split_vjp must be booleans.")
    split_vjp = split_vjp or _needs_split(thresholds)
    metrics = ["fp64_"+k for k in _fp64_fields(fp64_mode, split_vjp=split_vjp)]
    if compare_fp64 or split_vjp or thresholds.keys() & metrics:
        compare_fp64 = True
        samples.update((k, []) for k in metrics)
    if any(k not in samples or type(v) not in (int, float) or not math.isfinite(v) or v < 0
           for k, v in thresholds.items()):
        raise ValueError("Use known metrics with finite nonnegative thresholds.")

    rng = torch.Generator().manual_seed(seed)
    promoted, control = _control(model, (data,), compare_fp64, fp64_mode, autocast_dtype, split_vjp=split_vjp)
    members = None
    with _fixed_execution(fmt, ref, models=(model, reference, promoted)):
        for _ in range(pairs):
            values, size = _pair(model, data, fmt, _haar(rng), _haar(rng), reference, ref, autocast_dtype,
                                 promoted=promoted)
            if members is not None and size != members:
                raise ValueError("The number of ensemble members changed between samples.")
            members = size
            for key, value in values.items():
                samples[key].append(value)
    observed, probability = _summary(samples, thresholds, confidence)
    arithmetic = (_arithmetic(model, data, fmt, autocast_dtype, elementary_units)
                  if members == 1 or elementary_units is None else
                  dict(status="unknown", scope="single_member_only", reason="Ensemble arithmetic is unsupported."))
    return dict(pairs=pairs, seed=seed, atoms=len(data["Ra"]), force_norm="frobenius", distance_rule=DISTANCE_RULE,
                members=members, member_reduction="maximum_per_metric",
                candidate=dict(**numerical_target(fmt[0]), **_dtypes(model, fmt),
                               autocast_dtype=str(autocast_dtype) if autocast_dtype else None),
                reference=dict(**numerical_target(ref[0]), **_dtypes(reference, ref)) if ref else None,
                roundoff=arithmetic, fp64_control=control,
                probability=probability, observed=observed)


def format_precision_report(report):
    """Render the three claims without conflating a sampled maximum with a bound."""
    def label(policy):
        inputs = f"with {policy['input_dtype']} inputs" if "input_dtype" in policy else ""
        return " ".join(s for s in (policy.get("accelerator", policy["device"]), policy["dtype"],
                                    policy.get("autocast_dtype"), inputs) if s)

    lines = [f"Execution on {label(report['candidate'])} with {report['atoms']} atoms in model units"]
    if report.get("members", 1) > 1:
        lines.append(f"Maximum per metric over {report['members']} ensemble members.")
    if report["reference"] is not None:
        lines.append(f"Prediction changes use {label(report['reference'])} as reference.")
    if report.get("fp64_control"):
        lines.append(report["fp64_control"]["scope"])
    arithmetic = report["roundoff"]
    lines.append(f"Rounding bound at the original pose  {arithmetic['status']}")
    if arithmetic["status"] == "conditional":
        units = arithmetic["assumptions"]["elementary_units"]
        lines.append(f"  CPU model with {units} elementary units, E <= {arithmetic['E']['frobenius']}, "
                     f"Fa <= {arithmetic['Fa']['frobenius']}")
    if "reason" in arithmetic:
        lines.append(f"  {arithmetic['reason']}")
    n = report["pairs"]
    lines.append(f"Device measurements over {n} rotation pairs, seed {report['seed']}")
    for key, row in report["observed"].items():
        line = f"  {key}  median {row['median']:.6g}  p95 {row['p95']:.6g}  max {row['max']:.6g}"
        if "threshold" in row:
            line += f"  above {row['threshold']:.6g} in {row['exceedances']}/{n}"
        lines.append(line)
    risk = report["probability"]
    lines.append(f"One-sided probability limits at {risk['confidence']:.3%} simultaneous confidence")
    lines.append(f"  {risk['assumption']}")
    for key, row in risk["limits"].items():
        line = f"  {key}  above sampled max {row['probability_above_sample_max_upper']:.5%}"
        if "threshold" in row:
            line += f"  above {row['threshold']:.6g}  {row['exceedance_probability_upper']:.5%}"
        lines.append(line)
    return "\n".join(lines)
