"""Explicit, offline whole-step calibration of guarded layer rewrites."""

from __future__ import annotations

import copy
import math
import weakref
from time import perf_counter

import torch

from ..layers.gradient import energy_force_outputs
from .fusion import compile_layers
from .nn.guards import FrozenState, check_parameter_hooks, has_hooks, rebind_frozen_state
from .precision_tables import _control_double
from .stress import _stress as _stress, _stress_output, _validate_stress_batch
from .fusion_cost import (
    DEFAULT_MAX_VARIANTS, FORMAT, MAX_ADJUSTED_TAIL, FusionPolicy, _loss_tail, estimate,
    force_mode_overrides, trace_fusions,
)


def _copy_model(model, *, parameters=None):
    # Scripted functions (e.g. e3nn's spherical harmonics) are stateless,
    # like Python functions, but reject pickling. Only an explicitly
    # shared frozen replay supplies replacement parameter slots. All
    # calibration, training and reference copies remain isolated.
    memo, plans = {}, []
    for layer in model.modules():
        for key, value in vars(layer).items():
            if isinstance(value, torch.jit.ScriptFunction):
                memo[id(value)] = value
            elif type(value) is FrozenState:
                plans.append((layer, key, value))
    if parameters is not None:
        memo.update(parameters)
    replica = copy.deepcopy(model, memo)
    if plans:
        rebind_frozen_state(model, replica, plans, memo, parameters)
    return replica


def _snapshot(model, out, *, extra_outputs=()):
    """Own both outputs and gradients even when execution reuses CPU storage."""
    outputs = {
        k: out[k].detach().to(device="cpu", copy=True)
        for k in ("E", "Fa", "M2", "E_ele_a", "E_disp_a", "E_pol_a", "drude_offset", "stress",
                  "_training_loss", *extra_outputs)
        if torch.is_tensor(out.get(k))
    }
    gradients = {k: p.grad.detach().to(device="cpu", copy=True) for k, p in model.named_parameters()
                 if p.grad is not None}
    return outputs, gradients


def _step_fields(batch, stress, *, promote=False):
    fields = {k: (v.detach().clone() if torch.is_tensor(v) else copy.deepcopy(v)) for k, v in batch.items()}
    if promote:
        fields = {
            k: v.double() if torch.is_tensor(v) and v.is_floating_point() else v for k, v in fields.items()
        }
    fields["Ra"].requires_grad_()
    if stress:
        fields["cell"].requires_grad_()
        if fields.get("offsets") is not None:
            fields["offsets"].requires_grad_()
    return fields


LOSS_FIELDS = ("E", "E_per_atom", "Fa", "stress")


def loss_label(term):
    """Both energy objectives compare one total-energy label per structure."""
    return "E" if term == "E_per_atom" else term


def _check_probe_model(model, training, loss_terms=None, *, reset_mode=False):
    """Reject known cases where a private measurement would run a different program."""
    if training and getattr(model, "test_mode", False) is True:
        raise ValueError("For training, omit --test-mode or load the model with test_mode=False.")
    if (training and model.training and (loss_terms is None or "Fa" in loss_terms or "stress" in loss_terms)
            and any(writes for _, writes in force_mode_overrides(model))):
        raise ValueError("An active ForceLayer in eval mode detaches the force contribution to the loss. "
                         "Call model.train() or select only an energy loss.")
    if training:
        check_parameter_hooks(model.parameters())
    for name, layer in model.named_modules():
        site = name or "<model>"
        if reset_mode and training and layer.training != model.training:
            raise ValueError(f"Training measurement resets mixed train/eval modes at {site}. "
                             "Use a uniform mode or encode the fixed behavior in the layer.")
        # Copied callbacks and weak references can still write the caller's
        # gradients or running statistics. Normal registered aliases are safe.
        if has_hooks(layer):
            raise ValueError(f"Remove module hooks before measuring a copy ({site}).")
        if any(type(v) in weakref.ProxyTypes or isinstance(v, weakref.ReferenceType)
               and isinstance(v(), (torch.nn.Module, torch.Tensor)) for v in vars(layer).values()):
            raise ValueError(f"Register shared modules or parameters directly instead of a weak reference at {site}.")


def _loss_weights(weights, training, stress):
    if weights is None:
        return
    if not training:
        raise ValueError("A supervised loss requires train mode.")
    fields = LOSS_FIELDS if stress else LOSS_FIELDS[:-1]
    weights = dict(weights)
    if not weights or any(k not in fields or type(w) not in (int, float) or not 0 < w < math.inf
                          for k, w in weights.items()):
        raise ValueError("Use positive finite loss weights for E, E_per_atom, Fa or enabled stress.")
    return {k: float(weights[k]) for k in fields if k in weights}


def _atom_counts(batch, energy):
    """Validate once before timing. A packed residual has one divisor per structure."""
    total, structures = len(batch["Ra"]), energy.numel()
    seg = batch.get("batch_seg")
    counts = batch.get("N")
    if counts is None:
        if structures != 1:
            raise ValueError("Supply N for each structure of a packed E_per_atom loss.")
        counts = [total]
    if isinstance(counts, (tuple, list)) and any(isinstance(n, bool) for n in counts):
        raise ValueError("E_per_atom requires integer counts, not flags.")
    counts = torch.as_tensor(counts, device="cpu")
    if (counts.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8)
            or counts.ndim > 1 or not structures or counts.numel() != structures):
        raise ValueError("E_per_atom requires one integer N per energy.")
    # Compare with the batch total in a wide integer type even when N is stored in bytes.
    n = counts.long().reshape(-1)
    if (n <= 0).any() or (n > total).any() or n.sum().item() != total:
        raise ValueError("E_per_atom requires positive counts with sum(N) matching Ra.")
    if seg is None and structures > 1:
        # A length vector supplies divisors but does not route the readout.
        raise ValueError("A packed E_per_atom loss requires batch_seg membership.")
    if seg is not None:
        ids = torch.as_tensor(seg, device="cpu")
        if (ids.dtype not in (torch.int32, torch.int64) or ids.shape != (total,)
                or (ids < 0).any() or (ids >= structures).any()
                or not torch.equal(torch.bincount(ids, minlength=structures), n)):
            raise ValueError("N must match the batch_seg counts for E_per_atom.")
    return n.to(energy)


def _targets(terms, device, dtype, batch):
    """Transfer model-unit labels and any structure sizes outside the measured step."""
    if terms is None:
        return

    data = []
    for key, weight, y in terms:
        # A positive CLI or Python number can round to zero at execution,
        # silently removing its entire derivative from the comparison.
        factor = torch.tensor(weight, dtype=dtype, device="cpu")
        if not 0 < factor.item() < math.inf:
            raise ValueError("Loss weights must stay positive and finite at the execution precision.")
        # The backward of weight * mean(error**2) divides before multiplying
        # by the residual. A representable weight can vanish at that step.
        if not y.numel() or not (factor / y.numel()).item():
            raise ValueError("The mean loss needs a nonempty target and a representable weight per entry.")
        y = y.detach().to(device=device, dtype=dtype)
        if not torch.isfinite(y).all():
            raise ValueError("Training labels must be finite at the execution precision.")
        data.append((key, weight, (y, _atom_counts(batch, y)) if key == "E_per_atom" else y))
    return data


def _split_labels(batch, weights):
    """Keep labels out of the network and round from source independently for each precision."""
    # The layer pipeline also returns unchanged input fields. A label must
    # never stand in for a missing prediction, even with zero targets.
    inputs = {k: v for k, v in batch.items() if k not in LOSS_FIELDS}
    if not weights:
        return inputs, None
    if not all(torch.is_tensor(batch.get(k)) and not batch[k].is_complex() and batch[k].dtype != torch.bool
               for k in map(loss_label, weights)):
        raise ValueError("Supply real label tensors for every requested training loss in each batch.")
    terms = [(k, w, batch[loss_label(k)]) for k, w in weights.items()]
    return inputs, terms


def _loss_terms(out, stress, reduction, targets):
    """Keep the untimed per-term probe and the measured loss on the same objective."""
    if targets is None:
        reduce = torch.mean if reduction == "mean" else torch.sum
        parts = {"E": reduce(out["E"].square()), "Fa": reduce(out["Fa"].square())}
        if stress:
            parts["stress"] = out["stress"].square().sum()
        return parts
    parts = {}
    for term, weight, target in targets:
        name = loss_label(term)
        value = out[name]
        expected, counts = target if term == "E_per_atom" else (target, None)
        if value.shape != expected.shape and not (name == "E" and value.numel() == expected.numel() == 1):
            raise ValueError(f"Training loss requires a prediction matching the {name} label.")
        residual = value - expected.reshape_as(value)
        if counts is not None:
            # Normalize before squaring. Scaling a squared total can overflow.
            residual = residual / counts.reshape_as(value)
        parts[term] = weight * residual.square().mean()
    return parts


class DisconnectedLoss(ValueError):
    """A requested training objective has no backward graph."""

    def __init__(self, loss):
        self.loss = loss.detach()
        super().__init__("The training loss is disconnected from all trainable parameters and inputs.")


def _force_step(net, fields, stress, reduction="mean", *, before_backward=None, targets=None, component=None):
    positions, counts, segment = fields["Ra"].shape, fields.get("N"), fields.get("batch_seg")
    if stress:
        out = _stress_output(net, fields)
    elif net.training:
        out = net(fields)
    else:
        from ..layers.gradient import observed_force_output

        out = observed_force_output(net, fields)
    energy_force_outputs(out, positions, counts, segment=segment)
    if net.training:
        parts = _loss_terms(out, stress, reduction, targets)
        if component is None:
            values = iter(parts.values())
            loss = next(values)
            for value in values:
                loss = loss + value
        else:
            loss = parts[component]
        if not loss.requires_grad:
            raise DisconnectedLoss(loss)
        if before_backward is not None:
            before_backward()
        loss.backward()
        # Squaring a finite residual can overflow even when its derivative
        # is representable. Keep the actual objective for untimed checks.
        out["_training_loss"] = loss.detach()
    return out


def _deviation(x, y, elementwise):
    """Bound CPU comparison temporaries, with one scale per complete tensor."""
    if x.device.type == y.device.type == "cpu" and x.dtype in (torch.float32, torch.float64):
        # Reuse temporary storage for both tests. Only split contiguous
        # matrices. Flattening a strided gradient could copy the whole tensor.
        chunk = 1 << 17
        if x.numel() > chunk and x.is_contiguous() and y.is_contiguous():
            blocks = zip(x.view(-1).split(chunk), y.view(-1).split(chunk), strict=True)
        else:
            blocks = ((x, y),)
        error = scale = pointwise = 0.0
        for a, b in blocks:
            delta = (a - b).abs_()
            peak = float(delta.max())
            # Nonfinite inputs imply a nonfinite maximum. Distinguish
            # subtraction overflow on the original path below.
            if not math.isfinite(peak):
                break
            error = max(error, peak)
            magnitude = a.abs()
            scale = max(scale, float(magnitude.max()))
            if elementwise and peak:
                pointwise = max(pointwise, float(delta.div_(magnitude.add_(1)).max()))
        else:
            return error, scale, pointwise
    if not (torch.isfinite(x).all() and torch.isfinite(y).all()):
        return None
    return (float((x - y).abs().max()), float(x.abs().max()),
            float(((x - y).abs() / (1 + x.abs())).max()) if elementwise else 0.0)


def _compare(reference, candidate, tolerance, *, elementwise=False):
    """Scale each output or parameter separately. A missing gradient is a failure."""
    errors = {}
    for label, a, b in zip(("outputs", "gradients"), reference, candidate):
        if a.keys() != b.keys():
            return False, {"reason": f"{label} changed"}
        worst = 0.0
        pointwise = 0.0
        for key, x in a.items():
            y = b[key]
            if x.shape != y.shape or x.dtype != y.dtype:
                return False, {"reason": f"{key} changed layout or precision"}
            if x.numel():
                stats = _deviation(x, y, elementwise)
                if stats is None:
                    return False, {"reason": f"{key} is nonfinite"}
                error, magnitude, relative = stats
                if label == "outputs":
                    errors[key] = error
                worst = max(worst, error / (1 + magnitude))
                pointwise = max(pointwise, relative)
        errors[label + "_scaled"] = worst
        if elementwise:
            errors[label + "_elementwise"] = pointwise
    errors["gradients"] = len(reference[1])
    metric = "_elementwise" if elementwise else "_scaled"
    return max(errors["outputs" + metric], errors["gradients" + metric]) <= tolerance, errors


def _scaled_l2_ratio(before, after):
    """Rare fallback when the squares in a vector norm exceed FP64 range."""
    def change(k):
        return after[k].double() - before[k].double()

    keys = [k for k, t in before.items() if t.numel()]
    peak = max((float(before[k].abs().max()) for k in keys), default=0.)
    if not peak:
        return None
    delta = max(float(change(k).abs().max()) for k in keys)
    if not delta:
        return 0.
    # Normalize separately. A small but nonzero reference and a large
    # discrepancy can have a representable ratio even when both norms fail.
    overflow = not math.isfinite(delta)
    if overflow:
        delta = max(peak, *(float(after[k].abs().max()) for k in keys))
    difference = magnitude = 0.0
    for k in keys:
        a = before[k].double()
        magnitude = math.hypot(magnitude, float((a / peak).norm()))
        scaled = after[k].double() / delta - a / delta if overflow else change(k) / delta
        difference = math.hypot(difference, float(scaled.norm()))
    # A peak ratio alone can overflow even when the full norm ratio fits
    # (e.g. an isolated extreme change relative to many modest entries).
    d, de = math.frexp(delta)
    p, pe = math.frexp(peak)
    try:
        return math.ldexp((d / p) * (difference / magnitude), de - pe)
    except OverflowError:
        return None


def _details(before, after, tolerance):
    """Locate a failure even if it is hidden by the scale of another entry."""
    count = outside = changed_sign = 0
    difference = magnitude = 0.0
    worst = None
    for key, original in before.items():
        if not original.numel():
            continue
        a = original.flatten()
        b = after[key].flatten()
        delta = (b - a).abs()
        relative = delta / (1 + a.abs())
        error, index = relative.max(0)
        if not math.isfinite(float(error)):
            # Opposite finite signs can overflow the subtraction alone.
            scale = 1 + a.abs()
            relative = torch.where(torch.isfinite(relative), relative, (b / scale - a / scale).abs())
            error, index = relative.max(0)
        bad = relative > tolerance
        count += a.numel()
        outside += int(bad.sum())
        changed_sign += int((bad & ((a < 0) & (b > 0) | (a > 0) & (b < 0))).sum())
        difference = math.hypot(difference, float((a.double() - b.double()).norm()))
        magnitude = math.hypot(magnitude, float(a.double().norm()))
        if worst is None or float(error) > worst["error"]:
            worst = dict(
                name=key,
                index=int(index),
                reference=float(a[index]),
                candidate=float(b[index]),
                error=float(error),
                peak=float(a.abs().max()),
            )
    minimum = math.sqrt(torch.finfo(torch.double).tiny)
    if (not minimum <= magnitude < math.inf or not math.isfinite(difference)
            or (difference < minimum and worst and worst["error"])):
        ratio = _scaled_l2_ratio(before, after)
    else:
        ratio = difference / magnitude
    return dict(
        elements=count,
        outside=outside,
        sign_changes_outside=changed_sign,
        relative_l2=ratio if ratio is not None and math.isfinite(ratio) else None,
        worst=worst,
    )


def compare_snapshots(reference, candidate, tolerance, *, elementwise=True, details=True):
    """Compare model outputs and parameter gradients, locating any failing entries."""
    if "_training_loss" in reference[0] and "_training_loss" in candidate[0]:
        # The error budget applies to physical outputs and gradients only.
        if not all(math.isfinite(float(row[0]["_training_loss"])) for row in (reference, candidate)):
            return dict(verified=False, errors={"reason": "training loss is nonfinite"})
        # Backward can reach the coordinates while bypassing every trainable
        # weight, for example with force labels and only an energy bias.
        if not any(g.numel() for _, grads in (reference, candidate) for g in grads.values()):
            return dict(verified=False, errors={"reason": "training produced no parameter gradients"})
        reference, candidate = (
            ({k: v for k, v in out.items() if k != "_training_loss"}, grads)
            for out, grads in (reference, candidate)
        )
    ok, errors = _compare(reference, candidate, tolerance, elementwise=elementwise)
    if any(isinstance(x, float) and not math.isfinite(x) for x in errors.values()):
        return dict(verified=False, errors={"reason": "comparison overflow"})
    result = dict(verified=ok, errors=errors)
    if (details or not ok) and "reason" not in errors:
        for label, a, b in zip(("outputs", "gradients"), reference, candidate):
            summary = _details(a, b, tolerance)
            if details:
                result[label] = summary
            else:
                errors[label + "_details"] = summary
    return result


def _confirmation_pairs(repeats, comparisons):
    # Give a clean sweep enough pairs to pass the search-wide screen.
    return max(repeats, math.ceil(math.log2(comparisons / MAX_ADJUSTED_TAIL)) - repeats)


def _eliminated(losses, repeats, comparisons):
    """Even a sweep of every remaining pair, including confirmation, must fail."""
    pairs = repeats + _confirmation_pairs(repeats, comparisons)
    return 2 * losses >= repeats or _loss_tail(pairs, losses, comparisons) > MAX_ADJUSTED_TAIL


def _validation_tolerance(dtype, tolerance):
    if tolerance is None:
        return 1e-8 if dtype == torch.float64 else 1e-4
    if isinstance(tolerance, bool) or not 0 < tolerance < float("inf"):
        raise ValueError("tolerance must be finite and positive")
    return tolerance


def calibrate_layers(
    model,
    batch,
    *,
    repeats=6,
    workspace_bytes=32 * 1024**2,
    tolerance=None,
    reference="native",
    max_variants=DEFAULT_MAX_VARIANTS,
    algebra=False,
    search_strategy=None,
    stress=False,
    edge_batch=None,
    loss_weights=None,
    max_search_calls=None,
    keep_recipe=False,
):
    """Return JSON-compatible evidence for the current model mode and representative batch.

    Copies the model and batch, preserves torch RNG and caller gradients. Evaluation
    measures E+F. Training includes backward of mean(E²)+mean(F²) without updates.
    For a periodic system stress=True also checks the affine stress tensor and
    adds its squared Frobenius norm to the training objective.
    Pass loss_weights such as {"E": .2, "Fa": 1.} to replace that objective
    with a weighted sum of mean squared errors. Include the corresponding
    E, Fa or stress label tensors in each batch, already in model units.
    E_per_atom uses the same total E labels and divides each residual
    by the corresponding atom count before computing the mean square.
    Check startup, warmed and timed steps. Copy and compare snapshots
    outside the timer. An optional FP64 control checks the original too.
    Calibration deliberately runs candidates, including their first compilations.
    With algebra=True, edge_batch measures a second geometry. A channel
    product kernel may be reused at intermediate edge counts only when
    both endpoints passed all checks on the same hardware.
    max_search_calls optionally limits starting further trials, in units
    of a warmed unoptimized step. Share the allowance equally between
    endpoints. With this opt-in, losing algebraic graphs may stop early.
    Always finish controls and required confirmations.
    With keep_recipe=True the no-selection control uses the model's
    existing blocks and their eligible static radial projections, subject
    to both the static and requested workspace limits.
    This choice is stored in the profile and applies on every fallback.
    """
    if type(repeats) is not int or repeats < 3:
        raise ValueError("repeats must be an integer >= 3")
    if max_search_calls is not None:
        if type(max_search_calls) not in (int, float) or not 0 < max_search_calls < math.inf:
            raise ValueError("max_search_calls must be positive and finite")
        if edge_batch is not None:
            max_search_calls /= 2
    if reference not in ("native", "float64"):
        raise ValueError("reference must be native or float64")
    if type(stress) is not bool:
        raise ValueError("stress must be boolean")
    loss_weights = _loss_weights(loss_weights, model.training, stress)
    _check_probe_model(model, model.training, loss_weights)
    if stress:
        _validate_stress_batch(batch)
    if torch.is_inference_mode_enabled() or not torch.is_grad_enabled():
        raise ValueError("Force calibration needs autograd enabled")
    device = batch["Ra"].device
    cuda = device.type == "cuda"
    if device.type not in ("cpu", "cuda") or torch.is_autocast_enabled(device.type):
        raise ValueError("Use an unautocast CPU or CUDA batch")
    tolerance = _validation_tolerance(batch["Ra"].dtype, tolerance)

    def measure(fields, *, edge_only=False):
        started = perf_counter()
        with torch.random.fork_rng(devices=[device] if cuda else []):
            return _measure(_copy_model(model), fields, repeats, device, workspace_bytes, tolerance,
                            reference, max_variants, stress, algebra, search_strategy, loss_weights,
                            edge_only=edge_only, max_search_calls=max_search_calls, started=started,
                            paired=edge_batch is not None, keep_recipe=keep_recipe)

    if edge_batch is None:
        return measure(batch)
    if not algebra:
        raise ValueError("An edge calibration batch requires algebra=True.")
    if (batch["Ra"].shape != edge_batch["Ra"].shape or device != edge_batch["Ra"].device
            or batch["Ra"].dtype != edge_batch["Ra"].dtype):
        raise ValueError("Use the same atom count, device and precision for both edge batches.")
    if stress:
        _validate_stress_batch(edge_batch)
    report, other = measure(batch), measure(edge_batch, edge_only=True)
    # Keep only eligible edge programs from the second run.
    # Never manufacture a timing for an interior graph. A repeated edge
    # count gives no new range, and duplicate evidence is ambiguous.
    for key in ("records", "skipped"):
        report[key].extend(row for row in other.pop(key) if row.get("edge_kernel"))
    report.update(interpolate_edges=True, edge_controls=other)
    return report


def _step_timer(batch, stress, *, total_peak=False, loss_weights=None, setup_losses=None):
    """Reset random draws every step. Keep all input setup and snapshots outside the timer."""
    device = batch["Ra"].device
    cuda = device.type == "cuda"
    cpu_rng = torch.random.get_rng_state()
    gpu_rng = torch.cuda.get_rng_state(device) if cuda else None
    batch, terms = _split_labels(batch, loss_weights)
    targets = {}

    def step(net, *, check=True, promote=False):
        if promote not in targets:
            targets[promote] = _targets(terms, device, torch.float64 if promote else batch["Ra"].dtype, batch)
        fields = _step_fields(batch, stress, promote=promote)
        net.zero_grad(set_to_none=True)
        torch.random.set_rng_state(cpu_rng)
        if cuda:
            torch.cuda.set_rng_state(gpu_rng, device)
            torch.cuda.synchronize(device)
            baseline = 0 if total_peak else torch.cuda.memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
        start = perf_counter()
        out = _force_step(net, fields, stress, targets=targets[promote])
        if cuda:
            torch.cuda.synchronize(device)
        elapsed = (perf_counter() - start) * 1000
        peak = torch.cuda.max_memory_allocated(device) - baseline if cuda else 0
        # Unscored warmups need only the scalar, never another gradient snapshot.
        if not check and setup_losses is not None and net.training:
            setup_losses.append(float(out["_training_loss"]))
        return elapsed, peak, _snapshot(net, out) if check else None

    return step


def _double_snapshot(snapshot):
    return tuple({k: x.double() if x.is_floating_point() else x for k, x in part.items()} for part in snapshot)


def _unselected(model, policy):
    """Match the ordinary control in calibration and held-out replay."""
    from .fusion import supports_recipe_search

    if supports_recipe_search(model, algebra=policy.algebra):
        control = FusionPolicy(max_variants=policy.max_variants, algebra=policy.algebra,
                               search_strategy=policy.search_strategy, workspace_bytes=policy.workspace_bytes)
        control.keep_recipe = policy.keep_recipe
        control.keep_projections = policy.keep_projections
        return compile_layers(model, policy=control)
    return compile_layers(model, enabled=False)


def _trial_plan(model, policy, *, keep_recipe):
    """Share the same unselected blocks between fitting and isolated probes."""
    if type(keep_recipe) is not bool:
        raise ValueError("keep_recipe must be boolean")
    compile_layers(model, policy=policy)
    plan = model.layer_plan
    policy.keep_recipe = keep_recipe and plan.recipe_search is not None
    policy.keep_projections = policy.keep_recipe and bool(plan.projections) and not plan.boundary_projection


def _measure(model, batch, repeats, device, budget, tolerance, reference, max_variants, stress, algebra,
             search_strategy, loss_weights, *, edge_only, max_search_calls, started, paired, keep_recipe):
    cuda = device.type == "cuda"
    policy = FusionPolicy(
        workspace_bytes=budget, max_variants=max_variants, algebra=algebra, search_strategy=search_strategy,
    )
    policy.indexed_padding = (paired and not cuda and not model.training
                              and not any(p.requires_grad for p in model.parameters()))
    _trial_plan(model, policy, keep_recipe=keep_recipe)
    setup_losses = []
    measure = _step_timer(batch, stress, loss_weights=loss_weights, setup_losses=setup_losses)

    def step(trial, check=False, net=model):
        policy._trial = trial
        return measure(net, check=check, promote=net is not model)

    # Native plans also use algebraic schedules (e.g. reciprocal radial projections).
    report = dict(format=FORMAT, records=[], skipped=[], tolerance=tolerance, reference=reference, stress=stress,
                  workspace_bytes=budget, max_variants=policy.max_variants, algebra=policy.algebra,
                  search_strategy=policy.search_strategy)
    if loss_weights:
        report["training_loss"] = dict(mean_square=loss_weights)
    if model.layer_plan.recipe_search is not None:
        report["search"] = model.layer_plan.recipe_search.describe()
        report.update(policy.fallback_settings())
        if any(c.get("indexed_padding") for c in report["search"]["candidates"]):
            report["indexed_padding"] = True
    # Keep the initial comparison and check the warmed graphs independently.
    # All three snapshots are outside the timing pairs, with the same RNG.
    def check(a, b, pointwise):
        return compare_snapshots(a, b, tolerance, elementwise=pointwise, details=False)

    def trial_step(trial, net=model):
        if trial is None:
            # Enumerate all candidates only on the first reference pass.
            # A trace would also price their workspace in the baseline.
            ms, _, values = step(None, True, net)
            return ms, values
        key = trial["workload"]
        with trace_fusions() as attempted:
            ms, _, values = step(key, True, net)
        chosen = [row for row in attempted if row["workload"] == key]
        # A live layout can exceed the budget even when the static
        # estimate fits. Retain the guard's estimate on refusal too.
        required = max((row.get("backend_workspace_bytes", 0) for row in chosen), default=0)
        if required:
            trial["backend_workspace_bytes"] = max(required, trial.get("backend_workspace_bytes", 0))
        if not chosen or not all(row["selected"] for row in chosen):
            return ms, None
        return ms, values

    def controls(trial, first, pointwise, net=model):
        a, warm = trial_step(trial, net)
        b, repeat = trial_step(trial, net)
        if trial is None and net is model and max_search_calls is not None:
            report["search_budget"] = dict(calls=max_search_calls, plain_ms=(a + b) / 2, skipped=0)
        if warm is None or repeat is None:
            return None, None
        limit = tolerance if net is model else min(1.e-8, tolerance)
        startup = compare_snapshots(first, warm, limit, elementwise=pointwise, details=False)
        again = compare_snapshots(warm, repeat, limit, elementwise=pointwise, details=False)
        return warm, dict(
            verified=startup["verified"] and again["verified"],
            first_to_warm=startup,
            warm_repeat=again,
        )

    strict = stress or loss_weights is not None or "search" in report or reference == "float64"
    if reference == "float64":
        # Promote identical weights and coordinates, leaving all trials off.
        high = _unselected(_control_double(model)[0], policy)
        _, _, gold = step(None, True, high)
        warm_gold, report["float64_controls"] = controls(None, gold, strict, high)
        report["float64_controls"]["tolerance"] = min(1.e-8, tolerance)
        del high
    with trace_fusions() as candidates:
        _, _, ref = step(None, True)
    warm_ref, original = controls(None, ref, strict)
    report["reference_controls"] = original
    report["reference_repeat_verified"] = original["verified"]
    # Keep the legacy summary field, pointing to the first failed check.
    repeat = original["warm_repeat"] if original["first_to_warm"]["verified"] else original["first_to_warm"]
    report["reference_repeat_errors"] = repeat["errors"]

    if reference == "float64":
        native = check(gold, _double_snapshot(ref), strict)
        warm_native = check(warm_gold, _double_snapshot(warm_ref), strict)
        report["native_errors"] = native["errors"]
        report["native_vs_float64"] = dict(first=native, warm=warm_native)
        report["native_verified"] = native["verified"] and warm_native["verified"]

    def validate(values, elementwise, *, warm=False):
        same = check(warm_ref if warm else ref, values, elementwise)
        if reference == "float64" and "reason" not in same["errors"]:
            anchor = check(warm_gold if warm else gold, _double_snapshot(values), elementwise)
            anchor["errors"]["vs_native"] = same["errors"]
            anchor["verified"] = same["verified"] and anchor["verified"]
            return anchor
        return same

    def paired(key, pointwise, *, reverse=False, count=repeats):
        # Leave unbudgeted diagnostic runs complete, including losing graphs.
        comparisons = None
        if max_search_calls is not None and not reverse and policy.algebra and key["rule"] == "recipe_contractions":
            comparisons = len(report["search"]["candidates"])
        losses = 0
        times = [[], []]
        peaks = [0, 0]
        for route, trial in (("reference", None), ("candidate", key)):
            step(trial)
            if setup_losses and not math.isfinite(setup_losses.pop()):
                return dict(failure=dict(phase="warmup", route=route,
                                         errors={"reason": "training loss is nonfinite"}))
        for n in range(count):
            values = [None, None]
            for k in (1, 0) if (n + reverse) % 2 else (0, 1):
                ms, peak, values[k] = step(key if k else None, True)
                times[k].append(ms)
                peaks[k] = max(peaks[k], peak)
            # The hot loop may encounter a noisy reduction the startup
            # controls did not. Compare both steps to the fixed anchor,
            # and to each other in case they drift in opposite directions.
            for route, snapshot in zip(("reference", "candidate"), values, strict=True):
                observed = validate(snapshot, pointwise, warm=True)
                if not observed["verified"]:
                    return dict(failure=dict(pair=n, route=route, errors=observed["errors"]))
            observed = check(*values, pointwise)
            if not observed["verified"]:
                return dict(failure=dict(pair=n, route="paired", errors=observed["errors"]))
            # Include ties as losses and keep the original number of
            # comparisons. Never promote a promising prefix.
            if comparisons and times[0][-1] <= times[1][-1] and n + 1 < count:
                losses += 1
                if _eliminated(losses, repeats, comparisons):
                    return dict(eliminated=dict(
                        comparisons=comparisons, repeats=count, losses=losses,
                        plain_ms=times[0], candidate_ms=times[1],
                    ))
        return dict(
            plain_ms=times[0],
            candidate_ms=times[1],
            peak_extra_bytes=max(0, peaks[1] - peaks[0]),
            peaks=peaks if cuda else None,
        )

    def refused(info):
        return "workspace budget" if info.get("backend_workspace_bytes", 0) > budget else "backend declined"

    def needs_confirmation(key):
        return stress or key["rule"] in ("recipe_contractions", "drude_mesh_field", "dense_pair_scores")

    def confirmation_pairs(key):
        if policy.algebra and key["rule"] == "recipe_contractions":
            return _confirmation_pairs(repeats, len(report["search"]["candidates"]))
        return repeats

    seen = []
    reserved_ms = 0.
    for info in candidates:
        if edge_only and not info.get("edge_kernel"):
            continue  # Only these timings can be reused from the second endpoint.
        key = info["workload"]
        if key in seen:
            continue
        seen.append(key)
        if info["workspace_bytes"] > budget or info["reason"] == "incomplete calibration key":
            report["skipped"].append(info)
            continue
        if max_search_calls is not None:
            limit = report["search_budget"]
            before = perf_counter()
            # Even a free candidate needs a reference warmup and all
            # reference pairs. Reserve rechecks for promising earlier trials.
            elapsed = 1000 * (before - started)
            remaining = max_search_calls * limit["plain_ms"] - elapsed - reserved_ms
            if remaining < (repeats + 1) * limit["plain_ms"]:
                limit.setdefault("stop", dict(elapsed_ms=elapsed, pending_ms=reserved_ms,
                                              reference_steps=repeats + 1))
                report["skipped"].append(dict(info, reason="search budget"))
                limit["skipped"] += 1
                continue
        first, values = trial_step(info)
        if values is None:
            report["skipped"].append(dict(info, reason=refused(info)))
            continue
        elementwise = strict or key["rule"] in ("drude_mesh_field", "dense_pair_scores")
        warm, candidate = controls(info, values, elementwise)
        if warm is None:
            report["skipped"].append(dict(info, reason=refused(info)))
            continue
        cold_pair = validate(values, elementwise)
        warm_pair = validate(warm, elementwise, warm=True)
        del values, warm
        evidence = dict(
            errors=cold_pair["errors"], candidate_controls=candidate, warm_comparison=warm_pair,
        )
        if not original["verified"]:
            reason = "unstable reference"
        elif reference == "float64" and not report["float64_controls"]["verified"]:
            reason = "unstable float64 reference"
        elif not candidate["verified"]:
            reason = "unstable candidate"
        elif not cold_pair["verified"] or not warm_pair["verified"]:
            reason = "validation failed"
        elif reference == "float64" and not report["native_verified"]:
            reason = "native precision failed"
        else:
            reason = None
        if reason:
            report["skipped"].append(dict(info, reason=reason, **evidence))
            continue
        record = {k: v for k, v in info.items() if k not in ("selected", "reason", "break_even_calls")}
        timing = paired(key, elementwise)
        if "eliminated" in timing:
            report["skipped"].append(dict(info, reason="timing screen", **timing, **evidence))
            continue
        if "failure" in timing:
            report["skipped"].append(dict(info, reason="timed validation failed", **timing, **evidence))
            continue
        record.update(first_ms=first, verified=True, **evidence, **timing)
        record["break_even_calls"] = estimate(record).break_even_calls
        report["records"].append(record)
        if max_search_calls is not None and record["break_even_calls"] and needs_confirmation(key):
            # Include validation overhead. A confirmation may use more
            # pairs than its first screen for a short calibration.
            reserved_ms += 1000 * (perf_counter() - before) * confirmation_pairs(key) / repeats

    # Searching multiple graphs can select a lucky timing outlier. Recheck
    # promising graphs after the screen, reversing the initial timing order.
    for record in report["records"]:
        key = record["workload"]
        if not needs_confirmation(key) or record["break_even_calls"] is None:
            continue
        _, values = trial_step(record)
        if values is None:
            record.update(verified=False, break_even_calls=None, confirmation_errors={"reason": refused(record)})
            continue
        confirmation = validate(values, True, warm=True)
        verified = confirmation["verified"]
        record["confirmation_errors"] = confirmation["errors"]
        record["verified"] = verified
        if verified:
            if policy.algebra and key["rule"] == "recipe_contractions":
                record["comparisons"] = len(report["search"]["candidates"])
            timing = paired(key, True, reverse=True, count=confirmation_pairs(key))
            if "failure" in timing:
                record.update(verified=False, break_even_calls=None, confirmation_failure=timing["failure"])
                continue
            record["confirmation"] = timing
        cost = estimate(record)
        record["break_even_calls"] = cost.break_even_calls if verified else None
        if cost.adjusted_tail is not None:
            record["adjusted_tail"] = cost.adjusted_tail
    return report
