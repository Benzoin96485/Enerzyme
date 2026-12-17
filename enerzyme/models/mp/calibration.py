"""Explicit, offline whole-step calibration of guarded layer rewrites."""

from __future__ import annotations

import copy
import math
from time import perf_counter

import torch

from .fusion import compile_layers
from .fusion_cost import DEFAULT_MAX_VARIANTS, FORMAT, MAX_ADJUSTED_TAIL, FusionPolicy, estimate, trace_fusions


def _copy_model(model):
    # Scripted functions (e.g. e3nn's spherical harmonics) are stateless,
    # like Python functions, but reject pickling. Modules, parameters and
    # buffers must still be copied for isolated FP64 and timing runs.
    functions = {id(value): value for layer in model.modules() for value in vars(layer).values()
                 if isinstance(value, torch.jit.ScriptFunction)}
    return copy.deepcopy(model, functions)


def _snapshot(model, out):
    outputs = {
        k: out[k].detach().cpu()
        for k in ("E", "Fa", "M2", "E_ele_a", "E_disp_a", "E_pol_a", "drude_offset", "stress")
        if torch.is_tensor(out.get(k))
    }
    gradients = {k: p.grad.detach().cpu() for k, p in model.named_parameters() if p.grad is not None}
    return outputs, gradients


def _validate_stress_batch(batch):
    """A single system with Cartesian positions, lattice and periodic image vectors."""
    cell, pbc = batch.get("cell"), batch.get("pbc")
    x, shifts = batch["Ra"], batch.get("offsets")
    if (
        not torch.is_tensor(cell)
        or cell.shape not in ((3, 3), (1, 3, 3))
        or cell.dtype != x.dtype
        or cell.device != x.device
        or not torch.isfinite(cell).all()
        or not torch.linalg.det(cell.reshape(3, 3)).abs() > 0
        or (pbc is not None and not torch.as_tensor(pbc).all())
        or (batch.get("N") is not None and torch.as_tensor(batch["N"]).numel() != 1)
        or (batch.get("batch_seg") is not None and torch.as_tensor(batch["batch_seg"]).ne(0).any())
    ):
        raise ValueError("stress calibration requires one fully periodic system with a nonsingular cell")
    if shifts is not None and (
        not torch.is_tensor(shifts)
        or shifts.ndim != 2
        or shifts.shape[1] != 3
        or shifts.dtype != x.dtype
        or shifts.device != x.device
    ):
        raise ValueError("stress calibration expects Cartesian offsets with shape [edges, 3]")


def _stress(fields, out, training):
    """Derivative under a common right deformation of positions, cell and image vectors."""
    if out["E"].numel() != 1 or out["Fa"].shape != fields["Ra"].shape:
        raise ValueError("stress calibration requires one energy and one force vector per atom")
    inputs = [fields["cell"]]
    if fields.get("offsets") is not None:
        inputs.append(fields["offsets"])
    virial = -(fields["Ra"].T @ out["Fa"])
    if out["E"].requires_grad:
        gradients = torch.autograd.grad(
            out["E"].sum(), inputs, retain_graph=training, create_graph=training, allow_unused=True
        )
        for value, gradient in zip(inputs, gradients):
            if gradient is not None:
                virial = virial + value.reshape(-1, 3).T @ gradient.reshape(-1, 3)
    return virial / torch.linalg.det(inputs[0].reshape(3, 3)).abs()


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
                if not (torch.isfinite(x).all() and torch.isfinite(y).all()):
                    return False, {"reason": f"{key} is nonfinite"}
                error = float((x - y).abs().max())
                if label == "outputs":
                    errors[key] = error
                worst = max(worst, error / (1 + float(x.abs().max())))
                if elementwise:
                    pointwise = max(pointwise, float(((x - y).abs() / (1 + x.abs())).max()))
        errors[label + "_scaled"] = worst
        if elementwise:
            errors[label + "_elementwise"] = pointwise
    errors["gradients"] = len(reference[1])
    metric = "_elementwise" if elementwise else "_scaled"
    return max(errors["outputs" + metric], errors["gradients" + metric]) <= tolerance, errors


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
):
    """Return JSON-compatible evidence for the current model mode and representative batch.

    Copies the model and batch, preserves torch RNG and caller gradients. Evaluation
    measures E+F. Training includes backward of mean(E²)+mean(F²) without updates.
    For a periodic system stress=True also checks the affine stress tensor and
    adds its squared Frobenius norm to the training objective.
    Calibration deliberately runs candidates, including their first compilations.
    """
    if type(repeats) is not int or repeats < 3:
        raise ValueError("repeats must be an integer >= 3")
    if reference not in ("native", "float64"):
        raise ValueError("reference must be native or float64")
    if type(stress) is not bool:
        raise ValueError("stress must be boolean")
    if stress:
        _validate_stress_batch(batch)
    if torch.is_inference_mode_enabled() or not torch.is_grad_enabled():
        raise ValueError("Force calibration needs autograd enabled")
    device = batch["Ra"].device
    cuda = device.type == "cuda"
    if device.type not in ("cpu", "cuda") or torch.is_autocast_enabled(device.type):
        raise ValueError("Use an unautocast CPU or CUDA batch")
    if tolerance is None:
        tolerance = 1.0e-8 if batch["Ra"].dtype == torch.float64 else 1.0e-4
    if not 0 < tolerance < float("inf"):
        raise ValueError("tolerance must be finite and positive")
    with torch.random.fork_rng(devices=[device] if cuda else []):
        return _measure(
            _copy_model(model),
            batch,
            repeats,
            device,
            workspace_bytes,
            tolerance,
            reference,
            max_variants,
            stress,
            algebra,
            search_strategy,
        )


def _measure(model, batch, repeats, device, budget, tolerance, reference, max_variants, stress, algebra, search_strategy):
    cuda = device.type == "cuda"
    policy = FusionPolicy(
        workspace_bytes=budget, max_variants=max_variants, algebra=algebra, search_strategy=search_strategy,
    )
    compile_layers(model, policy=policy)
    cpu_rng = torch.random.get_rng_state()
    gpu_rng = torch.cuda.get_rng_state(device) if cuda else None

    def step(trial, check=False, net=model):
        policy._trial = trial
        fields = {k: (v.detach().clone() if torch.is_tensor(v) else copy.deepcopy(v)) for k, v in batch.items()}
        if net is not model:
            fields = {
                k: v.double() if torch.is_tensor(v) and v.is_floating_point() else v for k, v in fields.items()
            }
        fields["Ra"].requires_grad_()
        if stress:
            fields["cell"].requires_grad_()
            if fields.get("offsets") is not None:
                fields["offsets"].requires_grad_()
        net.zero_grad(set_to_none=True)
        torch.random.set_rng_state(cpu_rng)
        if cuda:
            torch.cuda.set_rng_state(gpu_rng, device)
            torch.cuda.synchronize(device)
            baseline = torch.cuda.memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
        start = perf_counter()
        out = net(fields)
        if stress:
            out = {**out, "stress": _stress(fields, out, net.training)}
        if net.training:
            loss = out["E"].square().mean() + out["Fa"].square().mean()
            if stress:
                loss = loss + out["stress"].square().sum()
            loss.backward()
        if cuda:
            torch.cuda.synchronize(device)
        elapsed = (perf_counter() - start) * 1000
        peak = torch.cuda.max_memory_allocated(device) - baseline if cuda else 0
        return elapsed, peak, _snapshot(net, out) if check else None

    report = dict(format=FORMAT, records=[], skipped=[], tolerance=tolerance, reference=reference, stress=stress)
    if model.layer_plan.recipe_search is not None:
        report.update(
            max_variants=policy.max_variants,
            algebra=policy.algebra,
            search_strategy=policy.search_strategy,
            search=model.layer_plan.recipe_search.describe(),
        )
    if reference == "float64":
        # Preserve the exact initialization. No candidate is enabled in this
        # independent pass and no double-precision step enters the timers.
        high = _copy_model(model).double()
        # Both standalone and bound recipes can already have static
        # contractions. Use the same untouched graph as the FP32 reference.
        if model.layer_plan.recipe_search is not None:
            compile_layers(high, policy=FusionPolicy(
                max_variants=policy.max_variants, algebra=policy.algebra, search_strategy=policy.search_strategy,
            ))
        else:
            compile_layers(high, enabled=False)
        _, _, gold = step(None, True, high)
        del high
    with trace_fusions() as candidates:
        _, _, ref = step(None, True)
    if not {"E", "Fa"}.issubset(ref[0]):
        raise ValueError("Calibration requires a model with energy and force outputs")
    if reference == "float64":

        def promote(snapshot):
            return tuple({key: x.double() for key, x in section.items()} for section in snapshot)

        report["native_errors"] = _compare(gold, promote(ref), tolerance, elementwise=stress or "search" in report)[
            1
        ]
    stable = True
    if "search" in report or stress:
        # Record reproducibility separately. Never expand a requested
        # tolerance to accommodate native reduction noise.
        _, _, repeat = step(None, True)
        stable, report["reference_repeat_errors"] = _compare(ref, repeat, tolerance, elementwise=True)
        report["reference_repeat_verified"] = stable

    def validate(values, elementwise):
        ok, errors = _compare(ref, values, tolerance, elementwise=elementwise)
        if reference == "float64" and "reason" not in errors:
            valid, promoted = _compare(gold, promote(values), tolerance, elementwise=elementwise)
            if elementwise:
                promoted["vs_native"] = errors
                valid = valid and ok
            return valid, promoted
        return ok, errors

    def paired(key, *, reverse=False, count=repeats):
        times = [[], []]
        peaks = [0, 0]
        for trial in (None, key):
            step(trial)
        for n in range(count):
            for k in (1, 0) if (n + reverse) % 2 else (0, 1):
                ms, peak, _ = step(key if k else None)
                times[k].append(ms)
                peaks[k] = max(peaks[k], peak)
        return dict(
            plain_ms=times[0],
            candidate_ms=times[1],
            peak_extra_bytes=max(0, peaks[1] - peaks[0]),
            peaks=peaks if cuda else None,
        )

    seen = []
    for info in candidates:
        key = info["workload"]
        if key in seen:
            continue
        seen.append(key)
        if info["workspace_bytes"] > budget:
            report["skipped"].append(info)
            continue
        with trace_fusions() as attempted:
            first, _, values = step(key, True)
        if not any(row["selected"] and row["workload"] == key for row in attempted):
            report["skipped"].append(dict(info, reason="backend declined"))
            continue
        # Reassociation can affect an individual species even when the whole
        # embedding table has a large norm. Test each entry in this case.
        elementwise = stress or key["rule"] in ("recipe_contractions", "drude_mesh_field")
        verified, errors = validate(values, elementwise)
        if not verified:
            report["skipped"].append(dict(info, reason="validation failed", errors=errors))
            continue
        if elementwise and not stable:
            report["skipped"].append(dict(info, reason="unstable reference", errors=errors))
            continue
        record = {k: v for k, v in info.items() if k not in ("selected", "reason", "break_even_calls")}
        record.update(first_ms=first, verified=verified, errors=errors, **paired(key))
        record["break_even_calls"] = estimate(record).break_even_calls
        report["records"].append(record)

    # Searching multiple graphs can select a lucky timing outlier. Recheck
    # promising graphs after the screen, reversing the initial timing order.
    for record in report["records"]:
        key = record["workload"]
        if (not stress and key["rule"] not in ("recipe_contractions", "drude_mesh_field")) or record[
            "break_even_calls"
        ] is None:
            continue
        _, _, values = step(key, True)
        verified, errors = validate(values, True)
        record["confirmation_errors"] = errors
        record["verified"] = verified
        if verified:
            count = repeats
            if policy.algebra and key["rule"] == "recipe_contractions":
                # A clean sweep must have enough pairs to pass the search-wide screen.
                comparisons = len(report["search"]["candidates"])
                record["comparisons"] = comparisons
                count = max(count, math.ceil(math.log2(comparisons / MAX_ADJUSTED_TAIL)) - repeats)
            record["confirmation"] = paired(key, reverse=True, count=count)
        cost = estimate(record)
        record["break_even_calls"] = cost.break_even_calls if verified else None
        if cost.adjusted_tail is not None:
            record["adjusted_tail"] = cost.adjusted_tail
    return report
