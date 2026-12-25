"""Offline selection of local FP64 regions, before fusion calibration."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import heapq
from itertools import islice

import torch

from ..layers.drude import DrudeEnergyLayer
from ..layers.electrostatics import ChargeConservationLayer
from ..layers.reduce import EdgeEnergyReduceLayer, EnergyReduceLayer
from .calibration import (
    _copy_model,
    _force_step,
    _loss_weights,
    _split_labels,
    _targets,
    _snapshot,
    _step_fields,
    _validate_stress_batch,
    compare_snapshots,
)
from .fusion import _plain, compile_layers
from .fusion_cost import DEFAULT_MAX_VARIANTS, program_signature, target, variant_limit
from .precision_regions import affine_sources, bind_affines, unconditional
from .precision_core import BoundaryTrace, boundary_errors, core_regions, order_regions


_FIELDS = {
    EnergyReduceLayer: "Ea",
    ChargeConservationLayer: "Qa",
    EdgeEnergyReduceLayer: "Eij",
    DrudeEnergyLayer: None,  # Internal pair reduction with no external affine producer.
}


@dataclass(frozen=True)
class _Region:
    sink: int
    sources: tuple[int, ...]
    bias: str | None = None

    def describe(self, model):
        layer = model.post_sequence[self.sink]
        field = _FIELDS[type(layer)]
        path = f"post_sequence.{self.sink}"
        operations = [f"post_sequence.{i}.{field}" for i in reversed(self.sources)]
        params = {"accumulation_precision": "float64"}
        if self.bias:
            operations.insert(0, self.bias)
            params["include_readout"] = True
            if layer.include_affines:
                # The longer interval already includes the specified suffix.
                params["include_affines"] = 0
        elif self.sources:
            params["include_affines"] = len(self.sources)
        return dict(
            path=path,
            layer=type(layer).__name__.removesuffix("Layer"),
            params=params,
            operations=[*operations, path],
        )

    def install(self, model):
        layer = model.post_sequence[self.sink]
        layer.accumulation_precision = "float64"
        if self.bias:
            layer._bind_readout([model, *list(model.post_sequence)[: self.sink]])
            layer.include_readout = True
            layer.include_affines = 0
        elif self.sources:
            bind_affines(
                list(model.post_sequence)[: self.sink],
                layer,
                _FIELDS[type(layer)],
                len(self.sources),
            )


def _choices(model):
    """Generate nested alternatives per reduction. Explicit settings are a lower bound."""
    uses = Counter(id(m) for _, m in model.named_modules(remove_duplicate=False))

    def private(m):
        return uses[id(m)] == 1 and _plain(m, "get_relevant_input_fields")

    layers = list(model.post_sequence)
    for i, layer in enumerate(layers):
        if (
            type(layer) not in _FIELDS
            or not private(layer)
            or not unconditional(layer)
            or getattr(layer, "include_readout", False)
            or any(k != v for k, v in layer._name_mapping.items())
        ):
            continue
        options = []
        if layer.accumulation_precision == "native":
            options.append(_Region(i, ()))
        if _FIELDS[type(layer)] in ("Ea", "Qa"):
            sources = []
            for j in affine_sources(layers[:i], layer, _FIELDS[type(layer)]):
                if not private(layers[j]):
                    break
                sources.append(j)
                if len(sources) > layer.include_affines:
                    options.append(_Region(i, tuple(sources)))
            if (
                type(layer) is ChargeConservationLayer
                and sources
                and sources[-1] == 0
                and private(model)
            ):
                projection = layer._readout_projection([model, layers[0]])
                if projection is not None and all(
                    private(m) for m in (model.head, model.head.readout, projection)
                ):
                    options.append(
                        _Region(
                            i,
                            tuple(sources),
                            f"head.readout.{len(model.head.readout) - 1}.bias",
                        )
                    )
        if options:
            yield options


def precision_regions(model):
    """Explain legal extensions without executing a model or changing it."""
    return [option.describe(model) for group in _choices(model) for option in group]


def _plans(groups):
    """Best first by additional operators. Generate only the requested prefix.

    Each coordinate advances a single reduction, then one private producer
    at a time. Advancing coordinates in order visits each union exactly once.
    """
    queue = [(0, (0,) * len(groups), 0)]
    while queue:
        cost, state, start = heapq.heappop(queue)
        if cost:
            yield tuple(group[n - 1] for group, n in zip(groups, state) if n)
        for i in range(start, len(groups)):
            if state[i] < len(groups[i]):
                next_state = (*state[:i], state[i] + 1, *state[i + 1 :])
                heapq.heappush(queue, (cost + 1, next_state, i))


def _check(a, b, tolerance):
    return compare_snapshots(a, b, tolerance, details=False)


def _worst(checks):
    def score(row):
        errors = row["errors"]
        return (
            not row["verified"],
            max(
                errors.get(k + "_elementwise", float("inf"))
                for k in ("outputs", "gradients")
            ),
        )

    return max(checks, key=score)


def _install(net, plan):
    for region in plan:
        region.install(net)
    return net


class _Probe:
    """A fixed workload with identical RNG for all trials and all repeats."""

    def __init__(self, net, batch, stress, reduction, tolerance, loss_weights):
        self.net = net
        self.batch, terms = _split_labels(batch, loss_weights)
        self.device = batch["Ra"].device
        self.targets = {promote: _targets(terms, self.device, dtype)
                        for promote, dtype in ((False, torch.float32), (True, torch.float64))}
        self.stress = stress
        self.reduction = reduction
        self.tolerance = tolerance
        self.cpu_rng = torch.random.get_rng_state()
        self.cuda_rng = (
            torch.cuda.get_rng_state(self.device)
            if self.device.type == "cuda"
            else None
        )
        self.layout = None
        self.hotspot = None

    def step(self, net, promote, *, trace=None):
        fields = _step_fields(self.batch, self.stress, promote=promote)
        net.zero_grad(set_to_none=True)
        torch.random.set_rng_state(self.cpu_rng)
        if self.cuda_rng is not None:
            torch.cuda.set_rng_state(self.cuda_rng, self.device)
        out = _force_step(
            net,
            fields,
            self.stress,
            self.reduction,
            before_backward=trace.before_backward if trace else None,
            targets=self.targets[promote],
        )
        if not {"E", "Fa"} <= out.keys():
            raise ValueError("precision calibration needs energy and force outputs")
        layout = {k: (v.shape, v.dtype) for k, v in out.items() if torch.is_tensor(v)}
        snapshot = _snapshot(net, out, extra_outputs=("Ea", "Qa", "Q"))
        gradients = {k: (v.shape, v.dtype) for k, v in snapshot[1].items()}
        # CPU buffers can be updated in place by a subsequent call.
        if self.device.type == "cpu":
            snapshot = tuple(
                {k: v.clone() for k, v in group.items()} for group in snapshot
            )
        return snapshot, (layout, gradients)

    def reference(self):
        high = _copy_model(self.net).double()
        first, _ = self.step(high, True)
        if any(
            x.dtype != torch.float64
            for part in first
            for key, x in part.items()
            if x.is_floating_point() or key in ("E", "Fa")
        ):
            return None, dict(
                verified=False, errors=dict(reason="incomplete FP64 reference")
            )
        # An unstable reference cannot certify any region. Do not let the
        # requested FP32 tolerance loosen the FP64 control.
        checks = []
        for _ in range(2):
            current, _ = self.step(high, True)
            checks.append(_check(first, current, min(self.tolerance, 1e-8)))
        return first, _worst(checks)

    def profile(self, plan, gold):
        def traced(net, promote):
            trace = BoundaryTrace(net)
            try:
                values, _ = self.step(net, promote, trace=trace)
            finally:
                captured = trace.finish()
            return values, captured

        high, reference = traced(_copy_model(self.net).double(), True)
        if not _check(gold, high, min(1e-8, self.tolerance))["verified"]:
            return None
        measured, actual = traced(_install(_copy_model(self.net), plan), False)
        # Instrumentation can disable optimized execution. Never use a trace
        # whose predictions or gradients disagree with the unobserved path.
        plain, _ = self.step(_install(_copy_model(self.net), plan), False)
        if not _check(plain, measured, self.tolerance)["verified"]:
            return None
        stages = ["embed", *(f"steps.{i}" for i in range(len(self.net.schedule)))]
        stages.extend(
            f"pre_sequence.{i}"
            for i, m in enumerate(self.net.pre_sequence)
            if hasattr(m, "precision_paths")
        )
        return boundary_errors(stages, reference, actual)

    def trial(self, plan, gold):
        net = _install(_copy_model(self.net), plan)
        result = dict(regions=[r.describe(self.net) for r in plan], verified=False)
        accuracy, repeats = [], []
        first = None
        for _ in range(3):
            values, layout = self.step(net, False)
            if self.layout is None:
                self.layout = layout
            if layout != self.layout:
                return dict(
                    result, reason="output or gradient layout or precision changed"
                )
            if first is not None:
                repeats.append(_check(first, values, self.tolerance))
            else:
                first = values
            promoted = tuple(
                {k: x.double() if x.is_floating_point() else x for k, x in part.items()}
                for part in values
            )
            check = _check(gold, promoted, self.tolerance)
            accuracy.append(check)
            if self.hotspot is None and not plan:
                self.hotspot = _worst_gradient(check)
            if self.hotspot and "reason" not in check["errors"]:
                x, y = gold[1][self.hotspot], promoted[1][self.hotspot]
                result["hotspot_error"] = max(
                    result.get("hotspot_error", 0),
                    float(((x - y).abs() / (1 + x.abs())).max()),
                )
        return dict(
            result,
            accuracy=_worst(accuracy),
            repeat=_worst(repeats),
            verified=all(row["verified"] for row in (*accuracy, *repeats)),
        )


def _worst_gradient(check):
    details = check["errors"].get("gradients_details", {})
    if details.get("outside"):
        return details["worst"]["name"]
    return None


class _Calibration:
    """Use the first failing input to rank plans. Require all inputs to pass."""

    def __init__(self):
        self.samples = []
        self.focus = 0

    def trial(self, plan):
        def run(i):
            probe, gold = self.samples[i]
            return probe.trial(plan, gold)

        if len(self.samples) == 1:
            return run(0)
        if not plan:
            rows = {i: run(i) for i in range(len(self.samples))}
            self.focus = next((i for i, row in rows.items() if not row["verified"]), 0)
        else:
            rows = {self.focus: run(self.focus)}
            if rows[self.focus]["verified"]:
                for i in range(len(self.samples)):
                    if i != self.focus:
                        rows[i] = run(i)
                        if not rows[i]["verified"]:
                            break
        result = dict(rows[self.focus])
        result["verified"] = all(r["verified"] for r in rows.values())
        result["calibration"] = [
            dict(batch=i, **{k: v for k, v in row.items() if k != "regions"})
            for i, row in rows.items()
        ]
        return result


def _search_core(calibration, report, plans, budget, exhaustive):
    """Keep a correction to a failing output parameter while widening its inputs."""
    probe, gold = calibration.samples[calibration.focus]
    regions = list(core_regions(probe.net))
    if not regions:
        return None
    rows = report["candidates"]
    anchor = 0
    if probe.hotspot and probe.hotspot.startswith(("head.", "post_sequence.")):
        # Prefer a measured correction that actually covers the parameter.
        # An unrelated reduction can also get below tolerance by cancellation.
        viable = [
            i
            for i, row in enumerate(rows)
            if row.get("hotspot_error", float("inf")) <= probe.tolerance
            and row["repeat"]["verified"]
        ]
        if viable:
            anchor = min(
                viable,
                key=lambda i: not any(
                    probe.hotspot in r["operations"] for r in rows[i]["regions"]
                ),
            )
    base = plans[anchor]
    focus = _worst_gradient(rows[anchor].get("accuracy", {"errors": {}})) or ""
    detail = report["core_search"] = dict(
        anchor=anchor,
        original_parameter=probe.hotspot,
        residual_parameter=focus or None,
        available=len(regions),
    )
    if not budget:
        report["truncated"] = True
        return None

    trace = probe.profile(base, gold)
    if not trace:
        detail["reason"] = "inconsistent boundary trace"
        return None
    detail["boundaries"] = trace
    ordered = order_regions(probe.net, regions, focus, trace)
    winner = None
    for region in ordered[:budget]:
        plan = (*base, region)
        row = calibration.trial(plan)
        rows.append(row)
        if row["verified"] and winner is None:
            winner = plan
            if not exhaustive:
                break
    else:
        report["truncated"] = len(ordered) > budget
    return winner


def compile_precision(
    model,
    batch,
    *,
    calibration_batches=(),
    holdouts=(),
    tolerance=1e-4,
    max_variants=DEFAULT_MAX_VARIANTS,
    loss_reduction="mean",
    loss_weights=None,
    stress=False,
    exhaustive=False,
    search_core=True,
):
    """Return a fresh unfused model and JSON evidence for its local precision.

    Try the original settings first and keep the first measured region
    that meets the pointwise FP64 bound. Check the winner once on each held-out
    batch. A veto or failed search returns the original precision settings.
    The caller's parameters, gradients, fusion plan and RNG are untouched.
    Training measures backward of E² and F² with the given reduction. Evaluation
    measures energy and forces. Optional stress adds the squared stress norm.
    As in calibrate_layers, loss_weights selects mean squared errors on
    label tensors in model units across calibration and held-out batches.
    Additional calibration_batches participate in selection. Holdouts only veto.
    Set exhaustive=True to record further alternatives within the same budget.
    If reductions alone fail, search_core enables a second, sensitivity-guided
    search over opt-in preprocessing paths and scheduled interaction intervals.
    """
    max_variants = variant_limit(max_variants)
    if loss_reduction not in ("mean", "sum"):
        raise ValueError("loss_reduction must be mean or sum")
    loss_weights = _loss_weights(loss_weights, model.training, stress)
    if loss_weights and loss_reduction != "mean":
        raise ValueError("Supervised loss uses mean reduction.")
    if not 0 < tolerance < float("inf") or isinstance(tolerance, bool):
        raise ValueError("tolerance must be finite and positive")
    if any(type(flag) is not bool for flag in (stress, exhaustive, search_core)):
        raise ValueError("stress, exhaustive and search_core must be boolean")
    if torch.is_inference_mode_enabled() or not torch.is_grad_enabled():
        raise ValueError("precision calibration needs autograd enabled")
    device = batch["Ra"].device
    if device.type not in ("cpu", "cuda") or torch.is_autocast_enabled(device.type):
        raise ValueError("use an unautocast CPU or CUDA batch")
    if any(
        p.dtype != torch.float32 or p.device != device
        for p in model.parameters()
        if p.is_floating_point()
    ):
        raise ValueError(
            "precision calibration needs FP32 parameters on the batch device"
        )
    batches = (batch, *calibration_batches)
    holdouts = tuple(holdouts)
    for sample in (*batches, *holdouts):
        if sample["Ra"].dtype != torch.float32 or sample["Ra"].device != device:
            raise ValueError("all batches need FP32 coordinates on the same device")
        if stress:
            _validate_stress_batch(sample)

    with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
        net = compile_layers(_copy_model(model), enabled=False)
        groups = list(_choices(net))
        plans = list(islice(_plans(groups), max_variants + 1))
        report = dict(
            format="enerzyme.precision.v1",
            target=target(device),
            program=program_signature(net),
            training=net.training,
            loss_reduction=loss_reduction if net.training else None,
            stress=stress,
            tolerance=tolerance,
            max_variants=max_variants,
            truncated=False,
            status="unresolved",
            selected=None,
            verified=False,
            candidates=[],
            holdouts=[],
        )
        if loss_weights:
            report["training_loss"] = dict(mean_square=loss_weights)
        calibration = _Calibration()
        for index, sample in enumerate(batches):
            probe = _Probe(net, sample, stress, loss_reduction, tolerance, loss_weights)
            gold, control = probe.reference()
            if index == 0:
                report["reference"] = control
            else:
                report.setdefault("additional_references", []).append(control)
            if not control["verified"]:
                report["reason"] = "invalid FP64 reference"
                return net, report
            calibration.samples.append((probe, gold))
        winner = None
        local_plans = [(), *plans[:max_variants]]
        for plan in local_plans:
            row = calibration.trial(plan)
            report["candidates"].append(row)
            if row["verified"] and winner is None:
                winner = plan
                if not exhaustive:
                    break
        else:
            report["truncated"] = len(plans) > max_variants
        if len(batches) > 1:
            report["calibration_focus"] = calibration.focus
        if winner is None and search_core and not report["truncated"]:
            winner = _search_core(
                calibration, report, local_plans, max_variants - len(plans), exhaustive
            )
        if winner is None:
            report["reason"] = (
                "budget exhausted" if report["truncated"] else "no verified region"
            )
            return net, report
        del calibration, gold
        for sample in holdouts:
            probe = _Probe(net, sample, stress, loss_reduction, tolerance, loss_weights)
            gold, control = probe.reference()
            entry = dict(reference=control, verified=False)
            report["holdouts"].append(entry)
            if control["verified"]:
                if winner:
                    _, probe.layout = probe.step(_copy_model(net), False)
                entry.update(probe.trial(winner, gold))
            if not entry["verified"]:
                report["reason"] = "holdout failed"
                return net, report
        report.update(
            verified=True,
            status="promoted" if winner else "baseline",
            selected=[r.describe(net) for r in winner],
        )
        _install(net, winner)
        report["selected_program"] = program_signature(net)
        return net, report
