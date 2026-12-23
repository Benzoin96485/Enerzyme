"""Offline rounding analysis of a fixed CPU energy and force evaluation.

The optional Arb interpreter uses the actual forward and coordinate VJP
dataflow. Its reference treats stored parameters and tables as exact.
"""

from collections import Counter
from hashlib import sha256
from math import inf, isfinite, nextafter

import torch


class _ReportOverflow(ValueError):
    """A finite Arb enclosure is too wide for a binary64 report."""


def _upper(x):
    from flint import arb

    hi = x.upper()
    value = float(hi)
    if arb(value) < hi:
        value = nextafter(value, inf)
    if value == inf and hi.is_finite():
        raise _ReportOverflow("Finite error enclosure exceeds the reporting range. Increase reference precision.")
    if not isfinite(value) or value < 0:
        raise ValueError("Expected a finite error enclosure.")
    return value


def _lower(x):
    from flint import arb

    lo = x.lower()
    value = float(lo)
    return max(0., nextafter(value, 0.) if arb(value) > lo else value)


def _compare(reference, candidate, *, observed=False):
    from flint import arb

    if reference.shape != candidate.shape:
        raise ValueError("Different reference and execution shapes.")
    delta = [x - y for x, y in zip(reference.flat, candidate.flat, strict=True)]

    def norm(values):
        return sum((x*x for x in values), arb(0)).sqrt()

    upper = [d.abs_upper() for d in delta]
    result = dict(max_abs=max(map(_upper, upper), default=0.), frobenius=_upper(norm(upper)))
    if observed:
        # A wide reference ball is uncertainty in the analysis itself.
        # Report both ends so that an upper bound is never read as a measured gap.
        lower = [d.abs_lower() for d in delta]
        result.update(max_abs_lower=max(map(_lower, lower), default=0.),
                      frobenius_lower=_lower(norm(lower)),
                      reference_radius=_upper(norm(x.rad()+y.rad() for x, y in zip(
                          reference.flat, candidate.flat, strict=True))))
    return result


def _check_observation(interval, result):
    from .fx import balls

    if any(not x.contains(y) for x, y in zip(interval.flat, balls(result).flat, strict=True)):
        raise ValueError("The observed output contradicts the assumed rounding model.")


def _capture(model, data):
    from .choices import fix_choices
    from .trace import _replay_difference, capture_aten

    def evaluate(x):
        out = model(dict(data, Ra=x))
        return out["E"], out["Fa"]

    x = data["Ra"].detach().clone().requires_grad_()
    actual = tuple(t.detach().clone() for t in evaluate(x))
    graph = capture_aten(evaluate, x)
    # Retain writes even when their *return* is unused. In particular,
    # an in-place update to a slice can feed an entire residual block.
    graph.graph.eliminate_dead_code()
    graph.recompile()
    fix_choices(graph, x)
    replay = graph(x)
    if difference := _replay_difference(replay, actual):
        raise ValueError(f"The captured graph changed the energy or force. {difference} "
                         "Check repeated evaluations, including the first call to any JIT kernels.")
    return graph, actual


def _saved_forward(graph, inputs, actual, *, caps=None):
    """Freeze only the live operands of the coordinate VJP at its unit seed."""
    import numpy as np
    from flint import arb
    from torch.fx.node import map_aggregate
    from .fx import Interpreter, balls
    from .groups import empty_maximum

    from .trace import _replay_difference, vjp_seed

    nodes = list(graph.graph.nodes)
    seed = vjp_seed(graph)
    saved = dict.fromkeys(nodes[:nodes.index(seed)])
    replay = None

    def store(t):
        if not torch.is_tensor(t):
            return t
        value = balls(t)
        # A write through a saved alias would invalidate this cut.
        value.flags.writeable = False
        return value

    class Capture(torch.fx.Interpreter):
        def run_node(self, node):
            nonlocal replay
            if node is seed:
                for key, value in self.env.items():
                    if key.target == torch.ops.aten.new_full.default and key.args[2] == -np.inf:
                        if replay is None:
                            replay = Interpreter(graph, inputs.dtype, None)
                        if (key in replay.mutated or not empty_maximum(key, replay.comparisons)
                                or not torch.isneginf(value).all()):
                            raise ValueError("Unverified nonfinite saved operand.")
                        saved[key] = np.full(tuple(value.shape), arb.neg_inf(), dtype=object)
                        saved[key].flags.writeable = False
                    else:
                        saved[key] = map_aggregate(value, store)
            result = super().run_node(node)
            if caps is not None and node not in saved:
                caps.observe(node, result)
            return result

    y = Capture(graph).run(inputs.detach().clone().requires_grad_())
    if difference := _replay_difference(y, actual):
        raise ValueError(f"Saving forward operands changed the executed VJP. {difference}")
    return saved


def _observation(ideal, candidate, actual):
    item = _compare(ideal, candidate, observed=True)
    # A resolution diagnostic, never used to shrink either endpoint.
    scale = max(1., float(actual.abs().max())) if actual.numel() else 1.
    item["resolved"] = item["reference_radius"] <= max(
        .01*item["frobenius_lower"], scale*torch.finfo(actual.dtype).eps**2)
    return item


def _measure(reference, values, *, reverse_only=False):
    from .fx import balls

    result = {}
    for field, ideal, actual in zip(("E", "Fa"), reference, values, strict=True):
        if reverse_only:
            if field == "E":
                continue
            field = "reverse_Fa"
        result[field] = _observation(ideal, balls(actual), actual)
    return result


def _reference(graph, inputs, actual, bits, limit, comparison, *, saved=None, caps=None):
    """Do not mistake a wide real reference for a large observed error."""
    from flint import ctx
    from .fx import Interpreter

    attempts = []
    dtype = actual[1].dtype
    while True:
        with ctx.workprec(bits):
            exact = caps.reference(graph, dtype) if caps is not None else Interpreter(graph, dtype, None)
            try:
                reference = (exact.run(inputs.copy()) if saved is None
                             else exact.run(initial_env=saved.copy()))
                observed = _measure(reference, actual, reverse_only=saved is not None)
                additional = [_measure(reference, values) for values in comparison]
                signs = None
                if (saved is None and exact.ambiguous_sign
                        and any(not v["resolved"] for group in (observed, *additional) for v in group.values())):
                    from .signs import refine_signs

                    reference, signs = refine_signs(graph, dtype, inputs, reference)
                    signs["initial_radius"] = {k: v["reference_radius"] for k, v in observed.items()}
                    observed = _measure(reference, actual)
                    additional = [_measure(reference, values) for values in comparison]
            except _ReportOverflow:
                if bits == limit:
                    raise
                attempts.append(dict(bits=bits, reason="finite_enclosure_outside_reporting_range"))
                bits = min(limit, bits + max(64, bits//2))
                continue
            attempts.append(dict(bits=bits, radius={k: x["reference_radius"] for k, x in observed.items()}))
            if signs is not None:
                attempts[-1]["sign_cancellation"] = signs
            if bits == limit or all(x["resolved"] for group in [observed, *additional] for x in group.values()):
                def sites(nodes):
                    return sorted(n.name for n in nodes if saved is None or n not in saved)

                info = dict(bits=bits, attempts=attempts, max_bits=limit,
                            periodic_angles=sites(exact.periodic),
                            verified_maximum_masks=exact.verified_masks,
                            reduced_guards=exact.reduced_guards,
                            cosine_guards=exact.cosine_guards, zero_residuals=exact.zero_residuals,
                            fixed_grids=sites(exact.grids), complex_pairs=sites(exact.complex_nodes),
                            masked_ratios=sites(exact.masked_ratios), fp64_tables=sites(exact.wide_tables),
                            fp64_reductions=sites(exact.wide_reductions),
                            fp64_promotions=sites(exact.wide_promotions),
                            explicit_casts={n.name: str(t) for n, t in exact.casts.items()
                                            if saved is None or n not in saved},
                            stored_casts=sites(exact.tables))
                return reference, observed, info, additional
        bits = min(limit, bits + max(64, bits//2))


def _reverse_bound(envelope, forward):
    from flint import arb

    if forward is None:
        return dict(status="conditional_on_saved_forward", reverse=envelope)
    combined = {k: _upper(arb(value) + forward[k]) for k, value in envelope.items()}
    return dict(status="conditional_on_saved_forward", reverse=envelope, Fa=combined)


def _transfer(graph, saved, actual, units, forward, frozen, *, caps=None, block_size=None):
    from flint import arb
    from .fx import balls
    from .transfer import Transfer

    analysis = Transfer(graph, actual.dtype, units, caps=caps, block_size=block_size)
    _, active = analysis.run(initial_env=saved.copy())
    intervals, radii, contributions = analysis.reverse(active)
    _check_observation(intervals, actual)
    for a, b, r in zip(balls(actual).flat, frozen.flat, radii.flat, strict=True):
        if (a-b).abs_lower() > r.upper():
            raise ValueError("The observed VJP contradicts the signed error model.")
    envelope = dict(max_abs=max(map(_upper, radii.flat), default=0.),
                    frobenius=_upper(sum((r*r for r in radii.flat), arb(0)).sqrt()))
    items = sorted(((name, _upper(cost)) for name, cost in contributions.items()), key=lambda p: -p[1])
    report = dict(**_reverse_bound(envelope, forward), sites=len(analysis.tape.entries), slots=analysis.tape.size-1,
                  dual_remainder_l1=_upper(analysis.tape.dual_remainder),
                  norm_refinements=analysis.refinements, largest_l1_contributions=dict(items[:10]))
    if analysis.joint is not None:
        report["ellipsoids"] = analysis.joint.stats()
    if caps is not None:
        report.update(status="conditional_on_saved_forward_and_adjoint_caps",
                      assumption="Internal VJP outputs stay within the listed absolute component caps. "
                                 "The caps use this run and its real saved-operand replay.",
                      internal_caps=caps.applied)
    return report


def _joint_bounds(rounded, reference, actual, simulated, bounds):
    """Intersect direct and signed bounds only after checking both against observation."""
    from flint import arb
    from .fx import balls

    result = dict(status="conditional")
    detail = dict(interval=bounds, signed={}, largest_l1_contributions={}, dual_remainder_l1={},
                  diameter_slots=sum(int(mask.sum()) for mask in rounded.tape.stops.values()),
                  sites=len(rounded.tape.entries), slots=rounded.tape.size-1)
    for k, ref, output, trace in zip(("E", "Fa"), reference, actual, simulated, strict=True):
        radii, charges = rounded.reverse(trace)
        for a, b, r in zip(balls(output).flat, ref.flat, radii.flat, strict=True):
            if (a-b).abs_lower() > r.upper():
                raise ValueError(f"The observed {k} contradicts the signed joint rounding model.")
        signed = dict(max_abs=max(map(_upper, radii.flat), default=0.),
                      frobenius=_upper(sum((r*r for r in radii.flat), arb(0)).sqrt()))
        detail["signed"][k] = signed
        detail["dual_remainder_l1"][k] = _upper(rounded.tape.dual_remainder)
        items = sorted(((name, _upper(cost)) for name, cost in charges.items()), key=lambda p: -p[1])
        detail["largest_l1_contributions"][k] = dict(items[:10])
        result[k] = {metric: min(value, bounds[k][metric]) for metric, value in signed.items()}
    return dict(result, joint_transfer=detail)


def _reverse_bounds(graph, x, actual, saved, frozen, caps, elementary_units, split, *,
                    adjoint_transfer, adjoint_block_size):
    """Only a complete real replay permits adding the saved-operand error."""
    from .fx import Interpreter

    forward = split.get("forward")
    if elementary_units is not None:
        try:
            _, propagated = Interpreter(graph, x.dtype, elementary_units).run(initial_env=saved.copy())
            _check_observation(propagated, actual[1])
            envelope = _compare(frozen, propagated)
            split["propagated"] = _reverse_bound(envelope, forward)
        except ValueError as error:
            split["propagated"] = dict(status="unknown", reason=str(error).splitlines()[0])
    for name, enabled, conditions in (("transfer", adjoint_transfer, None),
                                       ("capped_transfer", caps is not None, caps)):
        if not enabled:
            continue
        try:
            split[name] = _transfer(graph, saved, actual[1], elementary_units, forward, frozen,
                                    caps=conditions, block_size=adjoint_block_size)
        except ValueError as error:
            split[name] = dict(status="unknown", reason=str(error).splitlines()[0])


def _split(graph, x, actual, report, reference, elementary_units, *,
           max_reference_bits, adjoint_transfer, adjoint_caps, adjoint_block_size):
    """Measure the reverse pass at saved operands, optionally with a real forward reference."""
    from flint import ctx
    from .fx import Interpreter, balls
    from .transfer import AdjointCaps

    caps = AdjointCaps(graph) if adjoint_caps else None
    saved = _saved_forward(graph, x, actual, caps=caps)
    if reference is None:
        (_, frozen), observed, info, _ = _reference(
            graph, None, actual, report["bits"], max_reference_bits, (), saved=saved, caps=caps)
        report.update(observed=observed, real_reference=info)
        split = dict(reverse=observed["reverse_Fa"])
    else:
        with ctx.workprec(report["real_reference"]["bits"]):
            exact = caps.reference(graph, x.dtype) if caps is not None else Interpreter(graph, x.dtype, None)
            _, frozen = exact.run(initial_env=saved.copy())
            split = dict(forward=_observation(reference[1], frozen, actual[1]),
                         reverse=_observation(frozen, balls(actual[1]), actual[1]))
    _reverse_bounds(graph, x, actual, saved, frozen, caps, elementary_units, split,
                    adjoint_transfer=adjoint_transfer, adjoint_block_size=adjoint_block_size)
    return split


def _operand_formats(model, data):
    """Check stored operands and identify optional mixed graph inputs."""
    dtype = data["Ra"].dtype
    marker = getattr(model, "_precision_after_geometry", None)
    wide = getattr(model, "precision_input_dtype", None) == torch.float64
    policy, prefix = None, set()
    tensors = (*model.parameters(), *model.buffers())
    if marker is not None and marker.dtype == torch.float32:
        from ...precision_regions import geometry_boundary

        if dtype != torch.float64 or not wide or not geometry_boundary(model):
            raise ValueError("Expected an explicit FP64 geometry boundary with FP64 graph inputs.")
        first = model.pre_sequence[0]
        prefix = {id(t) for t in (*first.parameters(), *first.buffers())}
        policy = "fp32_fp64_geometry"
    elif marker is None and wide and any(t.dtype == torch.float32 for t in tensors):
        if dtype != torch.float64:
            raise ValueError("Expected FP64 inputs for the wide-input policy.")
        policy = "fp32_fp64_inputs"
    for t in tensors:
        expected = torch.float32 if policy and id(t) not in prefix else dtype
        if t.is_floating_point() and (t.dtype != expected or t.device.type != "cpu"):
            raise ValueError("Mixed input, table or parameter precision.")
    if any(t.is_floating_point() and (t.dtype != dtype or t.device.type != "cpu")
           for t in data.values() if torch.is_tensor(t)):
        raise ValueError("Mixed input, table or parameter precision.")
    return policy


def analyze_roundoff(model, data, *, bits=320, elementary_units=None, split_vjp=False,
                     adjoint_transfer=False, adjoint_caps=False, adjoint_block_size=None,
                     joint_block_size=None, max_reference_bits=None, compare_device=None,
                     compare_repeats=None, compare_fp64=False, fp64_mode="model", reverse_only=False):
    """Enclose discrepancies from the real ATen program at a single input.

    By default compare only the observed outputs with the real reference.
    Supply a positive integer elementary-function error budget in units of
    roundoff for a second, conditional propagation. Unresolved guards or
    unsupported instructions stop that analysis. If needed the reference
    can retry up to twice the initial bits. Mixed input policies charge
    explicit narrowing and check the format of each ATen operation.
    Implicit narrowing is unsupported. Set max_reference_bits=bits for
    a fixed analysis budget. Adjoint transfer implies split_vjp and adds
    a signed pullback of the individual rounding radii. Adjoint caps
    request a separate posterior bound assuming the recorded internal
    adjoint magnitudes. Both transfer modes require elementary_units.
    A positive adjoint_block_size up to 256 turns on signed transfer
    with directional enclosures across that many adjacent channels.
    joint_block_size applies directional and signed bounds across both
    passes without a saved-forward cut or posterior caps.
    With reverse_only, freeze the observed live forward operands and
    enclose only the arithmetic of the executed coordinate VJP. This
    needs a forward evaluation but no real forward interpretation.
    It yields no energy or total force error and no device comparison.
    compare_device evaluates a separate copy on CPU or CUDA. Its
    compare_repeats outputs (one by default) are measurements relative
    to the CPU trace. Conditional bounds apply to the CPU graph only.
    With compare_fp64, measure a promoted run and enclose its discrepancy
    from the real CPU trace. This discrepancy bounds the possible error
    of using the measured FP64 difference as a proxy on this input.
    Use fp64_mode="trace" to replay the same ATen graph with the
    original literal precision instead of calling a promoted module.
    """
    from flint import ctx
    from ...precision_identity import numerical_target
    from ..precision_report import _fixed_execution
    from .fx import Interpreter, balls

    if type(bits) is not int or bits < 80:
        raise ValueError("Use at least 80 bits of working precision.")
    if max_reference_bits is None:
        max_reference_bits = 2*bits
    if type(max_reference_bits) is not int or max_reference_bits < bits:
        raise ValueError("max_reference_bits must be an integer at least as large as bits.")
    if not all(type(flag) is bool for flag in (split_vjp, adjoint_transfer, adjoint_caps, compare_fp64, reverse_only)):
        raise ValueError("split_vjp, adjoint_transfer, adjoint_caps, compare_fp64 and reverse_only must be booleans.")
    if reverse_only and (split_vjp or joint_block_size is not None or compare_fp64
                         or compare_device is not None or compare_repeats is not None):
        raise ValueError("reverse_only cannot include split_vjp, joint bounds or comparisons.")
    if fp64_mode not in ("model", "trace") or (fp64_mode == "trace" and not compare_fp64):
        raise ValueError("Use fp64_mode='model' or enable compare_fp64 with fp64_mode='trace'.")
    for label, size in (("adjoint_block_size", adjoint_block_size), ("joint_block_size", joint_block_size)):
        if size is not None and (type(size) is not int or not 1 <= size <= 256):
            raise ValueError(f"{label} must be an integer from 1 to 256.")
    adjoint_transfer = adjoint_transfer or adjoint_block_size is not None
    if (adjoint_transfer or adjoint_caps or joint_block_size) and elementary_units is None:
        raise ValueError("Signed transfer requires elementary_units.")
    if elementary_units is not None and (type(elementary_units) is not int or elementary_units <= 0):
        raise ValueError("Expected a positive integer elementary error budget.")
    x = data["Ra"]
    if (x.dtype not in (torch.float32, torch.float64) or x.device.type != "cpu"
            or any(m.training for m in model.modules()) or torch.is_autocast_enabled("cpu")
            or torch.compiler.is_compiling() or not torch.is_grad_enabled()):
        raise ValueError("Expected eager CPU FP32 or FP64 evaluation with gradients and no autocast.")
    mixed = _operand_formats(model, data)
    comparison = ()
    if compare_device is not None:
        from .device import execute, summarize

        info, comparison = execute(model, data, compare_device, compare_repeats)
    elif compare_repeats is not None:
        raise ValueError("compare_repeats requires compare_device.")
    extra = list(comparison)
    with _fixed_execution(models=(model,)):
        graph, actual = _capture(model, data)
        if mixed:
            graph.meta["mixed_policy"] = mixed
        energy_dtype = actual[0].dtype
        allowed = {torch.float32} if mixed else {x.dtype}
        if mixed == "fp32_fp64_inputs":
            allowed.add(torch.float64)
        if energy_dtype not in allowed or actual[1].dtype != x.dtype:
            raise ValueError("Mixed output precision.")
        if any(energy.dtype != energy_dtype for energy, _ in comparison):
            raise ValueError("Device execution changed the energy format.")
        if compare_fp64:
            from .device import gap, promoted_observation

            if fp64_mode == "trace":
                from .trace import replay

                control, promoted = replay(graph, x, actual)
            else:
                control, promoted = promoted_observation(model, data)
            extra.append(promoted)
    nodes = list(graph.graph.nodes)
    if reverse_only:
        from .trace import vjp_seed

        nodes = nodes[nodes.index(vjp_seed(graph)):]
    operations = Counter(str(n.target) for n in nodes if n.op == "call_function")
    report = dict(scope="fixed_coordinate_ad", dtype=str(x.dtype), bits=bits, target=numerical_target(x.device),
                  torch=str(torch.__version__), device=str(x.device), operations=dict(operations),
                  aten_code_sha256=sha256(graph.code.encode()).hexdigest(),
                  stored_inputs="exact_dyadic", graph="ATen forward and executed coordinate VJP",
                  control="Fixed trace, input indices, charts and Python branches.",
                  arithmetic=dict(accumulation=str(x.dtype), reduction="any binary tree",
                                  reduction_bound="total and positive/negative subtree masses",
                                  local_format="FP64 regions allowed inside FP32 with exact widening "
                                               "at recorded binary operations. Round on return to FP32.",
                                  fma="optional inside dot products", reassociation="reductions only",
                                  powers="successive products for integer exponents 1..16, "
                                         "positive-base elementary power otherwise",
                                  absolute_elementary_scales=dict(sinc=1, gelu_cdf=1, gelu_slope=2),
                                  subnormals="gradual", elementary_units=elementary_units))
    if mixed:
        from ..precision_report import _dtypes

        report.update(_dtypes(model, (x.device, x.dtype)), output_dtypes=dict(E=str(energy_dtype), Fa=str(x.dtype)))
        description = ("FP64 geometry with FP32 body." if mixed == "fp32_fp64_geometry" else
                       "FP64 inputs with FP32 storage. Eligible real binary operations widen exactly.")
        report["arithmetic"].update(
            accumulation="operator dtype", input_policy=mixed,
            local_format=description + " Explicit downcasts round in FP32. "
                         "The real replay starts before graph input conversions.")
    if "fixed_choices" in graph.meta:
        from .choices import SCOPE

        report["fixed_choices"] = graph.meta["fixed_choices"]
        report["control"] += " " + SCOPE
    with ctx.workprec(bits):
        if reverse_only:
            report.update(scope="saved_forward_vjp", graph="ATen coordinate VJP from its unit seed")
            report["control"] += (" Fixed observed forward operands. No energy or total force bound. "
                                  "The CPU arithmetic model applies only after the cut.")
            report["saved_forward"] = _split(
                graph, x, actual, report, None, elementary_units, max_reference_bits=max_reference_bits,
                adjoint_transfer=adjoint_transfer, adjoint_caps=adjoint_caps, adjoint_block_size=adjoint_block_size)
        else:
            inputs = balls(x)
            reference, report["observed"], report["real_reference"], additional = _reference(
                graph, inputs, actual, bits, max_reference_bits, extra)
        if report["real_reference"]["complex_pairs"]:
            report["arithmetic"]["complex"] = (
                "Real pairs. Use four real products or dot products and two sums for multiplication, "
                "componentwise division by real scalars, elementary complex magnitude and phase.")
        if reverse_only:
            return report
        if compare_fp64:
            # Reverse triangle inequality for both output norms. The
            # unknown real result is the original CPU trace at this pose.
            discrepancy = additional.pop()
            report["fp64_control"] = dict(
                control, mode=fp64_mode, vs_cpu=gap(actual, promoted), vs_real=discrepancy,
                scope="Recorded FP64 comparison. The FP64 gap to the real CPU trace bounds the absolute "
                      "error of this proxy on this pose only.",
                status="observed" if all(v["resolved"] for v in discrepancy.values()) else "undetermined",
            )
        if comparison:
            report["comparison"] = summarize(info, comparison, actual, additional)
        if elementary_units is not None:
            if joint_block_size is not None:
                from .joint import Joint

                rounded = Joint(graph, x.dtype, elementary_units, joint_block_size)
            else:
                rounded = Interpreter(graph, x.dtype, elementary_units)
            try:
                simulated = rounded.run(inputs.copy())
                for interval, result in zip(simulated, actual, strict=True):
                    _check_observation(interval, result)
                bounds = {k: _compare(y, z) for k, y, z in zip(("E", "Fa"), reference, simulated, strict=True)}
                report["propagated"] = (_joint_bounds(rounded, reference, actual, simulated, bounds)
                                        if joint_block_size else dict(status="conditional", **bounds))
            except ValueError as error:
                report["propagated"] = dict(status="unknown", reason=str(error).splitlines()[0])
            if joint_block_size:
                report["propagated"]["ellipsoids"] = rounded.joint.stats()
                report["propagated"]["regularized_lengths"] = rounded.lengths.sites
                report["propagated"]["selection_hulls"] = rounded.selection_hulls
            report["propagated"]["softplus_hulls"] = rounded.softplus_hulls
            report["propagated"]["verified_maximum_masks"] = rounded.verified_masks
            report["propagated"]["reduced_guards"] = rounded.reduced_guards
            report["propagated"]["zero_residuals"] = rounded.zero_residuals
            report["propagated"]["winner_floors"] = sorted(n.name for n in rounded.winner_floors)
            report["propagated"]["weighted_norms"] = rounded.norm_caps
            report["propagated"]["row_scale_refinements"] = rounded.scales.tightened
            report["propagated"]["correlated_products"] = rounded.scales.products
            report["propagated"]["recomputed_norms"] = rounded.recomputed_norms
        if split_vjp or adjoint_transfer or adjoint_caps:
            try:
                report["saved_forward"] = _split(
                    graph, x, actual, report, reference, elementary_units, max_reference_bits=max_reference_bits,
                    adjoint_transfer=adjoint_transfer, adjoint_caps=adjoint_caps, adjoint_block_size=adjoint_block_size)
            except ValueError as error:
                # A failed extra cut does not invalidate the complete trace.
                report["saved_forward"] = dict(status="unknown", reason=str(error).splitlines()[0])
    return report
