"""First-coordinate-derivative contracts for a built potential.

These rules describe the source AD program, under the same faithful lowering
assumption as the symmetry checker. A primal symmetry proof can erase internal
grid nodes. A derivative audit must visit the actual operands of those nodes.
"""

from fractions import Fraction
from math import inf

from ....certification._dyadic import upper_float
from .contracts import grid_operand, node_contract
from .dependencies import dependencies, paths, trace
from .symmetry import ACTIONS


def softmax_shift_bound(epsilon, *, mass_lower):
    """Bound the omitted derivative per unit change in a segment maximum.

    Assume nonnegative shifted masses with sum D >= mass_lower. The
    edge L1 response is at most epsilon D / (D + epsilon)^2 before
    any post-normalization gains. A shifted null term counts toward D.
    """
    if any(type(x) not in (float, int) or not 0 <= x < inf for x in (epsilon, mass_lower)):
        raise ValueError("Expected finite nonnegative epsilon and shifted mass floor.")
    if epsilon == 0:
        return 0.0  # On the defined branch the shift cancels.
    eps = Fraction(epsilon)
    mass = max(eps, Fraction(mass_lower))
    return upper_float(eps*mass / (eps + mass)**2)


def maximum_response(node):
    """Local rank-one correction for a detached_max diagnostic."""
    options = node["literal"]
    mode = options.get("normalization", "softmax_receiver")
    graph = mode == "graph_softmax"
    # In ordinary softmax the maximizing active numerator is 1.
    # In graph softmax the maximum precedes exponential rescaling,
    # so its edge may carry zero weight or be dropped altogether.
    floor = 0 if graph else 1
    clamp = options.get("clamp_min")
    eps = options.get("eps", 1e-16 if graph else 0)
    if clamp is not None:
        bound = float(clamp >= floor)
    else:
        bound = softmax_shift_bound(eps, mass_lower=floor)
    return dict(scope="receiver_head", normalization=mode, epsilon=eps, clamp_min=clamp,
                maximum="active_logits_plus_log_window" if mode == "softmax" else "logits",
                shifted_null="null_mass" in options, mass_lower=floor, shift_l1_bound=bound,
                post_window=graph, assumptions="Nonnegative masses on a smooth branch. Per unit maximum "
                "derivative, before any final window or weight dropout. Empty or fully masked rows contribute zero.")


def _contract(node, *, live_spin=False):
    op, rule = node["operation"], node["rule"]
    options = node.get("literal") or {}
    contract = node_contract(node)
    method = contract.derivative if contract else "unreviewed"
    if method == "drude" and rule == "drude":
        if not options["polarization"]:
            return
        return "fixed_state", (
            "The relaxed sites are solved outside AD. Prove stationarity for the differentiated energy "
            "or account for the full response of the finite iteration and any adjoint correction."
        )
    if method == "spin" and rule == "spin":
        if live_spin:
            return
        return "detached_interpolation", (
            "The bilinear interpolation weights are detached. Prove their omitted coordinate response vanishes."
        )
    if method == "species" and rule == "scalar" and "ops" not in options:
        # Element selection is an integer permutation, not a function of
        # coordinates. A conditioned bank also differentiates its second input.
        return
    if method == "attention" and rule in ("attention", "softmax"):
        graph = options.get("normalization") == "graph_softmax"
        if options.get("normalization") == "dpa4":
            # eps belongs to the null mass, which shares the exponential
            # shift with every edge. No residual term survives the shift.
            return
        detached = options.get("detach_max", op == "attention")
        eps = options.get("eps", 1e-16 if graph else 0)
        if op == "softmax_receiver" and options.get("clamp_min", 1) < 1 and not eps:
            # Every nonempty unweighted segment contains exp(max-max)=1.
            return
        if detached and (eps or options.get("clamp_min")):
            return "detached_max", (
                "A detached segment maximum co-transforms as a scalar. Its shift need not cancel with "
                "a denominator epsilon or active clamp. Prove the omitted chain term vanishes."
            )
        return
    # Sampling is a linear map even when the symmetry proof uses a separate
    # composite quadrature rule or leaves the angular action unresolved.
    if method != "chain" or (rule is None and not grid_operand(node)):
        return "unreviewed", f"No first-derivative contract for this {op} implementation."


def _live(values, roots):
    return sorted(paths(values, roots))


def _scalar_cusp(key, node, values):
    """Find absolute values in the packed input, before any output offset."""
    options = node.get("literal") or {}
    if node["operation"] != "irreps_norm" or options.get("smoothing"):
        return
    from e3nn import o3

    source, = node["inputs"]
    layout = o3.Irreps(values[source]["port"]["irrep"].removeprefix("irreps:"))
    spans = [[s.start, s.stop] for (m, ir), s in zip(layout, layout.slices(), strict=True) if m and ir.l == 0]
    if spans:
        return dict(value=key, location=node["location"], source=source, operation=node["operation"],
                    input_slices=spans, threshold=-options.get("component_shift", 0.0))


def analyze_derivatives(report):
    """Separate final wiring, source reverse-mode covariance and true gradients."""
    outputs = report["outputs"]
    result = dict(
        scope="source_coordinate_ad", force_binding="unknown", gradient_consistency="unknown",
        force_equivariance=dict.fromkeys(ACTIONS, "unknown"),
        continuity=dict(status="unknown", sites=[]), diagnostics=[], fp32_reductions=[],
        assumptions=[
            "First coordinate derivatives of each energy column on an open differentiable branch. "
            "Indices, masks, cutoffs and frame charts stay on corresponding branches. Hold random draws fixed. "
            "One forward call with fixed incoming state. Differentiate current batch statistics in training, "
            "holding saved statistics fixed in evaluation.",
            "Use ordinary chain rules for the listed operations. Excludes floating point, custom execution "
            "kernels, mixed training derivatives and matching across switching surfaces.",
        ],
    )
    if not {"E", "Fa"} <= outputs.keys():
        result["reason"] = report.get("unsupported", "Both a reduced energy and a ForceLayer are required.")
        return result
    values = report["values"]
    energy, force = (outputs[k]["inputs"][0] for k in ("E", "Fa"))
    if (values[energy]["rule"] != "energy" or values[force]["rule"] != "force"
            or set(values[force]["inputs"]) != {energy, "input.Ra"}):
        result["reason"] = "Fa must differentiate the final E with respect to the original Ra."
        return result

    result["force_binding"] = "certified"
    successor = paths(values, [energy])
    live = sorted(successor)
    fixed = sorted(k for k in report.get("embedding_inputs", {}) if f"input.{k}" in live)
    if fixed:
        result["assumptions"].append(
            f"Partial derivatives at fixed {', '.join(fixed)}. If these inputs depend on coordinates or strain, "
            "their chain-rule terms are outside this contract."
        )
    result["energy_inputs_checked"] = len(live)
    flow = dependencies(values, successor)
    pullback = paths(flow, [energy], through="data")
    result["coordinate_activity"] = {key: row["activity"] for key, row in flow.items()}
    problems = result["diagnostics"]
    live_spin = bool(report.get("graph", {}).get("spin_grid", {}).get("angular_smoothing"))
    for key in live:
        node = values[key]
        options = node.get("literal") or {}
        focus = node["operation"] == "attention" and options.get("normalization") == "dpa4"
        if focus or node["operation"] == "degree_rms":
            result["fp32_reductions"].append(key)
        if "axial" in flow[key]["branch_conditions"]:
            result["continuity"].setdefault("axial_cusps", []).append(key)
        cusp = result["coordinate_activity"][key] == "tracked" and _scalar_cusp(key, node, values)
        if cusp:
            result["continuity"].setdefault("scalar_cusps", []).append(cusp)
        if cusp or flow[key]["branch_conditions"] or flow[key]["domain_conditions"]:
            result["continuity"]["sites"].append(key)
        issue = _contract(node, live_spin=live_spin)
        # A detached response used only to choose a branch cannot enter
        # its pullback. Preserve the branch condition and unknown contracts.
        if issue and (key in pullback or issue[0] == "unreviewed"):
            kind, reason = issue
            diagnostic = dict(value=key, location=node["location"], operation=node["operation"],
                              kind=kind, reason=reason, trace=trace(pullback if key in pullback else successor, key))
            if kind == "detached_max":
                diagnostic["max_response"] = maximum_response(node)
            problems.append(diagnostic)

    if result["continuity"].get("axial_cusps"):
        result["assumptions"].append(
            "Exclude zero axial projections at unsmoothed absolute values unless the composite "
            "derivative there exists and agrees with the selected pullback. Check planar geometries."
        )
    if result["continuity"].get("scalar_cusps"):
        result["assumptions"].append(
            "Check unsmoothed scalar lengths where the shifted input crosses zero. "
            "A sign change can alter forces even on a fixed graph unless the composite cancels it."
        )
    kinds = {issue["kind"] for issue in problems}
    if not kinds:
        result["gradient_consistency"] = "certified"
    elif kinds <= {"detached_max", "fixed_state", "detached_interpolation"}:
        result["gradient_consistency"] = "conditional"
    if kinds <= {"detached_max"}:
        # Differentiate the equivariant program with each segment maximum
        # treated as an independent, reindexed scalar. Substitute the actual
        # maxima after taking the partial. This does not prove a total gradient.
        result["force_equivariance"] = dict(outputs["Fa"]["checks"])
    if report.get("periodic"):
        result["assumptions"].append(
            "Keep the directed real images and integer reciprocal modes fixed in a nonsingular cell. "
            "Differentiate the reciprocal vectors, absolute volume, phases, charge response and image distances."
        )
        if report["periodic"]["stress"] and "stress" in outputs:
            leaves = ("input.Ra", "input.cell", "input.offsets")
            stress = values[outputs["stress"]["inputs"][0]]
            if stress["rule"] == "stress" and stress["inputs"] == [energy, force, *leaves]:
                result["stress"] = dict(
                    deformation="right", leaves=list(leaves), gradient_consistency=result["gradient_consistency"],
                    activity={k: v["activity"] for k, v in dependencies(values, successor, leaves).items()},
                )
    return result


def require_gradient_consistency(report):
    """Reject unknown wiring and additional derivative premises, independently of symmetry."""
    result = report.get("derivatives", {})
    if result.get("gradient_consistency") == "certified":
        return
    if result.get("diagnostics"):
        issue = result["diagnostics"][0]
        reason = f"{issue['location']} ({issue['operation']}) — {issue['reason']}"
    else:
        reason = result.get("reason", "Expected a built model with a derivative report.")
    raise ValueError(f"Gradient consistency {result.get('gradient_consistency', 'unknown')}: {reason}")
