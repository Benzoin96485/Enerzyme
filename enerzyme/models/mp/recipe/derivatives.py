"""First-coordinate-derivative contracts for a built potential.

These rules describe the source AD program, under the same faithful lowering
assumption as the symmetry checker. A primal symmetry proof can erase internal
grid nodes. A derivative audit must visit the actual operands of those nodes.
"""

from .spherical_symmetry import GRID_MAPS, GRIDS
from .symmetry import ACTIONS


# A symmetry rule alone says nothing about the VJP. Admit reviewed operations
# by name, including the standard layer implementations checked by _Pipeline.
# The calculus is local to a smooth branch (fixed indices, masks and charts).
_CHAIN = frozenset("""
    model_input initial input feature ReadoutHead RandomAtomEmbedding OneHotAtomEmbedding
    DistanceLayer RangeSeparationLayer GaussianRBFLayer BesselRBFLayer EdgeEnvelopeLayer
    AtomicAffineLayer ChargeConservationLayer ElectrostaticEnergyLayer GrimmeD3EnergyLayer
    SimpleReadout EnergyReduceLayer PENNeRadialLayer VirtualSiteEmbeddingLayer
    VirtualSiteReadoutLayer SoftenedDispersionEnergyLayer
    PathRadialLayer HierachicalReadout BOTNetEnergyReadout
    incoming outgoing sum_triplets bilinear
    irreps_harmonics irreps_linear irreps_tp irreps_fc irreps_gate irreps_rms_norm
    add sub mul divide scale split split_widths concat norm dot linear linear_no_bias
    silu tanh gelu sigmoid shifted_softplus smooth_leaky_relu power_window windowed_sine
    sender receiver sum_receiver sum_sender mean_receiver transport_sum repeat_channels
    pair_distance site_vectors species_select species radial_mlp species_gates expert_sum
    degree degree_gate rotate rotate_inv head_mul head_norm head_score sphere_norm
    sphere_seed so2_linear so3_linear s2_grid s2_project s2_swiglu zonal_seed
    selection index_add_receiver replace_scalar so2_modulate
    rotate_transpose so2_complex so2_merge so2_split sphere_gate
    CloudReadout anchor_attention attention_projection bond_projection cloud_features
    cloud_filters cloud_moments cloud_norm cloud_pairs cloud_radial cloud_shape cloud_sum
    gaussian_overlap gaussian_shells intra_cloud message_projection move_cloud restore_edges
    scalar_memory vector_memory
""".split())
_SWITCHES = {
    "range", "spin_cap", "spin_frame", "biknn", "fragment", "cloud_pairs",
    "rotate", "lift", "edge_frame", "ewald", "drude",
}


def _contract(node):
    op, rule = node["operation"], node["rule"]
    options = node.get("literal") or {}
    if op == "DrudeEnergyLayer" and rule == "drude":
        if not options["polarization"]:
            return
        return "fixed_state", (
            "The relaxed sites are solved outside AD. Prove stationarity for the differentiated energy "
            "or account for the full response of the finite iteration and any adjoint correction."
        )
    if op == "spin_convolution":
        return "detached_interpolation", (
            "The bilinear interpolation weights are detached. Prove their omitted coordinate response vanishes."
        )
    if op in ("attention", "softmax_receiver") and rule in ("attention", "softmax"):
        graph = options.get("normalization") == "graph_softmax"
        if options.get("normalization") == "dpa4":
            return "unreviewed", "The envelope and detached normalization scale need their own VJP rule."
        detached = options.get("detach_max", op == "attention")
        eps = options.get("eps", 1e-16 if graph else 0)
        if detached and (eps or options.get("clamp_min")):
            return "detached_max", (
                "A detached segment maximum co-transforms as a scalar. Its shift need not cancel with "
                "a denominator epsilon or active clamp. Prove the omitted chain term vanishes."
            )
        return
    # Sampling is a linear map even when the symmetry proof uses a separate
    # composite quadrature rule or leaves the angular action unresolved.
    grid = op in GRIDS or (op in GRID_MAPS and node["port"]["irrep"].startswith("grid:"))
    if op not in _CHAIN or (rule is None and not grid):
        return "unreviewed", f"No first-derivative contract for this {op} implementation."


def _live(values, roots):
    pending, seen = list(roots), set()
    while pending:
        key = pending.pop()
        if key not in seen:
            seen.add(key)
            pending.extend(values[key]["inputs"])
    return sorted(seen)


def analyze_derivatives(report):
    """Separate final wiring, source reverse-mode covariance and true gradients."""
    outputs = report["outputs"]
    result = dict(
        scope="source_coordinate_ad", force_binding="unknown", gradient_consistency="unknown",
        force_equivariance=dict.fromkeys(ACTIONS, "unknown"),
        continuity=dict(status="unknown", sites=[]), diagnostics=[],
        assumptions=[
            "First coordinate derivatives of each energy column on an open differentiable branch. "
            "Indices, masks, cutoffs and frame charts stay on corresponding branches. No detached polar charts.",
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
    live = _live(values, [energy])
    result["energy_inputs_checked"] = len(live)
    problems = result["diagnostics"]
    for key in live:
        node = values[key]
        if node["rule"] in _SWITCHES:
            result["continuity"]["sites"].append(key)
        issue = _contract(node)
        if issue:
            kind, reason = issue
            problems.append(dict(value=key, location=node["location"], operation=node["operation"],
                                 kind=kind, reason=reason))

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
