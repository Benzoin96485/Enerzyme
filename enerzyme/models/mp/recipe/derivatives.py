"""First-coordinate-derivative contracts for a built potential.

These rules describe the source AD program, under the same faithful lowering
assumption as the symmetry checker. A primal symmetry proof can erase internal
grid nodes. A derivative audit must visit the actual operands of those nodes.
"""

from fractions import Fraction
from math import inf

from ....certification._dyadic import upper_float
from .spherical_symmetry import GRID_MAPS, GRIDS
from .symmetry import ACTIONS


# A symmetry rule alone says nothing about the VJP. Admit reviewed operations
# by name, including the standard layer implementations checked by _Pipeline.
# The calculus is local to a smooth branch (fixed indices, masks and charts).
_CHAIN = frozenset("""
    PairChemicalRadialLayer EdgeReadout EdgeEnergyReduceLayer GRACERadialLayer GRACEEnergyReadout
    weighted_channels channel_product degree_mix degree_modulate degree_scalars species_linear sparse_cg
    group_sparse_cg roll_channels
    model_input initial input feature ReadoutHead RandomAtomEmbedding OneHotAtomEmbedding
    XPaiNNEmbeddingLayer XPaiNNHead
    ScalarDenseEmbedding ScalarResidualMLPEmbedding GraphScalarBroadcastEmbedding
    NuclearEmbedding ElectronicEmbedding AtomicStateEmbeddingLayer ChargeSpinEmbeddingLayer GatherAtomEmbedding
    ZBLRepulsionEnergyLayer ScreenedZBLRepulsionEnergyLayer StandardZBLRepulsionEnergyLayer
    HirshfeldReadout TSQDODispersionEnergyLayer FACTORadialLayer FACTOEnergyReadout FACTOAtomEmbedding
    IsolatedAtomResidualLayer RadialWindowLayer RoleReadout
    DistanceLayer RangeSeparationLayer GaussianRBFLayer BesselRBFLayer SmoothBesselRBFLayer EdgeEnvelopeLayer ExpNormalSmearing
    BernsteinRBFLayer SphericalBesselRBFLayer ExponentialGaussianRBFLayer ExponentialBernsteinRBFLayer
    SphericalBesselRadialLayer final SphereSampleReadout EquiformerV2FeedForwardReadout
    residual_stack residual_mlp per_block sum_taps learned_sum vector_rejection performer GrimmeD4EnergyLayer
    BiKNNGeometryLayer slot_gather slot_split slot_join slot_mean slot_reverse slot_invariants
    slot_attention sinc_attention learned_scale mps_phase complex_contract rotary
    AtomicAffineLayer ChargeConservationLayer ElectrostaticEnergyLayer GrimmeD3EnergyLayer
    EwaldElectrostaticEnergyLayer
    SimpleReadout EnergyReduceLayer PENNeRadialLayer VirtualSiteEmbeddingLayer
    VirtualSiteReadoutLayer SoftenedDispersionEnergyLayer
    PathRadialLayer SubgraphRadialLayer HierachicalReadout BOTNetEnergyReadout MACEEnergyReadout
    variance_scale basis_projection angular_bilinear channel_outer irreps_symmetric
    SpeciesGaussianRBFLayer PairGaussianRBFLayer cartesian_powers power_filter power_mix power_norm tempered
    CACEEnergyReadout cartesian_basis density_product density_invariants density_normalize
    shell_filter shell_mix shell_gate shell_scale shell_decay
    CAMPRadialLayer CAMPEnergyReadout cartesian_contract cartesian_path_mix
    WeightedCoulombEnergyLayer equilibrate_charge EquivariantScalarLayer multipole_kernel multipole_field
    DPA3RadialLayer DPA4RadialLayer DPA4CRadialLayer DPA4ProjectionLayer HyFFRadialLayer
    NormalizedEnergyReadout channel_scale clamp cross_gram scalar_vector_gram
    sqrt_offset rsqrt_offset cartesian_harmonics channel_gram descriptor_calibration
    gaunt_bispectrum orthonormal_probe vector_tensor_invariants
    degree_rms dynamic_degree_mix focus_gate focus_so2_linear focus_so3_linear quaternion_frame
    stf_apply stf_outer stf_trace_cube switch_window tanh_channel_scale
    PolarFieldLayer polar_balance polar_project polar_update
    incoming outgoing sum_triplets bilinear row_gather row_sum sum_other_receiver edge_residual
    fourier_basis node_sum order_contract edge_reverse
    head_dot head_linear head_split degree_bilinear rejection_inner
    feature_norm layer_norm normalize_moment divide_offset ones_like zero_linear zero_linear_no_bias
    EquiformerNodeEmbedding irreps_linear_rs irreps_depthwise irreps_depthwise_shared irreps_fc_rs
    irreps_layer_norm irreps_head_mul irreps_so3_harmonics normalized_smooth_leaky_relu
    bounded_scale scaled_activation so2_gate so2_product so2_uv rotary_dot
    cartesian_conditioned cartesian_couple cartesian_linear cartesian_project cartesian_zeros
    contract couple site_neighbors site_step ones sqrt
    leaky_relu relu softplus row_residual gated_mlp
    abs asinh channel_bias channel_max coordination coordination_scale mish mix_modes silut where_lt
    graph_drop_path graph_softmax axial_linear frame_reduce degree_projection lebedev_product
    frame_pair polynomial_harmonics vector_norm sphc_invariants sphc_gate
    matrix_pack matrix_split stf_matrix matrix_product matrix_square anticommutator cartesian_dyad
    irreps_harmonics irreps_linear irreps_tp irreps_fc irreps_gate irreps_rms_norm
    irreps_norm irreps_shifted_layer_norm irreps_dot irreps_scale irreps_batch_norm
    irreps_pack irreps_unpack irreps_embed irreps_bilinear_split irreps_channelwise
    irreps_to_sphere sphere_to_irreps irreps_affine irreps_conditioned irreps_sigmoid_gate
    irreps_square irreps_uuu normalized_silu euclidean_attention quadrature
    harmonics unit_harmonics coupled_rms tensor_rms split_degrees isolated_copy dropout
    neighbor_sender neighbor_receiver neighbor_harmonics neighbor_softmax mask_neighbors sum_neighbors
    distance_divide gaussian_grid wigner_sum neighbor_value_sum axial_product path_mix
    membership fragment_mean fragment_receiver fragment_sender sum_fragment_edges fragment_residual exp_normal
    partition A2H A2L H2A bank_join write_bank restore degree_zero degree_dot normalize_receiver pair_radial_mlp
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
    "polar_balance", "polar_project",
    "weighted_coulomb", "density", "vector_readout",
    "rotate", "lift", "edge_frame", "ewald", "drude", "neighborhood", "axial", "repulsion",
}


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
    if op == "DrudeEnergyLayer" and rule == "drude":
        if not options["polarization"]:
            return
        return "fixed_state", (
            "The relaxed sites are solved outside AD. Prove stationarity for the differentiated energy "
            "or account for the full response of the finite iteration and any adjoint correction."
        )
    if op == "spin_convolution":
        if live_spin:
            return
        return "detached_interpolation", (
            "The bilinear interpolation weights are detached. Prove their omitted coordinate response vanishes."
        )
    if op == "species_mlp" and rule == "scalar" and "ops" not in options:
        # Element selection is an integer permutation, not a function of
        # coordinates. A conditioned bank also differentiates its second input.
        return
    if op in ("attention", "softmax_receiver") and rule in ("attention", "softmax"):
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


def _coordinate_activity(values, live, leaves=("input.Ra",)):
    """Structural paths from Ra on the fixed branch, independent of AD approval."""
    active = {}
    needed = set(live)
    for key, node in values.items():
        if key not in needed:
            continue
        irrep = node["port"]["irrep"]
        if key in leaves:
            state = "tracked"
        elif node["operation"] == "model_input":
            state = "fixed"
        elif irrep in ("index", "mask") or irrep.startswith("rows:"):
            state = "discrete"
        else:
            sources = {active.get(k, "unknown") for k in node["inputs"]}
            if "unknown" in sources or (node["rule"] is None and _contract(node)):
                state = "unknown"
            else:
                state = "tracked" if "tracked" in sources else "fixed"
        active[key] = state
    return active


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
    live = _live(values, [energy])
    fixed = sorted(k for k in report.get("embedding_inputs", {}) if f"input.{k}" in live)
    if fixed:
        result["assumptions"].append(
            f"Partial derivatives at fixed {', '.join(fixed)}. If these inputs depend on coordinates or strain, "
            "their chain-rule terms are outside this contract."
        )
    result["energy_inputs_checked"] = len(live)
    result["coordinate_activity"] = _coordinate_activity(values, live)
    problems = result["diagnostics"]
    live_spin = bool(report.get("graph", {}).get("spin_grid", {}).get("angular_smoothing"))
    for key in live:
        node = values[key]
        extrema = node["operation"] == "vector_norm" and node.get("literal", {}).get("norm_type") == "max_min"
        selection = node["operation"] == "selection" and node["rule"] in ("views", "multipoles", "triplets")
        fractional = (node["operation"] == "GRACEEnergyReadout"
                      and (node.get("literal") or {}).get("head") == "finnis_sinclair")
        focus = node["operation"] == "attention" and (node.get("literal") or {}).get("normalization") == "dpa4"
        if focus or node["operation"] == "degree_rms":
            result["fp32_reductions"].append(key)
        fallback = node["rule"] == "balance" and (node.get("literal") or {}).get("fallback") == "uniform"
        axial = (node["rule"] in ("frame_pair", "frame_reduce")
                 and not (node.get("literal") or {}).get("projection_smoothing"))
        if axial:
            result["continuity"].setdefault("axial_cusps", []).append(key)
        cusp = result["coordinate_activity"][key] == "tracked" and _scalar_cusp(key, node, values)
        if cusp:
            result["continuity"].setdefault("scalar_cusps", []).append(cusp)
        if (node["rule"] in _SWITCHES or extrema or selection or fallback or axial or cusp
                or focus or fractional or node["operation"] in (
                    "GRACERadialLayer", "performer", "GrimmeD4EnergyLayer",
                    "slot_invariants", "mps_phase", "complex_contract",
                    "channel_max", "SubgraphRadialLayer", "SphericalBesselRadialLayer", "CAMPRadialLayer", "cartesian_dyad",
                    "DPA3RadialLayer", "DPA4RadialLayer", "DPA4CRadialLayer", "HyFFRadialLayer",
                    "clamp", "where_lt", "switch_window", "degree_rms")):
            result["continuity"]["sites"].append(key)
        issue = _contract(node, live_spin=live_spin)
        if issue:
            kind, reason = issue
            diagnostic = dict(value=key, location=node["location"], operation=node["operation"],
                              kind=kind, reason=reason)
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
                    activity=_coordinate_activity(values, live, leaves),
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
