"""Local sufficient conditions for continuity under discrete changes of a recipe graph.

Analyze the checked source programs, before lowering, sharing or fusion. Assume
smooth bounded coefficients on fixed graphs. Track powers of (cutoff - distance)
factored out of each edge value. Never specialize to current parameter values.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial

from .contractions import _PRODUCTS
from .ir import check_recipe

# Only derivatives through order two are requested. Three is also a conservative
# bound on flat bump functions and on a window already zero near the boundary.
_POWERS = {
    "bessel_root": 1,
    "cosine": 2,
    "xplor": 2,
    "squared_cosine": 4,
    "exponential": 0,
    "polynomial": 3,
    "phys": 3,
    "polynomial_p": 3,
    "polynomial_p5": 3,
    "nequip": 3,
    "smoothstep": 3,
    "facto": 4,
    "poly9": 4,
    "c3": 4,
    "bump": 3,
    "smooth": 3,
}
_DOMAINS = {"edge": "short", "fragment_edge": "fragment"}
_SUM = {"sum_receiver", "sum_sender", "sum_other_receiver", "index_add_receiver", "sum_fragment_edges"}
_PRODUCT = {
    *_PRODUCTS,
    "channel_outer",
    "density_product",
    "shell_gate",
    "stf_apply",
    "stf_outer",
    "irreps_head_mul",
    "irreps_depthwise",
    "cartesian_couple",
    "irreps_depthwise_shared",
    "irreps_tp",
    "irreps_channelwise",
    "irreps_fc",
    "degree_modulate",
    "sparse_cg",
    "sphc_gate",
    "so2_modulate",
    "degree_gate",
    "degree_dot",
    "couple",
    "bilinear",
    "channel_product",
    "weighted_channels",
}
_MIX = {"add", "sub", "concat", "so2_merge", "so2_complex"}
_PRESERVE = {
    "linear_no_bias",
    "silu",
    "shifted_softplus",
    "scale",
    "divide",
    "split",
    "split_widths",
    "head_split",
    "so2_split",
    "rotate",
    "rotate_inv",
    "rotate_transpose",
    "s2_grid",
    "s2_project",
    "zonal_seed",
    "degree",
    "channel_scale",
    "learned_scale",
    "irreps_to_sphere",
    "sphere_to_irreps",
    "gelu",
    "normalized_silu",
    "tanh",
    "irreps_linear",
    "zero_linear_no_bias",
    "cartesian_project",
    "irreps_unpack",
    "axial_linear",
    "basis_projection",
    "variance_scale",
    "edge_reverse",
    "shell_scale",
    "tanh_channel_scale",
}
_AFFINE = {"linear", "radial_mlp", "layer_norm", "so2_linear", "irreps_linear_rs", "irreps_affine"}
_FREE = {
    "sender",
    "receiver",
    "fragment_sender",
    "fragment_receiver",
    "species",
    "ones",
    "ones_like",
    "irreps_harmonics",
    "irreps_so3_harmonics",
    "sigmoid",
    "softplus",
    "harmonics",
    "unit_harmonics",
}
# The value's order is unknown, but the operation cannot couple different
# neighbors. A subsequent explicit window can still protect the reduction.
_LOCAL = {
    "sphere_gate",
    "so3_linear",
    "mix_modes",
    "cartesian_dyad",
    "channel_max",
    "rejection_inner",
    "irreps_sigmoid_gate",
    "normalized_smooth_leaky_relu",
    "smooth_leaky_relu",
    "head_score",
    "head_norm",
    "s2_swiglu",
    "gated_mlp",
    "dynamic_degree_mix",
    "focus_gate",
    "focus_so2_linear",
    "rsqrt_offset",
    "clamp",
    "normalize_moment",
    "bounded_scale",
    "rotary_dot",
    "scaled_activation",
    "so2_gate",
    "so2_product",
    "so2_uv",
    "zero_linear",
    "cartesian_harmonics",
    "cartesian_basis",
    "cartesian_powers",
    "polynomial_harmonics",
    "split_degrees",
    "switch_window",
    "abs",
    "silut",
    "where_lt",
}


@dataclass(frozen=True)
class _Fact:
    power: int | None
    reason: str
    path: tuple[str, ...]

    def via(self, name):
        return _Fact(self.power, self.reason, (*self.path, name))


def _window(name, kind, radius, boundary):
    if kind not in _POWERS:
        return _Fact(None, "unknown_window", (name,))
    if radius > boundary:
        return _Fact(0, "window_too_wide", (name,))
    power = 3 if radius < boundary else _POWERS[kind]
    return _Fact(power, "window" if power else "nonzero_window", (name,))


def _weakest(facts):
    # Report a concrete unguarded branch first, then any unresolved branch.
    return min(
        facts, key=lambda f: (0 if f.power == 0 else 1 if f.power is None else 2, f.power or 0, -len(f.path))
    )


def _product(facts):
    # A known factor can still guard an arbitrary bounded row-local value.
    power = sum(f.power or 0 for f in facts)
    if power:
        path = dict.fromkeys(k for f in facts if f.power for k in f.path)
        return _Fact(power, "window", tuple(path))
    # Prefer actionable causes over a longer but uninformative path through
    # the node features. In particular, flag a mismatch of radii at its source.
    priority = {"ungated_message": 0, "affine_bias": 1, "last_neighbor": 2}
    return max(facts, key=lambda f: (f.power is None, priority.get(f.reason, 3), len(f.path)))


def _edge(op, name, facts, cutoff):
    kind = op.kind
    if kind in _PRODUCT:
        return _product(facts).via(name)
    if kind == "switch_window" and op.inputs == ("bond_length",):
        # Only a switch on the unmodified distance identifies this boundary.
        family = "c3" if op.literal["order"] == 3 else "smoothstep"
        return _window(name, family, op.literal["cutoff"], cutoff)
    if kind == "shell_decay":
        # exp(-r / r0) is finite and nonzero. Only density and window
        # contribute powers, even if the distance argument itself tends to zero.
        return _product([facts[0], facts[2]]).via(name)
    if kind == "sphc_invariants":
        # The scalar CG contraction is homogeneous of degree two.
        return _product([facts[0], facts[0]]).via(name)
    if kind in _MIX:
        return _weakest(facts).via(name)
    if kind in _PRESERVE:
        return facts[0].via(name)
    if kind == "exp_normal":
        return _window(name, "cosine", op.literal["cutoff_sr"], cutoff)
    if kind in _AFFINE:
        if isinstance(op.literal, dict) and op.literal.get("bias") is False:
            return facts[0].via(name)
        if kind == "radial_mlp":
            if "init_scale" in op.literal:
                return facts[0].via(name)
            if op.literal.get("style") == "e3nn":
                if op.literal.get("activation", "silu") in {"silu", "tanh", "ssp"}:
                    return facts[0].via(name)
                return _Fact(None, "unknown_activation", (name,))
        # A trainable offset may reintroduce a constant after a perfect gate.
        return _Fact(0, "affine_bias", (name,))
    if kind in _FREE:
        return _Fact(0, "ungated_message", (name,))
    return None


def _projection_issue(module):
    """Check the actual registered projection, including biases initialized to zero."""
    from torch import nn
    from ..nn.mlp import DenseLayer, VariancePreservingMLP, _ShiftedSoftplus
    from ..nn.radial_mlp import RadialMLP

    if type(module) in (VariancePreservingMLP, RadialMLP):
        if getattr(module, "offset", None) is not None:
            return "affine_bias"
        return _projection_issue(module.net)
    if type(module) is nn.Sequential:
        for layer in module:
            issue = _projection_issue(layer)
            if issue:
                return issue
        return None
    if type(module) in (nn.Linear, DenseLayer):
        if module.bias is not None:
            return "affine_bias"
        activation = getattr(module, "activation_fn", None)
        return None if activation is None else _projection_issue(activation)
    if type(module) in (nn.Identity, nn.SiLU, nn.GELU, nn.Mish, nn.Tanh, _ShiftedSoftplus):
        return None
    return "unknown_projection"


def _edge_readout(model, features):
    """Trace the public edge_feature -> Eij -> Ea interface without executing a head."""
    from ...layers.readout import EdgeReadout
    from ...layers.reduce import EdgeEnergyReduceLayer

    layers = getattr(model, "post_sequence", ())
    if len(layers) < 2 or type(layers[0]) is not EdgeReadout or type(layers[1]) is not EdgeEnergyReduceLayer:
        return _Fact(None, "external_edge_readout", ("edge_feature",))
    readout, reduce = layers[0], layers[1]
    if "Eij" not in readout._output_fields or any(
        layer._name_mapping.get(k, k) != k for layer in (readout, reduce) for k in ("edge_feature", "Eij")
    ):
        return _Fact(None, "external_edge_readout", ("edge_feature",))
    issue = _projection_issue(readout.head)
    if issue:
        features = _Fact(0 if issue == "affine_bias" else None, issue, ("EdgeReadout",))
    else:
        features = features.via("edge_feature").via("EdgeReadout")
    # The average degree and pair symmetry factors are constants.
    return features.via("Eij").via("EdgeEnergyReduce")


def _layers(core):
    from ...layers.dpa4_radial import DPA4ProjectionLayer, DPA4RadialLayer
    from ...layers.dpa4c_radial import DPA4CRadialLayer
    from ...layers.geometry import EdgeEnvelopeLayer, RadiusGraphLayer, RangeSeparationLayer
    from ...layers.grace_radial import GRACERadialLayer
    from ...layers.pair_embedding import PairChemicalRadialLayer
    from ...layers.rbf import (
        BaseRBF,
        BesselRBFLayer,
        ExpNormalSmearing,
        PathRadialLayer,
        SphericalBesselRadialLayer,
        SphericalBesselRBFLayer,
    )
    from ..basis.envelope import CUTOFF_REGISTER

    def transition(layer):
        kind = next((k for k, fn in CUTOFF_REGISTER.items() if layer.cutoff_fn is fn), None)
        return kind, layer.cutoff_sr

    windows, radii, caps = {}, [], []
    for layer in getattr(core, "pre_sequence", ()):
        # Auxiliary expansions are published as recipe_<port>. Never
        # substitute their envelope for that of the primary expansion.
        radial = getattr(layer, "_name_mapping", {}).get("rbf", "rbf")
        if isinstance(layer, RangeSeparationLayer):
            radii.append(layer.cutoff_sr)
            if layer.cutoff_fn is not None:
                windows["cutoff_values_sr"] = transition(layer)
        elif isinstance(layer, RadiusGraphLayer):
            radii.append(layer.cutoff)
            if layer.max_num_neighbors is not None:
                caps.append(("RadiusGraph", layer.max_num_neighbors))
        elif isinstance(layer, EdgeEnvelopeLayer):
            windows["edge_envelope_weight"] = (layer.window.kind, layer.window.cutoff)
        elif isinstance(layer, ExpNormalSmearing):
            windows[radial] = ("cosine", layer.cutoff_sr)
        elif isinstance(layer, PathRadialLayer):
            windows["triplet_rbf"] = ("polynomial_p", layer.basis.cutoff)
        elif isinstance(layer, SphericalBesselRBFLayer):
            # Fixed tabulated roots j_l(z_ln) = 0. This is a simple zero
            # in real arithmetic, with no zero-slope condition on the outer edge.
            windows[radial] = ("bessel_root", layer.cutoff_sr)
        elif isinstance(layer, SphericalBesselRadialLayer):
            windows[radial] = ("polynomial_p", layer.basis.cutoff)
        elif isinstance(layer, GRACERadialLayer):
            # The exponent is inside the cosine. Every projected channel,
            # including its bias, is multiplied by this double zero.
            windows[radial] = ("cosine", layer.cutoff_sr)
        elif isinstance(layer, DPA4RadialLayer):
            windows["edge_envelope_weight"] = windows[radial] = ("c3", layer.cutoff_sr)
        elif isinstance(layer, DPA4CRadialLayer):
            # This producer exports a separate envelope and *raw* amplitudes.
            windows["edge_envelope_weight"] = ("c3", layer.cutoff_sr)
        elif isinstance(layer, (PairChemicalRadialLayer, DPA4ProjectionLayer)) and "rbf" in windows:
            # These two producers use a bias-free projection of the same
            # expansion. A user-supplied replacement still needs inspection.
            pair = isinstance(layer, PairChemicalRadialLayer)
            projection = layer.basis if pair else layer.radial_feat_mlp
            field = "edge_embedding" if pair else "edge_radial_features"
            if _projection_issue(projection) is None:
                windows[field] = windows["rbf"]
        elif isinstance(layer, BaseRBF):
            # DistanceBasis.get_rbf uses the supplied range weight in preference
            # to its own transition. Certain bases include an internal envelope.
            if layer.apply_cutoff_fn:
                windows[radial] = windows.get("cutoff_values_sr", transition(layer))
            elif isinstance(layer, BesselRBFLayer) and layer.flavor in {
                "dimenet",
                "nequip",
                "esen",
                "gemnet",
                "mace",
            }:
                radius = layer.basis_cutoff if layer.flavor == "gemnet" else layer.cutoff_sr
                windows[radial] = ("polynomial_p", radius)
    return windows, radii, caps


def _source(core, radii):
    if isinstance(core, dict):
        return core, None, "recipe"
    if getattr(core, "recipe_spec", None) is not None:
        return core.recipe_spec, None, "recipe"
    binding = getattr(core, "block_recipe", None)
    source = "bound_recipe"
    if not binding:
        import torch
        from ..calibration import _copy_model
        from .bind import BINDINGS, bind_recipe_blocks

        if getattr(core, "architecture", None) not in BINDINGS:
            return None, None, "native"
        # Some adapters initialize fresh modules. Keep the live model and RNG intact.
        with torch.random.fork_rng(devices=[]):
            shadow = _copy_model(core)
            bind_recipe_blocks(shadow, cutoff=min(radii, default=getattr(core, "cutoff_sr", None)))
            binding = shadow.block_recipe
        source = "native_template"
    spec = binding.get("template")
    repeats = None
    if spec and len(spec["schedule"]) == 1:
        repeats = sum(i in binding["bound_blocks"] for i in binding["schedule"])
    return spec, repeats, source


def _input_window(spec, windows, cutoff, block_cutoff=None):
    field = spec.get("window_input")
    if field and field not in windows:
        return _Fact(None, "external_window", (field,))
    kind = "polynomial_p" if spec.get("window_exponent") else spec.get("window_kind", "cosine")
    radius = block_cutoff or spec.get("window_cutoff", spec["cutoff"])
    return _window("window", *windows.get(field, (kind, radius)), cutoff)


def _inputs(spec, program, cutoff, windows):
    facts = {"window": _input_window(spec, windows, cutoff, program.cutoff)}
    for key in ("rbf", "edge_embedding", "edge_radial_features"):
        if key != "rbf" and key not in spec.get("embedding_inputs", {}):
            continue
        facts[key] = (
            _window(key, *windows[key], cutoff)
            if key in windows
            else _Fact(None, "unspecified_radial_gate", (key,))
        )
    for entry in spec.get("radial_inputs", ()):
        key = entry["name"]
        if "recipe_" + key in windows:
            facts[key] = _window(key, *windows["recipe_" + key], cutoff)
    return facts


def _attention(op, args, emit):
    """Check surviving weights and the joint zero-mass limit separately."""
    if op.kind == "softmax_receiver":
        emit(_Fact(0, "softmax_denominator", (op.inputs[0],)), role="denominator")
        return _Fact(0, "ungated_message", (op.name,))
    options = op.literal or {}
    mode = options.get("normalization", "softmax")
    gate = args[1]
    if mode == "softplus":
        return gate.via(op.name)
    if mode == "dpa4":
        # segment_envelope_gated_softmax uses exp(s) * w**2 and adds
        # softplus(z) + eps to the mass before shifting the logits.
        squared = _product([gate, gate])
        emit(squared, role="denominator", normalization=mode, positive_null_mass=True)
        return squared.via(op.name)
    if mode == "graph_softmax":
        # exp_rescale is applied AFTER the max over raw scores. In the
        # unshifted denominator the extra mass is eps * exp(max(s)), which
        # can jump even when the disappearing row has weight zero.
        emit(gate, role="denominator", normalization=mode)
        if options["eps"] > 0:
            emit(
                _Fact(0, "max_rescale_epsilon", (op.inputs[0],)),
                role="segment_max",
                normalization=mode,
                eps=options["eps"],
            )
        # The implementation also gates the normalized weight. Count only
        # that explicit factor, without relying on numerical regularization.
        return gate.via(op.name)
    if mode != "softmax":
        emit(_Fact(None, "unknown_normalization", (op.inputs[1],)))
        return _Fact(None, "unknown_normalization", (op.name,))
    emit(gate, role="denominator", normalization=mode, positive_null_mass=bool(options.get("null_mass")))
    if options.get("null_mass"):
        return gate.via(op.name)
    # Even with epsilon added *after* subtracting the maximum, the sole
    # remaining edge has normalized weight ~1. A subsequent gate can fix it.
    return _Fact(0, "last_neighbor", (op.name,))


@dataclass(frozen=True)
class _Legs:
    """Independent vanishing powers on the two edge indices of a line graph."""

    incoming: _Fact
    outgoing: _Fact


def _triplet_inputs(spec, windows, boundary, radial):
    options = spec.get("triplets", {})
    result = {}
    if "window_exponent" in options:
        # Geometry multiplies polynomial envelopes on *both* distances.
        gate = _window("triplet_window", "polynomial_p", options.get("cutoff", spec["cutoff"]), boundary)
        result["triplet_window"] = _Legs(gate, gate)
    basis = options.get("basis", {}).get("kind")
    if basis:
        # Both joint bases gather the radial factor from the first edge.
        incoming = outgoing = _Fact(0, "ungated_message", ("angular",))
        if basis == "spherical_bessel":
            if "triplet_rbf" in windows:
                incoming = _window("triplet_rbf", *windows["triplet_rbf"], boundary).via("angular")
            else:
                incoming = _Fact(None, "unspecified_radial_gate", ("triplet_rbf", "angular"))
        elif basis == "zonal":
            incoming = radial.via("angular")
        result["angular"] = _Legs(incoming, outgoing)
    return result


def _triplet_op(op, program, args, values, cutoff, region, record):
    """A sum into a surviving edge must not change when its partner leaves."""

    def emit(fact, leg):
        record("triplet", cutoff, fact.via(op.name), operation=op.kind, output=op.name, leg=leg)

    # Only triplet_target has the known outgoing incidence. Custom row
    # maps on other angular domains must be checked independently.
    angular = op.kind == "angular_bilinear" and op.inputs[3] == "triplet_target"
    row_sum = op.kind == "row_sum" and op.inputs[1] == "triplet_target"
    reduction = op.kind == "sum_triplets" or angular or row_sum
    if region == "outside":
        # The narrower line graph is already empty on this edge in a
        # neighborhood of the outer radius. Its own boundary is checked below.
        if reduction:
            values[op.name] = _Fact(3, "outside_triplet_range", (op.name,))
        return
    if op.kind in ("incoming", "outgoing") or (op.kind == "row_gather" and op.inputs[1] == "triplet_target"):
        gathered = args[0].via(op.name)
        other = _Fact(0, "ungated_message", (op.name,))
        values[op.name] = _Legs(gathered, other) if op.kind == "incoming" else _Legs(other, gathered)
        return
    # A fixed triplet feature, or an initially unassigned state, carries
    # no assumed factor on either leg.
    pairs = [a if isinstance(a, _Legs) else _Legs(a, a) for a in args]
    if reduction:
        incoming, outgoing = pairs[0].incoming, pairs[0].outgoing
        if angular:
            # B(m, Y, R) = W[(sum_in m * Y) * R_out]. The projected
            # radial factor on the target cannot guard a lost source.
            incoming = _product([incoming, pairs[1].incoming])
            outgoing = _product([outgoing, pairs[1].outgoing, args[2]])
        emit(incoming, "incoming")
        if region == "inside":
            # A smaller triplet radius removes the entire row of the sum,
            # while the receiving edge remains in the atom graph.
            emit(outgoing, "outgoing")
        # At a shared cutoff the receiving edge itself disappears. Its
        # downstream edge-to-node reduction may still supply the gate.
        values[op.name] = outgoing.via(op.name)
        return
    for name in op.outputs:
        if program.ports[name].domain != "triplet":
            emit(_Fact(None, "unknown_triplet_reduction", ()), "both")
            if program.ports[name].domain == "edge":
                values[name] = _Fact(None, "unknown_operation", (name,))
            continue
        incoming = _edge(op, name, [a.incoming for a in pairs], cutoff)
        outgoing = _edge(op, name, [a.outgoing for a in pairs], cutoff)
        if incoming is None:
            if name == op.name and op.kind not in _LOCAL:
                emit(_Fact(None, "unknown_row_coupling", ()), "both")
            incoming = outgoing = _Fact(None, "unknown_operation", (name,))
        values[name] = _Legs(incoming, outgoing)


def _block(program, carry, inputs, radii, record, region):
    values = {**carry, **inputs}
    for op in program.ops:
        domains = [program.ports[k].domain for k in op.inputs]
        args = [values.get(k, _Fact(0, "ungated_message", (k,))) for k in op.inputs]
        if "triplet" in domains or any(program.ports[name].domain == "triplet" for name in op.outputs):
            _triplet_op(op, program, args, values, radii["short"], region, record)
            continue
        edges = [a for a, d in zip(args, domains) if d in _DOMAINS]
        graph = next((_DOMAINS[d] for d in domains if d in _DOMAINS), "short")

        def emit(fact, **context):
            if region != "inside":
                record(graph, radii[graph], fact.via(op.name), operation=op.kind, output=op.name, **context)

        if op.kind in _SUM:
            emit(args[0])
        elif op.kind == "transport_sum":
            emit(_weakest(edges))
        elif op.kind in {"weighted_sum", "rotated_sum", "sparse_weighted_sum"}:
            emit(_product(edges))
        elif op.kind == "mean_receiver":
            emit(_Fact(0, "mean_degree", (op.inputs[0],)))
        elif op.kind == "normalize_receiver":
            emit(args[0])
            values[op.name] = args[0].via(op.name)
        elif op.kind in {"edge_residual", "fragment_residual"}:
            # The skip is selected by emptiness of the entire edge list.
            # Its node-valued update may contain a bias after reduction.
            graph = "fragment" if op.kind == "fragment_residual" else "short"
            emit(_Fact(None, "empty_graph_branch", (op.inputs[1],)))
        elif op.kind in {"attention", "softmax_receiver"}:
            values[op.name] = _attention(op, args, emit)
        else:
            for name in op.outputs:
                domain = program.ports[name].domain
                if domain in _DOMAINS:
                    graph = _DOMAINS[domain]
                    value = _edge(op, name, args, radii[graph])
                    if value is None and name == op.name and op.kind not in _LOCAL:
                        # An opaque operation might change *other* rows too,
                        # independently of any gate on the disappearing row.
                        emit(_Fact(None, "unknown_row_coupling", ()))
                    values[name] = value or _Fact(None, "unknown_operation", (name,))
                elif edges:
                    emit(_Fact(None, "unknown_reduction", (op.inputs[0],)))
                    break
    return values


def explain_continuity(model, *, order=1, max_neighbors=None, suggest=False):
    """Inspect a standalone recipe dict or built core without changing its execution.

    Order 0/1/2 requests continuity of energy/forces/Hessian at graph changes.
    Supply an external neighbor cap if the graph was truncated outside the model.
    A guarded report is conditional on smooth fixed-graph operations and on the
    specified graph construction. It covers exposed recipe reductions and
    recognized edge readouts. Set suggest=True to include path-specific advice
    and a checked candidate for supported local edits. Nothing is applied.
    """
    if type(order) is not int or order not in (0, 1, 2):
        raise ValueError("order must be 0, 1 or 2")
    if max_neighbors is not None and (type(max_neighbors) is not int or max_neighbors < 1):
        raise ValueError("max_neighbors must be a positive integer")
    windows, radii, caps = _layers(model)
    spec, repeats, source = _source(model, radii)
    checks = []
    report = dict(order=order, source=source, scope="local_recipe_topology", checks=checks)

    def record(graph, cutoff, fact, **location):
        power = fact.power
        status = "unknown" if power is None else "guarded" if power > order else "risk"
        reason = "insufficient_order" if power and power <= order else fact.reason
        checks.append(
            dict(
                graph=graph,
                cutoff=cutoff,
                status=status,
                power=power,
                reason=reason,
                path=list(fact.path),
                **location,
            )
        )

    if max_neighbors is not None:
        caps.append(("external", max_neighbors))
    if spec is None:
        record("short", None, _Fact(None, "missing_recipe", ()))
    else:
        state, programs = check_recipe(spec)
        cutoff = min([spec["cutoff"], *radii])
        fragments = spec.get("fragments", {})
        if fragments and fragments["mode"] != "precomputed":
            record("fragment", fragments["cutoff"], _Fact(None, "changing_fragments", ("fragments",)))
        for key in ("neighbors", "biknn", "spin_grid", "fragments"):
            cap = spec.get(key, {}).get("max_neighbors")
            if cap:
                caps.append((key, cap))
        for key in (
            "clouds",
            "bond_graph",
            "edge_views",
            "angle_views",
            "torsion_views",
            "roles",
            "site_bounds",
            "local_frame",
        ):
            if spec.get(key):
                record(key, None, _Fact(None, "unsupported_topology", (key,)))
        if spec.get("edge_set") == "lr":
            record("long", None, _Fact(None, "external_topology", ("edge_set",)))

    for key, cap in caps:
        record(
            "fragment" if key == "fragments" else "short",
            None,
            _Fact(0, "neighbor_cap", (key,)),
            max_neighbors=cap,
        )

    if spec is not None:
        carry = {}
        if spec.get("sphc", {}).get("init") == "weighted_sum":
            # Geometry seeds the spherical coordinates before the first block.
            record(
                "short",
                cutoff,
                _input_window(spec, windows, cutoff).via("chi"),
                operation="weighted_sum",
                output="chi",
            )
        triplet_cutoff = spec.get("triplets", {}).get("cutoff", cutoff)
        for step, block in enumerate(spec["schedule"] * (repeats or 1)):
            program = programs[block]
            boundary = min(cutoff, program.cutoff or cutoff)
            sink = partial(record, step=step, block=block)
            # The shared pair operator is built from the long list. Its inverse
            # powers retain finite one-sided values at the hard outer radius.
            if "multipoles" in spec:
                for op in program.ops:
                    if op.kind == "multipole_field":
                        sink(
                            "long",
                            spec["multipoles"]["cutoff"],
                            _Fact(0, "hard_multipole_cutoff", ("field_operator", op.name)),
                            operation=op.kind,
                            output=op.name,
                        )

            # Evaluate the same edge expressions at the actual boundary of
            # each graph. An outer window is generally nonzero at an inner cutoff.
            regions = (
                (("inside", triplet_cutoff), ("outside", boundary))
                if triplet_cutoff < boundary
                else (("shared", boundary),)
            )
            for region, radius in regions:
                inputs = _inputs(spec, program, radius, windows)
                inputs.update(_triplet_inputs(spec, windows, radius, inputs["rbf"]))
                values = _block(
                    program,
                    carry.get(region, {}),
                    inputs,
                    {"short": radius, "fragment": fragments.get("cutoff")},
                    sink,
                    region,
                )
                carry[region] = {
                    key: values[ret]
                    for key, ret in zip(state, program.returns)
                    if (state[key].domain in _DOMAINS or state[key].domain == "triplet") and ret in values
                }
        if spec.get("output_field") == "edge_feature":
            key = spec["output_state"]
            outer_state = carry.get("outside", carry.get("shared", {}))
            features = outer_state.get(key, _Fact(None, "unknown_edge_state", (key,)))
            record("short", cutoff, _edge_readout(model, features), operation="edge_readout", output="Ea")
    if not checks:
        record("short", None, _Fact(None, "no_reductions", ()))
    statuses = {row["status"] for row in checks}
    report["status"] = "risk" if "risk" in statuses else "guarded" if statuses == {"guarded"} else "unknown"
    if suggest:
        from .continuity_design import design_advice

        report["design"] = design_advice(model, report, max_neighbors)
    return report
