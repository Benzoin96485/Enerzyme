"""Compositional symmetry checks on the typed recipe source, before optimization.

The proof is relative to the graph and input actions in ASSUMPTIONS. Each value
records the local rule, its premises and the status of their conjunction. A
failed local identity is a counterexample to that rule, even if a particular
choice of weights or a later cancellation hides it at the output.
"""

from collections import deque
from dataclasses import asdict
from math import isqrt
import re

from .contractions import REDUCTIONS
from .geometry import triplet_request
from .ir import _instructions, check_recipe, modelhub_entry


ACTIONS = ("rotation", "inversion", "translation", "permutation")
GROUPS = {
    "SO(3)": ("rotation",),
    "O(3)": ("rotation", "inversion"),
    "SE(3)": ("rotation", "translation"),
    "E(3)": ("rotation", "inversion", "translation"),
}
ASSUMPTIONS = (
    "Real arithmetic on defined inputs. This check covers the source Core only.",
    "The default atom embedding, species attributes and total charge are invariant scalars. "
    "Radial features and windows depend on distances, triplet bases on lengths and angles. "
    "Displacements and directions are polar vectors.",
    "Graph rows, indices and masks transform together, including under cutoffs and ties. "
    "Periodic images and the cell co-transform with the atoms.",
)
# check_recipe has already checked the arity, domains, widths, degree and
# parity constraints. These lemmas apply only to the layouts checked below.
_RULES = {
    "atom_embedding": "The default atom embedding has the input scalar action.",
    "geometry": "Use the stipulated scalar or polar action of a graph input.",
    "external": "The producer must establish the declared port action.",
    "gather": "Reindexing commutes with the row permutation and preserves the spatial action.",
    "reduce": "Reindex the incident rows in the sum or mean. Its count is invariant.",
    "linear": "A shared channel matrix commutes with the spatial action. Bias requires 0e.",
    "channels": "Add, subtract, concatenate or split multiplicities with the same spatial action.",
    "bilinear": "A shared bilinear form on two sets of invariant scalar channels preserves the row action.",
    "gate": "Multiplying a representation by an invariant scalar preserves its action.",
    "scalar": "A row-wise function of invariant scalars is invariant.",
    "softmax": "Scalar scores normalize over a permuted receiver segment.",
    "norm": "Orthogonal transformations preserve the squared norm and the scalar regularizer.",
    "l1": "Absolute component sums are invariant under inversion but depend on the coordinate axes.",
    "dot": "The inner product pairs two copies of the same orthogonal representation.",
    "contract": "Each summed spatial index pairs identical orthogonal actions. Free axes retain their actions.",
    "spherical_activation": "Assume the entire coefficient-to-coefficient activation intertwines the "
                            "declared spatial actions, including independent changes of local edge frame.",
    "density": "Divide all components by the same scalar function of the invariant local density.",
    "site_update": "Multiply the polar update plus the old offset by a scalar function of its squared norm.",
    "site_pairs": "Subtract polar offsets and the parent bond. Lengths and radial masks are invariant.",
    "harmonics": "Real harmonics of degree l rotate by D^l and have inversion sign (-1)^l.",
    "couple": "Clebsch-Gordan projection intertwines rotations. Input inversion signs multiply.",
    "transport": "Sum invariant-gated polar directions and transported polar vectors.",
    "scale": "Multiply by a scalar parameter or constant independent of the group action.",
    "ones": "The scalar one is fixed at every row of the reference domain.",
    "zero": "The zero tensor is fixed by every linear action.",
    "matrix": "Under inversion a mixed matrix transposes. Its skew part represents a polar vector.",
    "symmetric_product": "Transposition preserves a square or a sum of both product orders.",
    "product": "An ordered product commutes with rotation by conjugation. Transposition reverses order.",
    "dyad": "An r-fold tensor power of a polar vector carries r copies of the orthogonal action.",
    "cartesian": "Contract paired indices by the invariant metric. Symmetrization and trace removal commute with O(3).",
    "normalize": "Divide each tensor channel by an invariant nonzero scalar.",
    "balance": "Redistribute a scalar charge residual using invariant weights and a permutation-invariant sum.",
    "species": "Lookup on the corresponding atom at each endpoint commutes with relabeling.",
    "layout": "Reorder the same direct summands, retaining degree, multiplicity and inversion sign.",
    "projection": "Mix only copies of identical degree and parity. A constant bias belongs to 0e.",
    "tensor_product": "Couple allowed degree and parity paths with invariant weights, then sum common output types.",
    "symmetric": "Symmetrized iterated Clebsch-Gordan contractions with scalar conditioning are intertwiners.",
    "irrep_gate": "Gate by invariant scalars or norms. Odd scalar outputs use an odd activation.",
    "sphere_seed": "Put scalar features in degree zero and initialize every higher degree to zero.",
    "sphere_norm": "Use invariant degree norms and affine centering only on even scalar channels.",
    "zonal": "Only order zero is populated, so transverse frame rotations act trivially.",
    "rotate": "Restrict the global rotation to complete signed-order pairs in a bond-aligned frame.",
    "lift": "The transpose intertwines the retained orders back to the global action, including degree scaling.",
    "orders": "Keep the real and imaginary parts of each order together, with the same weight on each part.",
    "complex": "A complex-linear map commutes with the per-edge phase of each nonzero order.",
    "attention": "An invariant edge score and radial window give scalar weights under receiver reindexing.",
}
_OPERATIONS = {
    **dict.fromkeys(("sender", "receiver", "incoming", "outgoing"), "gather"),
    **dict.fromkeys(("sum_sender", "sum_receiver", "sum_triplets", "mean_receiver"), "reduce"),
    **dict.fromkeys(("linear", "linear_no_bias"), "linear"),
    **dict.fromkeys(("add", "sub", "concat", "split"), "channels"),
    "bilinear": "bilinear",
    **dict.fromkeys(("silu", "shifted_softplus", "radial_mlp", "power_window", "windowed_sine"), "scalar"),
    "site_step": "site_update", "site_vectors": "site_pairs", "site_neighbors": "site_pairs",
    **dict.fromkeys(("matrix_pack", "matrix_split", "stf_matrix"), "matrix"),
    **dict.fromkeys(("matrix_square", "anticommutator"), "symmetric_product"),
    "mul": "gate",
    "softmax_receiver": "softmax",
    "transport_sum": "transport",
    "norm": "norm",
    "harmonics": "harmonics",
    "couple": "couple",
    "dot": "dot",
    "contract": "contract",
    "density_normalize": "density",
    "scale": "scale",
    "cartesian_zeros": "zero",
    "matrix_product": "product",
    "cartesian_dyad": "dyad",
    **dict.fromkeys(("cartesian_contract", "cartesian_couple", "cartesian_project"), "cartesian"),
    **dict.fromkeys(("cartesian_linear", "cartesian_conditioned", "cartesian_path_mix"), "projection"),
    "normalize_moment": "normalize", "equilibrate_charge": "balance",
    "ones": "ones",
    "divide": "scale", "index_add_receiver": "reduce", "species": "species",
    **dict.fromkeys(("ones_like", "layer_norm", "sigmoid", "head_norm", "head_score", "head_dot",
                     "head_linear", "smooth_leaky_relu", "normalized_smooth_leaky_relu"), "scalar"),
    **dict.fromkeys(("unit_harmonics", "irreps_harmonics", "irreps_so3_harmonics"), "harmonics"),
    **dict.fromkeys(("irreps_pack", "irreps_unpack", "irreps_to_sphere", "sphere_to_irreps", "degree"), "layout"),
    **dict.fromkeys(("irreps_linear", "irreps_linear_rs", "so3_linear"), "projection"),
    **dict.fromkeys(("irreps_fc", "irreps_fc_rs", "irreps_tp", "irreps_square", "irreps_uuu",
                     "irreps_depthwise", "irreps_depthwise_shared"), "tensor_product"),
    "irreps_gate": "irrep_gate", "irreps_sigmoid_gate": "irrep_gate", "irreps_symmetric": "symmetric",
    "irreps_layer_norm": "sphere_norm",
    "sphere_seed": "sphere_seed", "sphere_norm": "sphere_norm", "zonal_seed": "zonal",
    "rotate": "rotate", "rotate_inv": "lift", "rotate_transpose": "lift",
    **dict.fromkeys(("so2_split", "so2_merge", "so2_modulate"), "orders"),
    **dict.fromkeys(("so2_complex", "so2_linear"), "complex"),
    **dict.fromkeys(("split_widths", "head_split", "replace_scalar"), "channels"),
    **dict.fromkeys(("degree_gate", "sphere_gate", "head_mul", "irreps_head_mul"), "gate"),
    "attention": "attention",
}
# In particular a finite grid is not a collection of independent 0e values.
_DOMAINS = {"node", "edge", "triplet"}
_FRAME_OPS = {"rotate", "rotate_inv", "rotate_transpose"}
_GRIDS = {"s2_grid", "s2_project", "s2_swiglu"}
_GRID_NONLINEAR = {"silu", "shifted_softplus", "sigmoid", "gelu"}
_GRID_MAPS = _GRID_NONLINEAR | {"linear", "linear_no_bias", "mul", "add", "split", "concat"}
_ROW_MAPS = {
    **{op: [index] for op, index in REDUCTIONS.items()},
    "mean_receiver": ["receiver"],
    "softmax_receiver": ["receiver"],
    "attention": ["receiver"],
    "index_add_receiver": ["receiver"],
    "transport_sum": ["sender", "receiver"],
}
_PRIORITY = ("certified", "assumed", "conditional", "unknown", "violated")


def _global_layout(irrep):
    return (irrep in ("matrix", "stf_matrix", "sphere") or irrep.startswith("irreps:")
            or re.fullmatch(r"[0-6][eo]|cartesian:[2-6]", irrep))


def _representations(values):
    """Record the intended global action separately from its proof status."""
    actions = {}
    for value in values.values():
        irrep = value["port"]["irrep"]
        if irrep in actions:
            continue
        if re.fullmatch("[0-6][eo]", irrep):
            actions[irrep] = dict(rotation="wigner_d", degree=int(irrep[0]),
                                  inversion=1 if irrep[1] == "e" else -1)
        elif irrep in ("matrix", "stf_matrix", "cartesian:2", "stress"):
            actions[irrep] = dict(rotation="conjugation", inversion="transpose" if irrep == "matrix" else 1)
        elif irrep == "lattice":
            actions[irrep] = dict(rotation="polar_rows", inversion=-1)
        elif irrep.startswith("cartesian:"):
            rank = int(irrep.split(":")[1])
            actions[irrep] = dict(rotation="tensor_power", rank=rank, inversion=(-1)**rank)
        elif irrep.startswith("irreps:"):
            from e3nn.o3 import Irreps

            layout = Irreps(irrep.removeprefix("irreps:"))
            actions[irrep] = dict(rotation="direct_sum", terms=[
                dict(multiplicity=mul, degree=ir.l, inversion=ir.p) for mul, ir in layout
            ])
        elif irrep == "sphere":
            actions[irrep] = dict(rotation="direct_sum", terms=[
                dict(degree=ell, inversion=(-1)**ell) for ell in range(isqrt(value["port"]["coefficients"]))
            ])
        elif irrep == "local" or irrep.startswith("order:"):
            actions[irrep] = dict(rotation="edge_frame", gauge="so2",
                                  order=int(irrep.split(":")[1]) if ":" in irrep else "all_retained")
        elif irrep == "point":
            actions[irrep] = dict(rotation="wigner_d", degree=1, inversion=-1, translation="add")
    return actions


def _local(op, ports, sphere, output):
    if op.kind in _GRIDS or (op.kind in _GRID_MAPS and any(p.irrep.startswith("grid:") for p in ports)):
        return None, ("unknown", ("rotation", "inversion"),
                      "Finite spherical sampling needs a quadrature and aliasing bound for this action.")
    rule = _OPERATIONS.get(op.kind)
    if rule is None:
        return None, ("unknown", ACTIONS, f"No symmetry rule for {op.kind}.")
    for port in ports:
        local = port.domain == "edge" and (port.irrep == "local" or port.irrep.startswith("order:"))
        if port.domain not in _DOMAINS or not (local or _global_layout(port.irrep)):
            return None, ("unknown", ACTIONS, f"Unsupported {op.kind} layout {port.domain}/{port.irrep}.")
    if op.kind == "irreps_so3_harmonics":
        return rule, ("violated", ("inversion",),
                      "The odd degrees of harmonics of a polar vector change sign, contrary to all-even labels.")
    if rule == "complex" and sphere.mmax > 0 and output.irrep != "0e":
        return rule, ("unknown", ("inversion",),
                      "A transverse reflection conjugates the order pair. An unrestricted imaginary weight "
                      "commutes with SO(2) phases but need not commute with conjugation.")
    if op.kind == "norm" and op.literal == "l1":
        return "l1", ("violated", ("rotation",),
                      "Rotating (1,0,0) by 45 degrees changes its L1 norm from 1 to sqrt(2). "
                      "Use norm with a positive squared epsilon for a rotation-invariant length.")
    if rule == "product":
        if op.inputs[0] == op.inputs[1]:
            return "symmetric_product", None
        return rule, ("violated", ("inversion",),
                      "For noncommuting A, B, (AB)^T differs from A^T B^T. "
                      "Use an anticommutator for a reflection-compatible update or require only SO(3).")
    return rule, None


def _source(document, ff_id):
    """Apply the same Core overrides and dimensional defaults as Modelhub."""
    entry = modelhub_entry(document, ff_id)
    if entry is None:
        return document
    from ...presets.recipe import resolve_recipe

    params = entry["build_params"]
    if entry.get("layers") is not None:
        layers = entry["layers"]
        if not isinstance(layers, list) or not all(isinstance(layer, dict) for layer in layers):
            raise ValueError("expected a list of Modelhub layers")
        cores = [layer.get("params", {}) for layer in layers if layer.get("name") == "Core"]
        if len(cores) != 1 or not isinstance(cores[0], dict):
            raise ValueError("symmetry inspection needs exactly one Core with mapping parameters")
        params = {**params, **cores[0]}
    for field in ("dim_embedding", "num_rbf", "cutoff_sr"):
        if field not in params:
            raise ValueError(f"missing Core parameter {field}")
    return resolve_recipe(params["dim_embedding"], params["num_rbf"], params["cutoff_sr"],
                          params.get("recipe"), params.get("shallow_ensemble_size"))


def _input(spec, name, port, *, initial=False):
    """Discharge intrinsic inputs and retain external obligations at their point of use."""
    if port.domain not in _DOMAINS or not _global_layout(port.irrep):
        return None, ("unknown", ACTIONS, f"No input action for {port.domain}/{port.irrep}.")
    external = set(spec.get("embedding_inputs", ()))
    if initial:
        if name != "x" or ("edge_embedding" in external and "atom_embedding" not in external):
            return "zero", None
        fields = list(spec.get("add_embeddings", ()))
        if "atom_embedding" in external:
            fields.append("atom_embedding")
        if not fields:
            return "atom_embedding", None
        name = ", ".join(fields)
    elif name == "window" and spec.get("window_input"):
        name = spec["window_input"]
    elif name not in external and not any(entry["name"] == name for entry in spec.get("radial_inputs", ())):
        if name in ("rbf", "direction", "window", "angular", "triplet_window", "bond_length",
                    "bond_vector", "bond_direction", "total_charge", "attributes"):
            return "geometry", None
        return None, ("unknown", ACTIONS, f"No symmetry contract for input {name}.")
    return "external", ("conditional", ACTIONS,
                        f"Verify the producer of {name} supplies {port.domain} rows transforming as {port.irrep}.")


def _checks(values, inputs, issue=None):
    checks = {}
    for action in ACTIONS:
        premises = [values[key]["checks"][action] for key in inputs]
        if issue and action in issue[1]:
            premises.append(issue[0])
        checks[action] = max(premises, default="certified", key=_PRIORITY.index)
    return checks


def _premises(node):
    # A composite proof refers to its external inputs. Keep the actual
    # instruction operands and their strict local issues in the graph.
    return node.get("premises", node["inputs"])


def _paths(values, roots):
    """Index the live proof premises and one shortest path from each to a root."""
    successor = dict.fromkeys(roots)
    pending = deque(successor)
    while pending:
        key = pending.popleft()
        for source in _premises(values[key]):
            if source not in successor:
                successor[source] = key
                pending.append(source)
    return successor


def _diagnostics(values, roots):
    """Explain the first failure of each kind on a shortest path to the output."""
    successor = _paths(values, roots)
    explained = set()
    # Values are inserted in execution order. Keep all local issues in the
    # proof graph, but avoid expanding a path for every use in a long schedule.
    for key, value in values.items():
        if key not in successor or "issue" not in value:
            continue
        issue = value["issue"]
        failures = {(action, issue["status"]) for action in issue["actions"]}
        if failures <= explained:
            continue
        explained.update(failures)
        path = []
        while key is not None:
            path.append(key)
            key = successor[key]
        yield {**issue, "location": value["location"], "operation": value["operation"], "trace": path}


def _record(values, key, port, inputs, location, operation, rule, issue, literal=None, *, premises=None):
    node = dict(port=asdict(port), inputs=inputs, location=location, operation=operation,
                rule=rule)
    if premises is not None:
        node["premises"] = premises
    node["checks"] = _checks(values, _premises(node), issue)
    if (rule or operation in _GRIDS) and literal is not None:
        node["literal"] = list(literal) if isinstance(literal, tuple) else literal
    if rule == "gather":
        node["row_maps"] = [operation]
    elif rule == "species" and literal["endpoint"] != "node":
        node["row_maps"] = [literal["endpoint"]]
    elif operation in _ROW_MAPS:
        node["row_maps"] = list(_ROW_MAPS[operation])
    if issue:
        status, actions, reason = issue
        node["issue"] = dict(status=status, actions=list(actions), reason=reason)
    values[key] = node
    return key


def _activation(values, op, inputs, output):
    """Recognize a complete typed activation, never an arbitrary grid-valued subgraph."""
    if op.kind == "s2_swiglu":
        return inputs, []
    if op.kind != "s2_project":
        return None
    layout = values[inputs[0]]["port"]["irrep"]
    if not layout.startswith(f"grid:{output.irrep}:"):
        return None
    pending, members, boundary = deque(inputs), {}, {}
    nonlinear = sampled = False
    while pending:
        key = pending.popleft()
        if key in members:
            continue
        node = values[key]
        port, kind = node["port"], node["operation"]
        if port["domain"] != output.domain:
            return None
        if port["irrep"] == "0e":
            # Scalar gates on a grid still need their own proof.
            boundary[key] = None
            continue
        if port["irrep"] != layout:
            return None
        members[key] = None
        if kind == "s2_grid":
            source, = node["inputs"]
            if values[source]["port"]["irrep"] != output.irrep:
                return None
            boundary[source] = None
            sampled = True
        elif kind in _GRID_MAPS:
            # Multiplying by an external scalar alone is a linear grid map.
            nonlinear |= kind in _GRID_NONLINEAR or (
                kind == "mul" and all(values[k]["port"]["irrep"] == layout for k in node["inputs"])
            )
            pending.extend(node["inputs"])
        else:
            return None
    if sampled and nonlinear:
        return list(boundary), list(members)
    return None


def _trace(spec, state, programs, values, pipeline=None, *, sites=None):
    def source(name, port, initial=False):
        rule, issue = _input(spec, name, port, initial=initial)
        if pipeline is None:
            return [], rule, issue
        return pipeline.bind_input(name, port, initial, rule, issue)

    current = {}
    for name, port in state.items():
        inputs, rule, issue = source(name, port, initial=True)
        # _RecipeEmbed pads x into the degree-zero slot only at this width.
        if name == "s" and port.irrep == "sphere" and port.width == state["x"].width:
            inputs = [current["x"]]
            rule, issue = "sphere_seed", None
        current[name] = _record(values, f"initial.{name}", port, inputs, f"state.{name}", "initial", rule, issue)

    steps = []
    for step, name in enumerate(spec["schedule"]):
        program = programs[name]
        prefix = f"{step}.{name}"
        env = current.copy()

        def read(key):
            # A returns binding may point directly to an external input.
            if key not in env:
                port = program.ports[key]
                inputs, rule, issue = source(key, port)
                env[key] = _record(values, f"{prefix}.input.{key}", port, inputs, f"inputs.{key}",
                                   "input", rule, issue)
            return env[key]

        lines = _instructions(spec["blocks"][name]["ops"], spec["schema"])
        for (position, _), op in zip(lines, program.ops, strict=True):
            keys = list(op.inputs)
            # These operations also read a direction from the geometry provider.
            if op.kind in _FRAME_OPS or _OPERATIONS.get(op.kind) in ("harmonics", "transport"):
                keys.append("direction")
            inputs = [read(k) for k in keys]
            ports = [program.ports[k] for k in (*keys, *op.outputs)]
            if pipeline is not None:
                inputs.extend(pipeline.implicit_inputs(op, _OPERATIONS.get(op.kind)))
            for out in op.outputs:
                rule, issue = _local(op, ports, program.sphere, program.ports[out])
                activation = _activation(values, op, inputs, program.ports[out]) if sites is not None else None
                premises = None
                if activation is not None:
                    rule = "spherical_activation"
                    issue = ("assumed", ("rotation", "inversion"), _RULES[rule])
                    premises, members = activation
                if op.kind in _FRAME_OPS and spec.get("sphere_backend", "fused") not in ("fused", "cg", "jd"):
                    rule, issue = None, ("unknown", ACTIONS, "Unverified edge frame convention.")
                env[out] = _record(values, f"{prefix}.{out}", program.ports[out], inputs,
                                   f"blocks.{name}.{position}", op.kind, rule, issue, op.literal, premises=premises)
                if activation is not None:
                    sites[env[out]] = dict(frame=program.ports[out].irrep, location=values[env[out]]["location"],
                                           operation=op.kind, inputs=premises, grid_values=members)
        # Rebind all carried states at once, even if the block swaps them.
        current = {k: read(v) for k, v in zip(state, program.returns, strict=True)}
        steps.append(dict(step=step, block=name, cutoff=program.cutoff or spec["cutoff"], returns=current))
    return steps


def _outputs(spec, state, steps):
    """Mirror the feature head's taps. Auxiliary fields always use the final state."""
    final = steps[-1]["returns"]
    source = spec.get("output_state", "x")
    if spec.get("output_field") == "edge_feature":
        yield "edge_feature", source, [final[source]], "feature"
        return
    mode = spec.get("output_mode", "feature")
    taps = steps[-1:] if mode == "feature" else steps
    yield "atom_feature", source, [step["returns"][source] for step in taps], mode
    extra = dict(spec.get("output_features", {}))
    if spec["vectors"]:
        extra.setdefault("atom_vector_feature", "v")
    if "sphere" in spec or "sphc" in spec:
        extra["atom_sphere_feature"] = "s" if "sphere" in spec else "chi"
    for field, key in extra.items():
        reduce = isinstance(key, dict)
        name = key["state"] if reduce else key
        if field == "atom_vector_feature" and state[name].irrep == "polynomial:2":
            yield "atom_l2_feature", name, [final[name]], "split"
        yield field, name, [final[name]], "channel_sum" if reduce else "feature"


def _frame_evidence(report):
    """Track changes of transverse axes separately from changes of world coordinates.

    Each edge has its own SO(2). No local value crosses an edge gather or
    reduction. The type checker enforces this before the rule walk.
    """
    values = report.get("values", {})
    if not any(v["operation"] in _FRAME_OPS for v in values.values()):
        return
    report["assumptions"].append(
        "On each nondegenerate edge use a proper orthonormal frame with the declared signed bond axis. "
        "The same frame and order convention apply to all local values on that edge. Frames used for "
        "forces must track the coordinates differentiably, away from chart singularities and clamps."
    )
    report["frames"] = dict(group="SO(2)", independent_per_edge=True, **report["graph"]["sphere"])
    # Keep the first missing premise on each live path, without tainting
    # unrelated outputs. A fixed world grid is independent of edge frames.
    blocked = {}
    for key, node in values.items():
        irrep = node["port"]["irrep"]
        source = next((blocked[k] for k in _premises(node) if k in blocked), None)
        world_grid = (node["operation"] in _GRID_MAPS | _GRIDS and
                      any(values[k]["port"]["irrep"].startswith("grid:sphere:") for k in [key, *node["inputs"]]))
        if source is None and (node["rule"] == "external" or (node["rule"] is None and not world_grid)):
            source = key
        if source is not None:
            blocked[key] = source
            node["gauge"] = "unknown"
        elif irrep == "local" or irrep.startswith("order:"):
            node["gauge"] = "covariant"
        else:
            node["gauge"] = "invariant"
    for outputs in (report.get("core_outputs", {}), report["outputs"]):
        for result in outputs.values():
            source = next((blocked[k] for k in result["inputs"] if k in blocked), None)
            result["gauge"] = "unknown" if source else "certified"
            if source:
                result["gauge_blocker"] = source


def _activation_evidence(report, sites):
    """Attribute assumptions to live outputs, even when another obligation still fails."""
    report["spherical_activation_assumptions"] = sites
    if not sites:
        return
    report["assumptions"].append(_RULES["spherical_activation"])
    for outputs in (report.get("core_outputs", {}), report["outputs"]):
        for result in outputs.values():
            live = _paths(report["values"], result["inputs"])
            deps = [key for key in sites if key in live]
            if not deps:
                continue
            result["assumption_sites"] = deps
            if result.get("gauge") == "certified" and any(sites[k]["frame"] == "local" for k in deps):
                result["gauge"] = "assumed"


def analyze_symmetry(spec, *, ff_id="FF01", stress=False, assume_spherical_activation=False):
    """Check a standalone or inline recipe Core, or a built force field.

    Source documents check the Core alone. A built model checks the layer stack
    in its current mode and reports energy and force obligations. Both scopes
    reason about the mathematical program, assuming faithful code generation.
    With the explicit activation hypothesis, dependent actions are marked
    "assumed". All other obligations still require their usual proofs.
    """
    from ...layers import BaseFFCore

    if type(assume_spherical_activation) is not bool:
        raise ValueError("assume_spherical_activation must be a boolean")
    sites = {} if assume_spherical_activation else None
    if isinstance(spec, BaseFFCore):
        from .model_symmetry import analyze_model

        report = analyze_model(spec, stress=stress, sites=sites)
    else:
        if stress:
            raise ValueError("stress requires a built model and a single periodic energy")
        report = _analyze_source(_source(spec, ff_id), sites=sites)
    _frame_evidence(report)
    if sites is not None:
        _activation_evidence(report, sites if report["outputs"] else {})
    return report


def _analyze_source(spec, pipeline=None, *, sites=None):
    state, programs = check_recipe(spec)
    values = {} if pipeline is None else pipeline.values
    outputs = {}
    report = dict(version=1, scope="recipe_core", schema=spec["schema"], declared_group=spec.get("equivariance_group"),
                  assumptions=list(ASSUMPTIONS), representations={}, rules={}, steps=[], values=values, outputs=outputs)
    # These heads or schedules have their own state transitions. Do not
    # substitute the ordinary node/edge state machine for them.
    if "clouds" in spec:
        from .cloud_symmetry import trace_clouds

        return trace_clouds(spec, state, programs, report, pipeline)
    for key in ("roles", "readout", "biknn", "spin_grid", "isolated_references"):
        if key in spec and (key != "isolated_references" or spec[key]):
            report["unsupported"] = f"No symmetry rule for the {key} execution path."
            return report
    if pipeline is not None:
        pipeline.check_programs(programs)
    steps = report["steps"] = _trace(spec, state, programs, values, pipeline, sites=sites)
    report["graph"] = dict(edge_convention=spec["edge_convention"], edge_set=spec.get("edge_set", "sr"))
    if "sphere" in spec:
        report["graph"]["sphere"] = dict(spec["sphere"])
    if any(v["port"]["domain"] == "triplet" for v in values.values()):
        report["graph"]["triplets"] = asdict(triplet_request(spec))
    report["representations"] = _representations(values)
    used = {v["rule"] for v in values.values()}
    report["rules"] = {key: text for key, text in _RULES.items() if key in used}
    for field, name, roots, mode in _outputs(spec, state, steps):
        checks = _checks(values, roots)
        diagnostics = list(_diagnostics(values, roots))
        if spec.get("equivariance_group") == "SO(3)" and checks["inversion"] in ("certified", "assumed"):
            # Respect the stated contract without inventing a counterexample.
            checks["inversion"] = "unknown"
            diagnostics.append(dict(status="unknown", actions=["inversion"], location="equivariance_group",
                                    operation="declaration", trace=[], reason="Only SO(3) was declared."))
        outputs[field] = dict(state=name, source_port=asdict(state[name]), mode=mode,
                              inputs=roots, checks=checks, diagnostics=diagnostics)
    return report


def require_symmetry(report, *requirements, output=None):
    """Require each action under exactly the hypotheses selected in analyze_symmetry."""
    if not requirements:
        raise ValueError("select at least one symmetry requirement")
    actions = []
    for requirement in requirements:
        if requirement != "gauge" and requirement not in ACTIONS and requirement not in GROUPS:
            raise ValueError(f"unknown symmetry requirement {requirement!r}")
        actions.extend(GROUPS.get(requirement, (requirement,)))
    outputs = report["outputs"]
    if not outputs:
        raise ValueError(report.get("unsupported", "no checked outputs"))
    if output is not None and output not in outputs:
        scope = "Core" if report["scope"] == "recipe_core" else "model"
        raise ValueError(f"unknown {scope} output {output!r}, available fields are {', '.join(outputs)}")
    for field in outputs if output is None else [output]:
        result = outputs[field]
        accepted = {"certified"}
        sites = report.get("spherical_activation_assumptions", {})
        if result.get("assumption_sites") and all(k in sites for k in result["assumption_sites"]):
            accepted.add("assumed")
        for action in actions:
            if action == "gauge":
                if "gauge" not in result:
                    raise ValueError("no edge frame contract on this program")
                if result["gauge"] not in accepted:
                    if result["gauge"] == "assumed":
                        raise ValueError(f"{field} gauge requires an explicit spherical activation assumption")
                    key = result["gauge_blocker"]
                    node = report["values"][key]
                    raise ValueError(f"{field} gauge unknown at {key} ({node['operation']})")
                continue
            status = result["checks"][action]
            if status not in accepted:
                cause = next(d for d in result["diagnostics"] if action in d["actions"] and d["status"] == status)
                trace = " -> ".join([*cause["trace"], field])
                raise ValueError(f"{field} {action} {status} at {cause['location']} "
                                 f"({cause['operation']}) — {cause['reason']} Path: {trace}")
