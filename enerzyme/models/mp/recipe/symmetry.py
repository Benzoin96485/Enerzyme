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
import sys

from . import graph_symmetry as rows
from . import spherical_symmetry as grids
from .contractions import REDUCTIONS
from .geometry import triplet_request
from .ir import Port, _instructions, check_recipe, modelhub_entry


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
    **rows.RULES,
    **grids.RULES,
    "route": "Partition by fixed labels. Gather the corresponding query and source rows, update the selected "
             "banks, then invert the partition. Degree zero and zero padding commute with these row actions.",
    "spin": "Circular convolution is equivariant to discrete longitude shifts on the sampled frame.",
    "spin_frame": "The bond and weighted neighbor sum co-rotate. Their cross product is an axial normal.",
    "spin_cap": "Retain an unordered atom pair if either direction survives a distance-ranked neighbor cap.",
    "slots": "Gather, reverse and join corresponding slots, preserving the distinguished self slot.",
    "slot_components": "The directional components have a coordinate pullback on fixed slots. "
                       "Their scalar interpretation violates the rotation and inversion rules.",
    "fixed_phase_masks": "Real and imaginary channels are scalars. Reindexing both masks commutes with the "
                         "rowwise phase map and its fixed-mask pullback on a smooth branch.",
    "slot_norms": "Couple scalar channels with complete harmonic degrees, then take norms of all non-scalar blocks.",
    "slot_dot": "For each degree, Q and K multiply complete harmonics by scalar channels. The full dot product "
                "is invariant. Padding the contracted axis with zeros leaves the result unchanged.",
    "radial_attention": "Bias scalar attention scores by a shared function of pair distances and molecule masks.",
    "atom_embedding": "The default atom embedding has the input scalar action.",
    "geometry": "Use the stipulated scalar or polar action of a graph input.",
    "external": "The producer must establish the declared port action.",
    "gather": "Reindexing commutes with the row permutation and preserves the spatial action.",
    "triplets": "Distance tests and shared endpoints select corresponding incidence rows on a fixed graph.",
    "quaternion_frame": "The smoothed quaternion is assumed to define an orthogonal, bond-aligned frame.",
    "reduce": "Reindex the incident rows in the sum or mean. Its count is invariant.",
    "other": "Equality of the two endpoint indices is invariant under a common relabeling. Sum the remaining edges.",
    "edge_residual": "The existence of edges is invariant, so both branches use the same residual update.",
    "feature_norm": "Scalar row statistics and symmetric batch statistics commute with row permutation.",
    "rejection": "Subtract a scalar inner product times its direction. Both residuals retain the orthogonal action.",
    "degree_norm": "Norms of complete degree blocks are invariant. Rescale each block by invariant channel gains.",
    "gaunt": "The Gaunt integral contracts three complete harmonic degrees of even total parity to a scalar.",
    "multipoles": "Each kernel block transforms by conjugation on polar dipoles and optional even charges.",
    "field": "Apply each conjugated block to a matching source moment and sum at its receiver.",
    "phase_product": "Multiplication adds signed orders. Complex conjugation negates the second order.",
    "rotary": "The per-head phase commutes with common SO(2) rotations before the real inner product.",
    "degree_mix": "Mix channels with one matrix per degree, shared across orders. Optional RMS uses the whole block.",
    "degree_sum": "Sum window-weighted harmonics at the receiver, separately for every declared degree.",
    "power_filter": "Each parameter matrix acts on channels and is shared by all Cartesian components of its degree.",
    "power_norm": "Contract each ordered tensor power with itself over every Cartesian axis, then sum degrees.",
    "direct": "Project even scalar taps independently and sum, or sum the taps before a shared scalar projection.",
    "isolated": "The isolated copy follows the same node maps and empty incident sums under the same permutation.",
    "shell": "Apply the same radial map or scalar gain to every monomial of each symmetric tensor degree.",
    "monomial": "Use independent components of symmetric tensor powers, with multiplicities in the metric.",
    "shell_invariants": "Multinomial weights reconstruct full contractions of the symmetric Cartesian tensors.",
    "edge_frame": "Center coordinates on the molecule or neighborhood. The two cross products give axial and polar axes.",
    "frame_pair": "Project each polar endpoint on polar, axial and polar axes. Take the absolute axial component.",
    "frame_reduce": "The central projection on the axial axis changes sign under inversion. Its absolute "
                    "value and both polar projections are scalars in a co-transforming node frame.",
    "axial_linear": "In a bond frame, a shared real map on each signed order pair commutes with changes "
                    "of transverse axes. Conjugate the result back to the global frame.",
    "degree_projection": "The RMS over a complete degree and all channels is invariant. Apply the same "
                         "channel projection and optional gain at every magnetic order of that degree.",
    "graph_softmax": "Normalized exponentials commute with a permutation within each molecular segment.",
    "dropout": "Elementwise multiplication of scalar rows commutes with simultaneous reindexing of "
               "the features and the realized mask.",
    "graph_drop_path": "A single scalar mask per molecule commutes with every spatial representation.",
    "performer": "Project scalar features with a shared fixed matrix and use symmetric within-molecule reductions.",
    "nonlocal": "A shared phase shift cancels in query-key products. Molecular sums commute with reindexing. "
                "The isotropic integral depends only on squared pair distances.",
    "linear": "A shared channel matrix commutes with the spatial action. Bias requires 0e.",
    "channels": "Add, subtract, concatenate or split multiplicities with the same spatial action.",
    "bilinear": "A shared bilinear form on two sets of invariant scalar channels preserves the row action.",
    "gate": "Multiplying a representation by an invariant scalar preserves its action.",
    "scalar": "A row-wise function of invariant scalars is invariant.",
    "softmax": "Scalar scores normalize over a permuted receiver segment.",
    "norm": "Orthogonal transformations preserve the squared norm and the scalar regularizer.",
    "copy_norm": "Each complete copy has an invariant length. A shift before the norm must be fixed "
                 "by the action. A scalar offset after the norm is invariant.",
    "copy_normalization": "Center and bias only even scalars. Normalize using invariant copy lengths "
                          "and scale entire irreps, including in the zero branch.",
    "batch_normalization": "Batch statistics reduce over corresponding rows. Means and biases affect "
                           "only even scalars. Each variance and gain acts on a complete copy.",
    "l1": "Absolute component sums are invariant under inversion but depend on the coordinate axes.",
    "dot": "The inner product pairs two copies of the same orthogonal representation.",
    "contract": "Each summed spatial index pairs identical orthogonal actions. Free axes retain their actions.",
    "spherical_activation": "Assume the listed unproved actions of each complete spherical activation, "
                            "including independent changes of local edge frame for a local grid.",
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
    "balance": "Redistribute a scalar charge residual with invariant weights. A uniform prior preserves "
               "the total. Damping retains epsilon/(S+epsilon) of the deficit. Legacy switches at zero.",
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
    **rows.OPERATIONS,
    "bank_join": "route", "pair_radial_mlp": "scalar", "normalize_receiver": "scalar", "degree_dot": "dot",
    "spin_convolution": "spin", "species_gates": "scalar", "expert_sum": "scalar", "learned_scale": "scale",
    **dict.fromkeys(("slot_gather", "slot_reverse", "slot_split", "slot_join", "slot_mean"), "slots"),
    "slot_attention": "slot_dot", "sinc_attention": "radial_attention", "slot_invariants": "slot_norms",
    **dict.fromkeys(("sender", "receiver", "incoming", "outgoing"), "gather"),
    **dict.fromkeys(("sum_sender", "sum_receiver", "sum_triplets", "mean_receiver"), "reduce"),
    "sum_other_receiver": "other", "edge_residual": "edge_residual", "feature_norm": "feature_norm",
    **dict.fromkeys(("linear", "linear_no_bias", "zero_linear", "zero_linear_no_bias", "species_linear"), "linear"),
    **dict.fromkeys(("add", "sub", "concat", "split"), "channels"),
    "bilinear": "bilinear",
    "frame_reduce": "frame_reduce", "axial_linear": "axial_linear", "degree_projection": "degree_projection",
    "graph_softmax": "graph_softmax", "graph_drop_path": "graph_drop_path",
    "lebedev_product": "spherical_quadrature",
    **dict.fromkeys(("abs", "asinh", "channel_bias", "channel_max", "coordination", "coordination_scale",
                     "mish", "mix_modes", "silut", "where_lt"), "scalar"),
    **dict.fromkeys(("silu", "shifted_softplus", "radial_mlp", "power_window", "windowed_sine",
                     "clamp", "tanh", "gelu", "relu", "leaky_relu", "softplus", "normalized_silu", "tempered",
                     "sqrt", "sqrt_offset", "rsqrt_offset", "switch_window", "divide_offset", "gated_mlp",
                     "residual_stack", "residual_mlp", "species_mlp", "learned_sum", "repeat_channels"), "scalar"),
    "euclidean_attention": "nonlocal", "performer": "performer",
    "channel_outer": "bilinear", "cartesian_basis": "monomial", "density_product": "gate",
    **dict.fromkeys(("shell_filter", "shell_mix", "shell_gate", "shell_scale", "shell_decay"), "shell"),
    "density_invariants": "shell_invariants",
    "frame_pair": "frame_pair", "rotary": "scalar", "mps_phase": "scalar", "complex_contract": "scalar",
    "pair_distance": "norm", "species_select": "species",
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
    "cross_gram": "dot", "scalar_vector_gram": "dot", "channel_gram": "dot",
    "cartesian_harmonics": "harmonics", "orthonormal_probe": "projection",
    "vector_tensor_invariants": "cartesian", "gaunt_bispectrum": "gaunt", "descriptor_calibration": "scalar",
    "multipole_field": "field", "degree_rms": "degree_norm", "focus_gate": "gate",
    "focus_so3_linear": "projection", "focus_so2_linear": "complex", "dynamic_degree_mix": "orders",
    "so2_uv": "complex", "so2_product": "phase_product", "rotary_dot": "rotary", "so2_gate": "gate",
    "scaled_activation": "scalar", "bounded_scale": "scale",
    "vector_rejection": "rejection", "rejection_inner": "rejection",
    **dict.fromkeys(("vector_norm", "tensor_rms", "coupled_rms", "sphc_invariants"), "degree_norm"),
    "roll_channels": "channels", "split_degrees": "layout",
    "polynomial_harmonics": "harmonics", "group_sparse_cg": "tensor_product",
    "contract": "contract",
    "density_normalize": "density",
    "scale": "scale",
    "channel_scale": "scale", "tanh_channel_scale": "scale",
    "cartesian_powers": "dyad", "power_filter": "power_filter", "power_mix": "power_filter",
    "power_norm": "power_norm",
    "stf_outer": "cartesian", "stf_apply": "cartesian", "stf_trace_cube": "cartesian",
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
    "irreps_embed": "layout", "irreps_bilinear_split": "layout",
    **dict.fromkeys(("irreps_linear", "irreps_linear_rs", "so3_linear", "irreps_affine",
                     "irreps_conditioned"), "projection"),
    **dict.fromkeys(("irreps_fc", "irreps_fc_rs", "irreps_tp", "irreps_square", "irreps_uuu",
                     "irreps_depthwise", "irreps_depthwise_shared"), "tensor_product"),
    "irreps_gate": "irrep_gate", "irreps_sigmoid_gate": "irrep_gate", "irreps_symmetric": "symmetric",
    "irreps_layer_norm": "sphere_norm", "irreps_rms_norm": "sphere_norm",
    "irreps_norm": "copy_norm", "irreps_shifted_layer_norm": "copy_normalization",
    "irreps_batch_norm": "batch_normalization", "irreps_scale": "gate", "irreps_dot": "dot",
    "degree_modulate": "gate", "degree_mix": "degree_mix", "degree_scalars": "layout",
    "weighted_channels": "gate", "channel_product": "tensor_product", "sphc_gate": "gate",
    "sparse_cg": "tensor_product", "irreps_channelwise": "tensor_product",
    "sphere_seed": "sphere_seed", "sphere_norm": "sphere_norm", "zonal_seed": "zonal",
    "rotate": "rotate", "rotate_inv": "lift", "rotate_transpose": "lift",
    **dict.fromkeys(("so2_split", "so2_merge", "so2_modulate"), "orders"),
    **dict.fromkeys(("so2_complex", "so2_linear"), "complex"),
    **dict.fromkeys(("split_widths", "head_split", "replace_scalar"), "channels"),
    **dict.fromkeys(("degree_gate", "sphere_gate", "head_mul", "irreps_head_mul"), "gate"),
    "attention": "attention",
}
# In particular a finite grid is not a collection of independent 0e values.
_DOMAINS = {"node", "edge", "triplet", "fragment", "fragment_edge", "neighbor", "fragment_neighbor",
            "slot", "slot_tail", "reverse_slot", "high", "low", "source", "joint"}
_FRAME_OPS = {"rotate", "rotate_inv", "rotate_transpose"}
_ROW_MAPS = {
    **{op: [index] for op, index in REDUCTIONS.items()},
    "mean_receiver": ["receiver"],
    "sum_other_receiver": ["sender", "receiver"],
    "edge_residual": ["receiver"],
    "softmax_receiver": ["receiver"],
    "attention": ["receiver"],
    "index_add_receiver": ["receiver"],
    "transport_sum": ["sender", "receiver"],
}
_PRIORITY = ("certified", "assumed", "conditional", "unknown", "violated")


def _global_layout(irrep):
    return (irrep in ("matrix", "stf_matrix", "sphere", "sphc", "stf:2") or irrep.startswith("irreps:")
            or re.fullmatch(r"[0-6][eo]|cartesian:[2-6]|stf:[34]|powers:[0-6]|polynomial:[12]|polynomial_degree:2", irrep))


def _representations(values, spec=None):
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
        elif irrep.startswith("rows:"):
            actions[irrep] = dict(rotation="identity", inversion=1, target=irrep.removeprefix("rows:"))
        elif irrep == "frame":
            actions[irrep] = dict(rotation="columns", inversion=[-1, 1, -1])
        elif irrep.startswith(("monomials:", "density:")):
            actions[irrep] = dict(rotation="symmetric_powers", metric="multinomial",
                                  max_rank=int(irrep.split(":")[1]))
        elif irrep.startswith("powers:"):
            actions[irrep] = dict(rotation="tensor_powers", terms=[
                dict(rank=r, inversion=(-1)**r) for r in range(int(irrep.split(":")[1]) + 1)
            ])
        elif irrep == "axial_paths":
            actions[irrep] = dict(rotation="direct_sum", basis="coupled_paths", inversion="mixed")
        elif irrep.startswith("multipole:"):
            actions[irrep] = dict(rotation="conjugation", moments=["0e", "1o"] if irrep == "multipole:4" else ["1o"])
        elif irrep.startswith("stf:") or irrep == "polynomial_degree:2":
            degree = int(irrep.split(":")[1])
            actions[irrep] = dict(rotation="wigner_d", degree=degree, inversion=(-1)**degree, basis=irrep)
        elif irrep.startswith("polynomial:") or (irrep == "sphc" and spec):
            degrees = spec["sphc"]["degrees"] if irrep == "sphc" else range(1, int(irrep.split(":")[1]) + 1)
            actions[irrep] = dict(rotation="direct_sum", basis="so3krates" if irrep == "sphc" else "polynomial",
                                  terms=[dict(degree=d, inversion=(-1)**d) for d in degrees])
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
        elif irrep in ("local", "local_uniform") or irrep.startswith("order:"):
            actions[irrep] = dict(rotation="edge_frame", gauge="so2",
                                  order=int(irrep.split(":")[1]) if ":" in irrep else "all_retained")
        elif irrep == "point":
            actions[irrep] = dict(rotation="wigner_d", degree=1, inversion=-1, translation="add")
    return actions


def _split_issue(options, right):
    """Test the actual slices against the two copies of the source layout."""
    from e3nn.o3 import Irreps

    higher = Irreps(options["out"])[1:]
    source = higher + higher
    failures = {}
    for (_, target), block in zip(higher, higher.slices()):
        width = block.stop - block.start
        start = 2 * block.start + int(right) * width
        for (_, actual), part in zip(source, source.slices()):
            offset = max(start, part.start)
            if offset >= min(start + width, part.stop):
                continue
            # A component selection between irreps intertwines rotations
            # only when it copies whole multiplets with matching m indices.
            if actual.l != target.l or (start - part.start) % target.dim:
                failures.setdefault("rotation", offset)
            if actual.p != target.p:
                failures.setdefault("inversion", offset)
    if failures:
        side = "right" if right else "left"
        details = ", ".join(f"{a} at component {i}" for a, i in failures.items())
        return ("violated", tuple(failures),
                f"Degree-major slicing of the two higher-degree copies breaks {details} in the {side} "
                "factor (zero-based, excluding scalars). Use copy_major: true for new weights.")


def _finite_waves(op):
    return (op.kind == "euclidean_attention" and op.literal.get("integration", "lebedev") == "lebedev"
            and op.literal.get("max_frequency") != 0)


def _local(op, ports, sphere, output, *, stochastic=True):
    if op.kind in grids.GRIDS or (op.kind in grids.GRID_MAPS and any(p.irrep.startswith("grid:") for p in ports)):
        return None, ("unknown", ("rotation", "inversion"),
                      "Finite spherical sampling needs a quadrature and aliasing bound for this action.")
    rule = _OPERATIONS.get(op.kind)
    if op.kind == "dropout":
        if stochastic and 0 < op.literal["p"] < 1:
            return "dropout", ("conditional", ACTIONS,
                               "Reuse the scalar dropout mask and permute its rows with the input.")
        rule = "channels"
    if rule is None:
        return None, ("unknown", ACTIONS, f"No symmetry rule for {op.kind}.")
    for port in ports:
        if rule == "spin" and port.domain == "operator" and port.irrep == "spin":
            continue
        if (rule in ("slots", "slot_dot", "radial_attention", "slot_norms")
                and port.domain == "operator" and port.irrep.startswith("biknn:")):
            continue
        if rule in ("slots", "neighbors") and port.domain == "slot" and port.irrep == "mask":
            continue
        if rule == "field" and port.domain == "operator" and port.irrep in ("multipole:3", "multipole:4"):
            continue
        if rule in ("frame_pair", "frame_reduce") and port.irrep == "frame":
            continue
        if port.domain in ("edge", "node") and port.irrep.startswith(("density:", "monomials:")):
            if rule in ("monomial", "shell", "shell_invariants", "gate", "gather", "reduce", "scale", "channels"):
                continue
        if rule == "shell" and port.domain == "parameter" and port.irrep.startswith("shell_filter:"):
            continue
        if rule == "power_filter" and port.domain == "parameter" and port.irrep.startswith("power_filter:"):
            continue
        local = port.domain == "edge" and (port.irrep in ("local", "local_uniform") or port.irrep.startswith("order:"))
        if port.irrep == "axial_paths" and op.kind in ("axial_product", "neighbor_value_sum", "sub", "path_mix"):
            continue
        if (port.domain in ("neighbor", "fragment_neighbor") and port.irrep in ("index", "mask")
                and rule in ("neighbors", "wigner_sum")):
            continue
        row_map = rule in ("rows", "angular_sum", "edge_residual") and port.irrep.startswith("rows:")
        if not (port.domain in _DOMAINS or rows.domain(port.domain)) or not (row_map or local or _global_layout(port.irrep)):
            return None, ("unknown", ACTIONS, f"Unsupported {op.kind} layout {port.domain}/{port.irrep}.")
    if stochastic and op.kind == "mps_phase" and op.literal["dropout"]:
        return "fixed_phase_masks", ("conditional", ACTIONS,
                                     "Reuse both stochastic masks of mps_phase and permute each with its input rows.")
    if stochastic and (
        (op.kind in ("slot_attention", "sinc_attention") and op.literal["atten_dropout"])
        or (op.kind in ("gated_mlp", "residual_stack", "residual_mlp") and op.literal.get("dropout"))
        or (op.kind == "species_mlp" and any(line[1] == "dropout" for line in op.literal.get("ops", ())))
    ):
        return None, ("unknown", ACTIONS, f"{op.kind} requires a contract for the stochastic masks.")
    if op.kind == "channel_scale" and output.irrep.startswith("irreps:"):
        return None, ("unknown", ACTIONS, "Independent gains on flat magnetic components need not agree.")
    if op.kind in ("irreps_norm", "irreps_shifted_layer_norm") and op.literal.get("component_shift", 0):
        from .irreps import _layout

        layout = _layout(ports[0])
        broken = []
        if any(m and ir.l for m, ir in layout):
            broken.append("rotation")
        if any(m and ir.p == -1 for m, ir in layout):
            broken.append("inversion")
        if broken:
            return rule, ("violated", tuple(broken),
                          "A nonzero component_shift before taking lengths picks a direction for l > 0 "
                          "and changes the length under inversion for odd parity. Use a post-norm offset.")
    if op.kind == "irreps_bilinear_split" and output.irrep != "0e" and not op.literal.get("copy_major", True):
        return rule, _split_issue(op.literal, output == ports[-1])
    if op.kind == "graph_drop_path" and stochastic and op.literal:
        return rule, ("conditional", ACTIONS, "The same graph mask must be used on each transformed molecule.")
    if op.kind == "axial_linear":
        return rule, ("conditional", ("rotation", "inversion"),
                      "The regularized quaternion must align the bond exactly and define an orthogonal frame.")
    if op.kind == "path_mix" and sphere.lmax >= 1:
        return rule, ("violated", ("inversion",),
                      "The 1 x 1 -> 1 axial path is even, but the output vector is odd. "
                      "Select just that path on two perpendicular vectors. "
                      "Restrict mixing to paths of the requested parity to remove this obstruction.")
    if op.kind == "wigner_sum":
        return rule, ("violated", ("inversion",),
                      "For harmonic order k the 1 x k -> k path has the opposite parity to the output. "
                      "One neighbor and a vector transverse to the displacement give a nonzero generator "
                      "acting on the harmonic. Natural parity would exclude this path.")
    if op.kind == "spin_convolution":
        groups = ports[0].width // op.literal["group_channels"]
        # Inversion reflects the longitude about a half turn. On an even
        # grid this differs from reversing the samples by a cyclic shift.
        if ports[1].coefficients >= 4 and ports[1].coefficients % 2 == 0 and output.width > groups:
            return rule, ("violated", ("inversion",),
                          "One latitude with samples (1,2,0,...) and kernel (1,2,0,...) gives "
                          "(5,2,2) versus (4,4,1) up to zeros and permutations under longitude reversal. "
                          "SiLU sums differ. With other channels zero, GroupNorm preserves the difference.")
        return rule, ("unknown", ("inversion",),
                      "A reflection reverses the longitude orientation. A learned circular kernel "
                      "followed by a nonlinear pool need not respect that reversal.")
    if _finite_waves(op):
        return rule, ("violated", ("rotation",),
                      "At a nonzero frequency the finite Lebedev sum of plane waves is not radial. "
                      "A finite set of nonzero wave vectors cannot be invariant under every rotation.")
    if op.kind == "irreps_so3_harmonics":
        return rule, ("violated", ("inversion",),
                      "The odd degrees of harmonics of a polar vector change sign, contrary to all-even labels.")
    if rule == "rotary" and sphere.mmax:
        if op.inputs[0] == op.inputs[1]:
            # Per order the self-score is cos(m phase) times the squared norm.
            return rule, None
        return rule, ("violated", ("inversion",),
                      "Conjugation reverses the rotary phase. At order one, query 1, key i and an invariant "
                      "angle pi/2 give -1 before and +1 after reflection, before head scaling.")
    if op.kind == "so2_uv" and op.literal["weight_type"] == "w1":
        return "orders", None
    if rule == "complex" and sphere.mmax > 0 and output.irrep != "0e":
        if op.kind in ("so2_linear", "focus_so2_linear", "so2_complex"):
            return rule, ("violated", ("inversion",),
                          "A transverse reflection conjugates each order pair. For a unit imaginary path "
                          "and real input 1, conjugating the result gives -i while reflecting first gives i. "
                          "Real weights commute with conjugation. Proper rotations are unaffected.")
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
    if not initial and "spin_grid" in spec and name == "spin_frame":
        if spec["spin_grid"].get("angular_smoothing"):
            # Both longitude arguments are scalar under proper rotations.
            # When the frame or azimuth degenerates the fixed stencil has
            # unit weight and never selects a laboratory direction.
            return "spin_frame", None
        return "spin_frame", ("conditional", ("rotation",),
                              "A degenerate neighbor sum fixes longitude using a laboratory axis. "
                              "The spin grid needs a co-rotating frame or invariance to fractional bin shifts.")
    if not initial and "biknn" in spec and name in (
            "slot_graph", "slot_rbf", "slot_harmonics", "slot_valid", "node_direction"):
        if name == "slot_harmonics" and spec["biknn"]["edge_lmax"] > 0:
            return "slot_components", ("violated", ("rotation", "inversion"),
                          "Raw degree-one harmonics rotate as a polar vector and change sign under inversion. "
                          "Their components do not have the declared scalar action.")
        return "slots", ("conditional", ("permutation",), "BiKNN selection, ties and padding must reindex consistently.")
    if not initial and name == "node_position" and ("neighbors" in spec or "fragments" in spec):
        return "center", None
    if not initial and port.domain in ("neighbor", "fragment_neighbor", "fragment", "fragment_edge"):
        return "neighborhood" if port.domain == "neighbor" else "fragment", None
    if not initial and name == "field_operator" and "multipoles" in spec:
        return "multipoles", None
    if not initial and "local_frame" in spec and name == "node_frame":
        return "edge_frame", ("conditional", ("rotation", "inversion"),
                              "An empty neighborhood or centroid distance below 1e-6 selects fixed world axes.")
    if not initial and "local_frame" in spec and name in ("edge_frame", "frame_direction"):
        return "edge_frame", None
    if not initial and (rows.domain(port.domain) or port.irrep.startswith("rows:")):
        return rows.graph_input(name, port)
    if not (port.domain in _DOMAINS or rows.domain(port.domain)) or not _global_layout(port.irrep):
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
                    "bond_vector", "bond_direction", "total_charge", "attributes", "sh"):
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


def _diagnostics(values, roots, *, all_causes=False):
    """Explain the first failure of each kind, or group every distinct live local issue."""
    successor = _paths(values, roots)
    explained = set()
    groups = {}
    # Values are inserted in execution order. Keep all local issues in the
    # proof graph, but avoid expanding a path for every use in a long schedule.
    for key, value in values.items():
        if key not in successor or "issue" not in value:
            continue
        issue = value["issue"]
        failures = {(action, issue["status"]) for action in issue["actions"]}
        if all_causes:
            cause = (value["operation"], issue["status"], tuple(issue["actions"]), issue["reason"])
            if cause in groups:
                groups[cause]["occurrences"] += 1
                continue
        elif failures <= explained:
            continue
        explained.update(failures)
        path = []
        while key is not None:
            path.append(key)
            key = successor[key]
        evidence = {**issue, "location": value["location"], "operation": value["operation"], "trace": path}
        if all_causes:
            groups[cause] = dict(evidence, occurrences=1)
        else:
            yield evidence
    yield from groups.values()


def symmetry_obligations(report, *, output=None):
    """List every distinct live premise per output, including explicitly assumed sites.

    Group repeated operations by status, affected actions and reason. Each entry
    includes one example path and counts values, not paths through shared nodes.
    An unsupported program raises instead of returning a misleading empty list.
    """
    outputs = report["outputs"]
    if not outputs:
        raise ValueError(report.get("unsupported", "no checked outputs"))
    if output is not None and output not in outputs:
        raise ValueError(f"unknown output {output!r}, available fields are {', '.join(outputs)}")
    result = []
    for field in outputs if output is None else [output]:
        item = outputs[field]
        for cause in _diagnostics(report["values"], item["inputs"], all_causes=True):
            result.append(dict(cause, output=field))
        for cause in item["diagnostics"]:
            if cause["operation"] == "declaration":
                result.append(dict(cause, output=field, occurrences=1))
    return result


def _literal(value):
    if isinstance(value, (list, tuple)):
        return [_literal(x) for x in value]
    if isinstance(value, dict):
        return {k: _literal(v) for k, v in value.items()}
    return value


def _record(values, key, port, inputs, location, operation, rule, issue, literal=None, *, premises=None):
    node = dict(port=asdict(port), inputs=inputs, location=location, operation=operation,
                rule=rule)
    # Both parameter factories borrow a layout from a typed operand. The
    # numerical tensor itself never reaches the factory or its pullback.
    if operation in ("power_filter", "shell_filter"):
        node["layout_inputs"], node["inputs"] = inputs, []
    if premises is not None:
        node["premises"] = premises
    if rule in ("dropout", "fixed_phase_masks"):
        node["mask_contract"] = dict(
            domain=port.domain, masks=["real", "imaginary"] if rule == "fixed_phase_masks" else ["features"],
            pathwise="Reuse each realized mask on corresponding rows at the same call.",
            in_distribution="The joint law of masks must be invariant under the row permutation. "
                            "Independent Bernoulli draws with shared probability suffice locally.",
        )
    node["checks"] = _checks(values, _premises(node), issue)
    if (rule or operation in grids.GRIDS) and literal is not None:
        node["literal"] = _literal(literal)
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


def _trace(spec, state, programs, values, pipeline=None, *, quadrature, sites=None):
    def source(name, port, initial=False):
        rule, issue = _input(spec, name, port, initial=initial)
        inputs = []
        if rule == "multipoles":
            inputs = ["geometry.multipoles"]
        elif pipeline is not None:
            inputs, rule, issue = pipeline.bind_input(name, port, initial, rule, issue)
        if "spin_grid" in spec and not initial and (port.domain == "edge" or name == "spin_frame"):
            inputs = [*inputs, "topology.spin"]
        if rule == "neighborhood":
            inputs.append("topology.neighbors")
        if rule == "views":
            inputs.extend(f"topology.views.{edge}" for edge in dict.fromkeys(rows.view_edges(spec, port)))
        if rule == "fragment" and port.domain == "fragment_neighbor":
            inputs.append("topology.fragment_neighbors")
        return inputs, rule, issue

    if "multipoles" in spec and any("field_operator" in program.fixed_inputs for program in programs.values()):
        options = dict(charges=False, backend="auto")
        options.update(spec["multipoles"])
        keys = [] if pipeline is None else [pipeline.read(pipeline.core, k, "Core")
                                            for k in ("idx_i", "idx_j", "vij_lr")]
        selected = _record(values, "topology.multipoles", Port("edge", "index", 1), keys, "multipoles",
                           "selection", "multipoles", None, options)
        # Dense storage zeros inactive pairs. Sparse storage compacts them.
        # Both representations need the live displacement in the kernel.
        layout = "multipole:4" if options["charges"] else "multipole:3"
        _record(values, "geometry.multipoles", Port("operator", layout, 1), [selected, *keys[2:]],
                "multipoles", "multipole_kernel", "multipoles", None, options)
    if "spin_grid" in spec:
        keys = [] if pipeline is None else [*pipeline.topology, pipeline.read(pipeline.core, "Dij_sr", "Core")]
        reason = "The symmetric cap breaks ties by edge order. Corresponding pairs must survive reindexing."
        _record(values, "topology.spin", Port("edge", "index", 1), keys, "spin_grid", "selection", "spin_cap",
                ("conditional", ("permutation",), reason))

    # Distance sorting is intrinsic to the program. Reordering a parent
    # graph can change the selected subset at a tie across the cap.
    cap = ("conditional", ("permutation",),
           "A distance tie across the neighbor cap can select different sources after reindexing. "
           "Require a strict gap at the cap or corresponding selected rows.")
    for edge, config in spec.get("edge_views", {}).items():
        keys = [] if pipeline is None else [*pipeline.topology, pipeline.read(pipeline.core, "Dij_sr", "Core"),
                                           pipeline.read(pipeline.core, "vij_sr", "Core")]
        _record(values, f"topology.views.{edge}", Port(f"edges:{edge}", "index", 1), keys,
                f"edge_views.{edge}", "selection", "views", rows.view_issue(edge, config, cap), config)
    if "neighbors" in spec:
        keys = [] if pipeline is None else [*pipeline.topology, pipeline.read(pipeline.core, "vij_sr", "Core")]
        _record(values, "topology.neighbors", Port("neighbor", "index", 1),
                keys, "neighbors", "selection", "neighborhood", cap, spec["neighbors"])
    if "fragments" in spec:
        mode = spec["fragments"]["mode"]
        keys = [] if pipeline is None else pipeline.fragment_inputs()
        issue = None
        if mode not in ("precomputed", "single_linkage"):
            actions = ("permutation",) if mode == "kmeans" else ACTIONS
            reason = (f"{mode} must preserve cluster membership up to relabeling. A fixed random seed "
                      "can select different physical atoms after permutation. Check co-permuted cluster_ids.")
            issue = ("conditional", actions, reason)
        _record(values, "topology.fragments", Port("node", "index", 1), keys, "fragments", "membership",
                "fragment", issue)
        if "max_neighbors" in spec["fragments"]:
            _record(values, "topology.fragment_neighbors", Port("fragment_neighbor", "index", 1),
                    ["topology.fragments", *keys], "fragments", "selection", "neighborhood", cap, spec["fragments"])
    current = {}
    banks = None
    if "roles" in spec:
        from .role_symmetry import Banks

        banks = Banks(spec, state, values, pipeline)
        current.update(banks.initial())
    for name, port in state.items():
        if banks and name == "s":
            continue
        inputs, rule, issue = source(name, port, initial=True)
        # _RecipeEmbed pads x into the degree-zero slot only at this width.
        if name == "s" and port.irrep == "sphere" and port.width == state["x"].width:
            inputs = [current["x"]]
            rule, issue = "sphere_seed", None
        if port.irrep == "sphc" and spec["sphc"]["init"] == "weighted_sum":
            inputs = []
            for field, p in (("sh", Port("edge", "sphc", port.width)), ("window", Port("edge", "0e", 1))):
                keys, lemma, problem = source(field, p)
                inputs.append(_record(values, f"initial.input.{field}", p, keys, f"inputs.{field}",
                                      "input", lemma, problem))
            if pipeline is not None:
                inputs.extend(pipeline.topology)
            rule, issue = "degree_sum", None
        current[name] = _record(values, f"initial.{name}", port, inputs, f"state.{name}", "initial", rule, issue)

    steps = []
    for step, name in enumerate(spec["schedule"]):
        program = programs[name]
        prefix = f"{step}.{name}"
        if banks:
            env, target = banks.bind(prefix, program, current, spec["blocks"][name]["route"])
        else:
            env = current.copy()
        stochastic = pipeline is None or pipeline.stochastic(step)
        triplets = None
        if any(op.kind in ("incoming", "outgoing", "sum_triplets") for op in program.ops):
            request = triplet_request(spec, spec["blocks"][name].get("cutoff"))
            parents = [] if pipeline is None else list(pipeline.topology)
            if pipeline is not None and request.cutoff is not None:
                length = pipeline.read(pipeline.core, "Dij_sr", "Core")
                if length not in parents:
                    parents.append(length)
            triplets = _record(values, f"{prefix}.topology.triplets", Port("triplet", "index", 1),
                               parents, "triplets", "selection", "triplets", None, asdict(request))

        def read(key):
            # A returns binding may point directly to an external input.
            if key not in env:
                port = program.ports[key]
                inputs, rule, issue = source(key, port)
                if rule == "fragment":
                    inputs.append("topology.fragments")
                env[key] = _record(values, f"{prefix}.input.{key}", port, inputs, f"inputs.{key}",
                                   "input", rule, issue)
            return env[key]

        lines = _instructions(spec["blocks"][name]["ops"], spec["schema"])
        for (position, _), op in zip(lines, program.ops, strict=True):
            keys = list(op.inputs)
            # These operations also read a direction from the geometry provider.
            if op.kind in _FRAME_OPS or op.kind in ("harmonics", "unit_harmonics", "irreps_harmonics",
                                                    "irreps_so3_harmonics", "transport_sum", "axial_linear"):
                keys.append("direction")
            inputs = [read(k) for k in keys]
            ports = [program.ports[k] for k in (*keys, *op.outputs)]
            if op.kind in ("incoming", "outgoing", "sum_triplets"):
                inputs.append(triplets)
            elif pipeline is not None:
                if op.kind == "cartesian_harmonics":
                    inputs = pipeline.harmonic_inputs(op, inputs)
                inputs.extend(pipeline.implicit_inputs(op, _OPERATIONS.get(op.kind)))
            if _OPERATIONS.get(op.kind) == "fragment":
                inputs.append("topology.fragments")
            if _finite_waves(op):
                issue = ("conditional", ("inversion",),
                         "The sampled directions require equal-weight antipodal pairs for exact inversion.")
                inputs.append(_record(values, f"{prefix}.{op.outputs[0]}.grid", Port("operator", "lebedev", 1),
                                      [], f"blocks.{name}.{position}", "quadrature", "nonlocal", issue))
            for out in op.outputs:
                rule, issue = _local(op, ports, program.sphere, program.ports[out], stochastic=stochastic)
                if op.kind in ("wigner_sum", "neighbor_value_sum") and not values[inputs[-2]].get("zero_on_padding"):
                    rule, issue = None, ("unknown", ACTIONS, "Neighbor weights must vanish on padded slots.")
                site = grids.quadrature(values, op, inputs, program.ports[out], program.sphere)
                premises = None
                if op.kind == "row_gather" and op.inputs[1] == "bond_representative" and rule == "rows":
                    # A raw index into the first directed row need not co-transform.
                    # Erase that obligation only for orientation-independent distances.
                    radial, index = inputs[:2]
                    even = (op.inputs[0] == "rbf" if pipeline is None else pipeline.distance_only(values[radial]))
                    if even and values[index]["rule"] == "bond":
                        rule = "representative"
                        premises = [radial, *values[index]["inputs"]]
                if site is not None:
                    rule, issue = grids.decision(site, assume=sites is not None)
                    premises = site["inputs"]
                if op.kind in _FRAME_OPS:
                    backend = spec.get("sphere_backend", "fused")
                    polar_recursive = backend == "recursive" and spec.get("rotation_type") == "polar"
                    if not polar_recursive and backend in ("recursive", "quaternion"):
                        issue = ("conditional", ("rotation", "inversion"),
                                 "Smooth quaternion normalization needs exact axis alignment and orthogonality. "
                                 "A positive epsilon perturbs both identities.")
                        if (backend == "quaternion" and op.kind == "rotate_inv"
                                and program.sphere.mmax < program.sphere.lmax
                                and spec.get("inverse_rescale", "retained") == "retained"):
                            # The frame premise and the defect in the diagonal
                            # map are independent, including under inversion.
                            frame = _record(values, f"{prefix}.{out}.frame", Port("edge", "frame", 1),
                                            inputs[1:], f"blocks.{name}.{position}", "quaternion_frame",
                                            "quaternion_frame", issue)
                            inputs = [inputs[0], frame]
                            issue = ("violated", ("rotation",),
                                     "The retained-row inverse gain scales only part of a global degree. "
                                     "It does not commute with rotations mixing retained and omitted orders. "
                                     "Use inverse_rescale=degree for a uniform gain within every degree.")
                    elif not polar_recursive and backend not in ("polar", "fused"):
                        rule, issue = None, ("unknown", ACTIONS, "Unverified edge frame convention.")
                literal = op.literal
                if op.kind == "rotate_inv" and spec.get("sphere_backend") == "quaternion":
                    literal = dict(inverse_rescale=spec.get("inverse_rescale", "retained"))
                if op.kind == "equilibrate_charge":
                    from ...layers.electrostatics import CHARGE_BALANCE_EPS

                    mode = (literal or {}).get("mode", "legacy")
                    literal = dict(epsilon=CHARGE_BALANCE_EPS)
                    literal.update({"fallback": "uniform"} if mode == "legacy" else {"mode": mode})
                env[out] = _record(values, f"{prefix}.{out}", program.ports[out], inputs,
                                   f"blocks.{name}.{position}", op.kind, rule, issue, literal, premises=premises)
                if op.kind in _FRAME_OPS:
                    values[env[out]]["frame_backend"] = backend
                    if polar_recursive:
                        values[env[out]]["rotation_type"] = "polar"
                if rows.padding(op, values, inputs):
                    values[env[out]]["zero_on_padding"] = True
                if site is not None:
                    key = env[out]
                    site["location"] = values[key]["location"]
                    if pipeline is not None:
                        pipeline.check_grid(site, key, name, out, program.sphere)
                    quadrature[key] = site
                    if rule == "spherical_activation":
                        sites[key] = {k: site[k] for k in ("frame", "location", "operation", "inputs", "grid_values")}
                        sites[key]["actions"] = list(issue[1])
        # Rebind all carried states at once, even if the block swaps them.
        if banks:
            current = banks.update(prefix, current, target, read(program.returns[1]))
        else:
            current = {k: read(v) for k, v in zip(state, program.returns, strict=True)}
        steps.append(dict(step=step, block=name, cutoff=program.cutoff or spec["cutoff"], returns=current))
    return steps


def _outputs(spec, state, steps):
    """Mirror the feature head's taps. Auxiliary fields always use the final state."""
    final = steps[-1]["returns"]
    source = spec.get("output_state", "x")
    if head := spec.get("readout"):
        taps = steps[-1:] if head["mode"] == "final" else steps
        for field in head["fields"]:
            yield field, source, [step["returns"][source] for step in taps], head["mode"]
        return
    if spec.get("output_field") == "edge_feature":
        yield "edge_feature", source, [final[source]], "feature"
        return
    mode = spec.get("output_mode", "feature")
    taps = steps[-1:] if mode == "feature" else steps
    yield "atom_feature", source, [step["returns"][source] for step in taps], mode
    if spec.get("isolated_references"):
        yield "isolated_atom_feature", source, [step["returns"][source] for step in taps], mode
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
    scaled_polar = any(v.get("rotation_type") == "polar" for v in values.values())
    if scaled_polar or any(v.get("frame_backend") == "polar" for v in values.values()):
        report["frames"]["polar"] = dict(
            axis="y", order_pairs=["+m", "-m"], inverse="degree_scaled_adjoint" if scaled_polar else "adjoint",
            proof="The least-aligned helper gives a proper frame. Any other choice differs by a roll. "
                  "Selecting whole signed pairs, applying the adjoint and uniform degree gains intertwine it.",
        )
        report["assumptions"].append(
            "Polar frames require bond lengths above the 1e-12 unit-direction clamp and ideal CG tables. "
            "Both signed rows of each retained order use the same frame. Derivatives are branchwise."
        )
    # Keep the first missing premise on each live path, without tainting
    # unrelated outputs. A fixed world grid is independent of edge frames.
    blocked = {}
    for key, node in values.items():
        irrep = node["port"]["irrep"]
        source = next((blocked[k] for k in _premises(node) if k in blocked), None)
        world_grid = (node["operation"] in grids.GRID_MAPS | grids.GRIDS and
                      any(values[k]["port"]["irrep"].startswith("grid:sphere:") for k in [key, *node["inputs"]]))
        if source is None and (node["rule"] == "external" or (node["rule"] is None and not world_grid)):
            source = key
        if source is not None:
            blocked[key] = source
            node["gauge"] = "unknown"
        elif irrep in ("local", "local_uniform") or irrep.startswith("order:"):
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
    quadrature = report.get("spherical_quadrature", {})
    if sites is not None:
        report["spherical_activation_assumptions"] = sites
    if not quadrature:
        return
    report["assumptions"].append(grids.ASSUMPTION)
    if sites:
        report["assumptions"].append(_RULES["spherical_activation"])
    for outputs in (report.get("core_outputs", {}), report["outputs"]):
        for result in outputs.values():
            live = _paths(report["values"], result["inputs"])
            projections = [key for key in quadrature if key in live]
            if projections:
                result["quadrature_sites"] = projections
            deps = [key for key in projections if sites and key in sites]
            if not deps:
                continue
            result["assumption_sites"] = deps
            if result.get("gauge") == "certified" and any(sites[k]["frame"] == "local" for k in deps):
                result["gauge"] = "assumed"


def analyze_symmetry(spec, *, ff_id="FF01", stress=False, assume_spherical_activation=False,
                     bound_spherical_products=False, spherical_radius=None, frame_min_length=None):
    """Check a standalone or inline recipe Core, or a built force field.

    Source documents check the Core alone. A built model checks the layer stack
    in its current mode and reports energy and force obligations. Both scopes
    reason about the mathematical program, assuming faithful code generation.
    Spherical quadrature uses ideal tables. The explicit activation hypothesis
    applies only to actions left open by the quadrature rules. Dependent
    actions are marked "assumed". On a built model, bound_spherical_products
    also bounds isolated bilinear products using the stored table entries.
    spherical_radius requests local SiLU bounds on an assumed coefficient
    ball. frame_min_length bounds Wigner matrices given a lower bound
    on chart input lengths. Numerical options leave strict checks intact.
    """
    from ...layers import BaseFFCore

    if type(assume_spherical_activation) is not bool:
        raise ValueError("assume_spherical_activation must be a boolean")
    if type(bound_spherical_products) is not bool:
        raise ValueError("bound_spherical_products must be a boolean")
    if frame_min_length is not None:
        if type(frame_min_length) not in (float, int) or not 0 < frame_min_length <= sys.float_info.max:
            raise ValueError("frame_min_length must be finite and positive")
        if not isinstance(spec, BaseFFCore):
            raise ValueError("frame_min_length requires a built model with stored tables")
    if spherical_radius is not None:
        if (type(spherical_radius) not in (int, float) or not 0 <= spherical_radius <= sys.float_info.max):
            raise ValueError("spherical_radius must be finite and nonnegative")
        if not isinstance(spec, BaseFFCore):
            raise ValueError("spherical_radius requires a built model with stored tables")
    sites = {} if assume_spherical_activation else None
    if isinstance(spec, BaseFFCore):
        from .model_symmetry import analyze_model

        report = analyze_model(spec, stress=stress, sites=sites, bound_spherical_products=bound_spherical_products,
                               spherical_radius=spherical_radius)
    else:
        if bound_spherical_products:
            raise ValueError("bound_spherical_products requires a built model with stored tables")
        if stress:
            raise ValueError("stress requires a built model and a single periodic energy")
        report = _analyze_source(_source(spec, ff_id), sites=sites)
    rows.graph_assumptions(report)
    _frame_evidence(report)
    if frame_min_length is not None:
        from .frame_bounds import model_frame_bounds

        report["frame_bounds"] = model_frame_bounds(spec, report, frame_min_length)
    _activation_evidence(report, {} if sites is not None and not report["outputs"] else sites)
    if isinstance(spec, BaseFFCore):
        from .derivatives import analyze_derivatives

        report["derivatives"] = analyze_derivatives(report)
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
    if pipeline is not None:
        pipeline.check_programs(programs)
    quadrature = {}
    steps = report["steps"] = _trace(spec, state, programs, values, pipeline, quadrature=quadrature, sites=sites)
    if quadrature:
        report["spherical_quadrature"] = quadrature
    report["graph"] = dict(edge_convention=spec["edge_convention"], edge_set=spec.get("edge_set", "sr"))
    if "spin_grid" in spec:
        report["graph"]["spin_grid"] = dict(spec["spin_grid"])
    if "fragments" in spec:
        report["graph"]["fragments"] = spec["fragments"]["mode"]
    if "neighbors" in spec:
        report["graph"]["neighbors"] = spec["neighbors"]["max_neighbors"]
    if ("bond_graph" in spec or "edge_views" in spec or any(v["rule"] == "reverse" for v in values.values())):
        report["graph"]["image_matching"] = True
    if "sphere" in spec:
        report["graph"]["sphere"] = dict(spec["sphere"])
    if any(v["port"]["domain"] == "triplet" for v in values.values()):
        report["graph"]["triplets"] = asdict(triplet_request(spec))
    if "roles" in spec:
        from .role_symmetry import outputs as role_outputs

        report["graph"]["water"] = spec["roles"]["water"]
        fields = role_outputs(values, steps[-1]["returns"])
    else:
        fields = ((field, name, roots, mode, state[name]) for field, name, roots, mode in _outputs(spec, state, steps))
    for field, name, roots, mode, port in fields:
        if head := spec.get("readout"):
            issue = None
            if (head.get("dropout") or head.get("block_keep_prob", 1) < 1) and (
                    pipeline is None or any(m.training for m in pipeline.core.head.modules())):
                issue = ("unknown", ACTIONS, "Direct readout needs a contract for the stochastic masks.")
            port = Port("node", "0e", head.get("ensemble_size", 1))
            roots = [_record(values, f"head.{field}", port, roots, "readout", mode, "direct", issue)]
        elif field in ("atom_vector_feature", "atom_l2_feature") and port.irrep == "polynomial:2":
            irrep = "1o" if field == "atom_vector_feature" else "polynomial_degree:2"
            port = Port(port.domain, irrep, port.width, 5 if field == "atom_l2_feature" else None)
            roots = [_record(values, f"head.{field}", port, roots, "output_features", "split", "layout", None)]
        elif field == "isolated_atom_feature":
            roots = [_record(values, f"head.{field}", port, roots, "isolated_references",
                             "isolated_copy", "isolated", None)]
        checks = _checks(values, roots)
        diagnostics = list(_diagnostics(values, roots))
        if spec.get("equivariance_group") == "SO(3)" and checks["inversion"] in ("certified", "assumed"):
            # Respect the stated contract without inventing a counterexample.
            checks["inversion"] = "unknown"
            diagnostics.append(dict(status="unknown", actions=["inversion"], location="equivariance_group",
                                    operation="declaration", trace=[], reason="Only SO(3) was declared."))
        outputs[field] = dict(state=name, source_port=asdict(port), mode=mode,
                              inputs=roots, checks=checks, diagnostics=diagnostics)
    report["representations"] = _representations(values, spec)
    used = {v["rule"] for v in values.values()}
    report["rules"] = {key: text for key, text in _RULES.items() if key in used}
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
