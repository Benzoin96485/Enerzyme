"""Local contracts for checked source instructions, before optimization.

A row selects a symmetry lemma and a separate pullback rule. Shape checking,
module identity and literal-dependent hypotheses still have to be checked at
the use site. In particular a new symmetry lemma never grants AD approval.
"""

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from types import MappingProxyType

from .spherical_symmetry import GRID_MAPS, GRIDS


@dataclass(frozen=True)
class OperatorContract:
    """Semantics shared by the source analyses of a typed operation.

    Implicit inputs supplement the explicit recipe operands. A predicate
    influences selection only. A row guard reads only a row count. A
    parameter layout is independent of rows. A row layout preserves the
    input's row correspondence and shape. Domains and branches name
    independent local hypotheses on the differentiated branch.
    """

    symmetry: str
    derivative: str
    implicit: tuple[str, ...] = ()
    predicate: int | None = None
    row_guard: int | None = None
    layout: str | None = None
    domains: tuple[str, ...] = ()
    branches: tuple[str, ...] = ()
    parameters: tuple[str, ...] = ()
    resolver: Callable | None = field(default=None, repr=False)

    # Transfer of a disappearing row's order through the local map.
    # Specialized reductions and unreviewed maps have no implicit zero rule.
    boundary: str | None = None
    # For domain factors y = b^a, b is the shifted operand. Its domain
    # condition alone cannot establish y's order. A two-sided magnitude
    # bound |b| = Θ(t^p) and D^k b = O(t^(p-k)) give D^k y = O(t^(ap-k)).
    # A window declares its exponent at the cutoff directly.
    exponent: int | float | None = None
    # Row incidence for branch differences and gates. A gather pulls a
    # field back along a named projection. Reductions pool its fibers.
    row_map: tuple[str, ...] = ()

    def resolve(self, literal=None, *, training=True, arity=None):
        """Specialize a declaration before binding the implicit operands.

        Literals come from the checked instruction. Arity distinguishes
        optional operands. A standalone source must admit training, including
        stochastic effects. Specialization leaves the declaration untouched.
        """
        if self.resolver is None:
            return self
        return self.resolver(replace(self, resolver=None), literal, training, arity)


def _skip_empty(base):
    return replace(base, implicit=(*base.implicit, "receiver_rows"), row_guard=1,
                   branches=(*base.branches, "empty_graph"))


def _divide(base, literal, training, arity):
    if not isinstance(literal, dict):
        return base
    # Only the initializer is checked for a learned divisor. Checkpoint and
    # optimizer updates need not preserve a nonzero value.
    if literal.get("trainable"):
        base = replace(base, parameters=("denominator",), domains=(*base.domains, "nonzero_parameter"))
    return _skip_empty(base) if literal.get("skip_empty") else base


def _dropout(base, literal, training, arity):
    # At p=1 the nonempty branch is deterministic but still differs from x.
    if training and literal and literal["p"] > 0 and literal.get("skip_empty"):
        return _skip_empty(base)
    return base


def _feature_norm(base, literal, training, arity):
    # Only a second operand can skip the update on persistent feature rows.
    return replace(base, row_guard=1, branches=("empty_rows",)) if arity == 2 else base


def _power_window(base, literal, training, arity):
    return replace(base, exponent=literal["power"]) if literal else base


def _switch_window(base, literal, training, arity):
    # Both flat ends of a C^k smoothstep agree through derivative k.
    return replace(base, exponent=literal["order"] + 1) if literal else base


def _when(kind, applies):
    def resolve(base, literal, training, arity):
        return replace(base, branches=(*base.branches, kind)) if applies(literal or {}) else base

    return resolve


def _registry(define):
    contracts = {}

    def add(symmetry, derivative, names, **kwargs):
        if derivative not in {"chain", "attention", "drude", "species", "spin", "output", "unreviewed"}:
            raise ValueError(f"Unknown derivative rule {derivative!r}")
        contract = OperatorContract(symmetry, derivative, **kwargs)
        for name in names.split():
            if name in contracts:
                raise ValueError(f"Duplicate operator contract for {name}")
            contracts[name] = contract

    define(add)
    return MappingProxyType(contracts)


def _recipe(add):
    """Schema 1 and 2. Specialized lemmas are refined against typed ports."""
    add("angular_sum", "chain", "angular_bilinear")
    add("attention", "attention", "attention", implicit=("topology",),
        resolver=_when("active_set", lambda opt: opt.get("normalization", "softmax") in ("softmax", "dpa4")),
        boundary="attention", row_map=("segment", "receiver"))
    add("axial", "chain", "axial_product", branches=("branch",))
    add("axial_linear", "chain", "axial_linear", implicit=("direction", "frame"), boundary="preserve")
    add("balance", "chain", "equilibrate_charge", implicit=("batch_seg",),
        resolver=_when("fallback", lambda opt: opt.get("fallback") == "uniform"))
    add("batch_normalization", "chain", "irreps_batch_norm")
    add("bilinear", "chain", "bilinear channel_outer", boundary="product")
    add("cartesian", "chain", "cartesian_contract cartesian_couple stf_apply stf_outer", boundary="product")
    add("cartesian", "chain", "cartesian_project", boundary="preserve")
    add("cartesian", "chain", "stf_trace_cube vector_tensor_invariants")
    add("channels", "chain", "add concat sub", boundary="mix")
    add("channels", "chain", "head_split split split_widths", boundary="preserve")
    add("channels", "chain", "replace_scalar roll_channels")
    add("complex", "chain", "focus_so2_linear so2_uv", boundary="local")
    add("complex", "chain", "so2_complex", boundary="mix")
    add("complex", "chain", "so2_linear", boundary="affine")
    add("contract", "chain", "contract", boundary="product")
    add("copy_norm", "chain", "irreps_norm")
    add("copy_normalization", "chain", "irreps_shifted_layer_norm")
    add("couple", "chain", "couple", boundary="product")
    add("degree_mix", "chain", "degree_mix path_mix")
    add("degree_norm", "chain", "coupled_rms sphc_invariants tensor_rms")
    add("degree_norm", "chain", "degree_rms", branches=("branch",))
    add("degree_norm", "chain", "vector_norm", resolver=_when("extremum", lambda opt: opt.get("norm_type") == "max_min"))
    add("degree_projection", "chain", "degree_projection")
    add("density", "chain", "density_normalize", branches=("branch",))
    add("dot", "chain", "channel_gram cross_gram degree_bilinear irreps_dot scalar_vector_gram")
    add("dot", "chain", "degree_dot dot", boundary="product")
    add("dropout", "chain", "dropout", resolver=_dropout)
    add("dyad", "chain", "cartesian_powers")
    add("dyad", "chain", "cartesian_dyad", branches=("branch",), boundary="free")
    add("edge_residual", "chain", "edge_residual", implicit=("receiver_rows",), row_guard=2, branches=("empty_graph",))
    add("edge_residual", "chain", "row_residual", row_guard=2, branches=("empty_rows",))
    add("feature_norm", "chain", "feature_norm", resolver=_feature_norm)
    add("field", "chain", "multipole_field")
    add("fragment", "chain", "fragment_mean", implicit=("fragments",), branches=("branch",))
    add("fragment", "chain", "fragment_receiver fragment_sender", implicit=("fragments",), branches=("branch",),
        boundary="free")
    add("fragment", "chain", "sum_fragment_edges", implicit=("fragments",), branches=("branch",),
        boundary="sum")
    add("fragment", "chain", "fragment_residual", implicit=("fragment_rows",), row_guard=2, branches=("empty_rows",))
    axial = _when("axial", lambda opt: not opt.get("projection_smoothing"))
    add("frame_pair", "chain", "frame_pair", implicit=("topology",), resolver=axial)
    add("frame_reduce", "chain", "frame_reduce", resolver=axial)
    add("gate", "chain", "degree_gate degree_modulate density_product head_mul irreps_head_mul irreps_scale mul "
        "sphc_gate weighted_channels", boundary="product")
    add("gate", "chain", "focus_gate so2_gate sphere_gate", boundary="local")
    for endpoint in ("receiver", "sender"):
        add("gather", "chain", endpoint, implicit=("topology",), boundary="free", row_map=("gather", endpoint))
    for leg in ("incoming", "outgoing"):
        add("gather", "chain", leg, implicit=("triplets",), row_map=("gather", leg))
    add("gaunt", "chain", "gaunt_bispectrum")
    add("graph_drop_path", "chain", "graph_drop_path", implicit=("batch_seg",))
    add("graph_softmax", "chain", "graph_softmax", implicit=("batch_seg",))
    add("grid", "chain", "s2_grid s2_project", boundary="preserve")
    add("grid", "chain", "s2_swiglu")
    add("harmonics", "chain", "cartesian_harmonics polynomial_harmonics", boundary="local")
    add("harmonics", "chain", "neighbor_harmonics")
    add("harmonics", "chain", "harmonics irreps_harmonics irreps_so3_harmonics unit_harmonics",
        implicit=("direction",), boundary="free")
    add("irrep_gate", "chain", "irreps_gate")
    add("irrep_gate", "chain", "irreps_sigmoid_gate", boundary="local")
    add("layout", "chain", "degree irreps_to_sphere irreps_unpack sphere_to_irreps", boundary="preserve")
    add("layout", "chain", "degree_scalars irreps_bilinear_split irreps_embed irreps_pack")
    add("layout", "chain", "split_degrees", boundary="local")
    add("lift", "chain", "rotate_inv rotate_transpose", implicit=("direction", "frame"), branches=("branch",),
        boundary="preserve")
    add("linear", "chain", "basis_projection linear_no_bias zero_linear_no_bias", boundary="preserve")
    add("linear", "chain", "linear", boundary="affine")
    add("linear", "chain", "zero_linear", boundary="local")
    add("linear", "chain", "species_linear", implicit=("Za",))
    add("matrix", "chain", "matrix_pack matrix_split stf_matrix")
    add("monomial", "chain", "cartesian_basis", boundary="local")
    add("neighbors", "chain", "mask_neighbors neighbor_receiver neighbor_sender neighbor_softmax "
        "neighbor_value_sum sum_neighbors")
    add("nonlocal", "chain", "euclidean_attention", implicit=("Ra", "batch_seg"))
    add("norm", "chain", "norm")
    add("norm", "chain", "pair_distance", boundary="local")
    add("normalize", "chain", "normalize_moment", domains=("nonzero_mass",), boundary="domain", exponent=-1)
    add("ones", "chain", "ones", layout="rows", boundary="free")
    add("orders", "chain", "dynamic_degree_mix", boundary="local")
    add("orders", "chain", "so2_merge", boundary="mix")
    add("orders", "chain", "so2_modulate", boundary="product")
    add("orders", "chain", "so2_split", boundary="preserve")
    add("other", "chain", "sum_other_receiver", implicit=("topology",), boundary="sum",
        row_map=("reduce", "receiver"))
    add("performer", "chain", "performer", implicit=("batch_seg",), branches=("branch",))
    add("phase_product", "chain", "so2_product", boundary="local")
    add("power_filter", "chain", "power_mix", implicit=("receiver_rows",), row_guard=2,
        branches=("empty_graph",), boundary="empty_zero")
    add("power_filter", "chain", "power_filter", layout="parameter")
    add("power_norm", "chain", "power_norm")
    add("product", "chain", "matrix_product")
    add("projection", "chain", "cartesian_conditioned cartesian_linear cartesian_path_mix focus_so3_linear "
        "irreps_conditioned orthonormal_probe")
    add("projection", "chain", "irreps_affine irreps_linear irreps_linear_rs", boundary="affine")
    add("projection", "chain", "so3_linear", boundary="local")
    add("radial_attention", "chain", "sinc_attention")
    add("reduce", "chain", "index_add_receiver sum_receiver", implicit=("topology",),
        boundary="sum", row_map=("reduce", "receiver"))
    add("reduce", "chain", "sum_sender", implicit=("topology",), boundary="sum", row_map=("reduce", "sender"))
    add("reduce", "chain", "mean_receiver", implicit=("topology",), boundary="mean",
        row_map=("reduce", "receiver"))
    add("reduce", "chain", "sum_triplets", implicit=("triplets",),
        row_map=("reduce", "outgoing"))
    add("rejection", "chain", "rejection_inner", boundary="local")
    add("rejection", "chain", "vector_rejection")
    add("reverse", "chain", "edge_reverse", implicit=("topology", "vij_sr"), boundary="preserve",
        row_map=("reverse",))
    add("rotary", "chain", "rotary_dot", boundary="local")
    add("rotate", "chain", "rotate", implicit=("direction", "frame"), branches=("branch",), boundary="preserve")
    add("route", "chain", "bank_join")
    add("rows", "chain", "node_sum row_gather row_sum")
    add("scalar", "chain", "abs relu leaky_relu", branches=("kink",), boundary="preserve")
    add("scalar", "chain", "head_norm head_score mix_modes normalized_smooth_leaky_relu scaled_activation "
        "smooth_leaky_relu", boundary="local")
    add("scalar", "chain", "asinh channel_bias coordination coordination_scale descriptor_calibration expert_sum "
        "fourier_basis gated_mlp gaussian_grid head_linear learned_sum mish "
        "repeat_channels residual_mlp residual_stack rotary tempered")
    add("scalar", "chain", "exp_normal", boundary="window")
    add("scalar", "chain", "gelu normalized_silu shifted_softplus silu silut tanh", boundary="preserve")
    add("scalar", "chain", "head_dot order_contract", boundary="product")
    add("scalar", "chain", "layer_norm radial_mlp", boundary="affine")
    add("scalar", "chain", "sigmoid softplus", boundary="free")
    add("scalar", "chain", "complex_contract mps_phase", branches=("branch",))
    add("scalar", "chain", "ones_like", layout="rows", boundary="free")
    add("scalar", "chain", "clamp", branches=("clamp",), boundary="local")
    add("scalar", "chain", "channel_max", branches=("extremum",), boundary="local")
    add("scalar", "chain", "divide_offset distance_divide", domains=("nonzero_shift",), boundary="domain", exponent=-1)
    add("scalar", "chain", "sqrt", domains=("positive_root",), boundary="domain", exponent=.5)
    add("scalar", "chain", "rsqrt_offset", domains=("positive_shift",), boundary="domain", exponent=-.5)
    add("scalar", "chain", "sqrt_offset", domains=("positive_shift",), boundary="domain", exponent=.5)
    add("scalar", "chain", "power_window", branches=("radial_clip",), boundary="window", resolver=_power_window)
    add("scalar", "chain", "windowed_sine", branches=("radial_clip",), boundary="window", exponent=6)
    add("scalar", "chain", "switch_window", branches=("switch",), boundary="window", resolver=_switch_window)
    add("scalar", "chain", "normalize_receiver", implicit=("receiver_rows",), branches=("receiver_floor",),
        boundary="mass", row_map=("segment", "receiver"))
    add("scalar", "chain", "pair_radial_mlp", implicit=("topology",), boundary="local")
    add("scalar", "chain", "species_gates", implicit=("topology",))
    add("scalar", "chain", "where_lt", predicate=0, branches=("predicate",), boundary="select")
    add("scalar", "species", "species_mlp", implicit=("Za",))
    add("scale", "chain", "divide", resolver=_divide, boundary="preserve")
    add("scale", "chain", "bounded_scale", boundary="local")
    add("scale", "chain", "channel_scale learned_scale scale tanh_channel_scale variance_scale",
        boundary="preserve")
    add("shell", "chain", "shell_decay")
    add("shell", "chain", "shell_gate", boundary="product")
    add("shell", "chain", "shell_scale", boundary="preserve")
    add("shell", "chain", "shell_mix", implicit=("receiver_rows",), row_guard=2,
        branches=("empty_graph",), boundary="empty_zero")
    add("shell", "chain", "shell_filter", layout="parameter")
    add("shell_invariants", "chain", "density_invariants")
    add("site_pairs", "chain", "site_neighbors", implicit=("topology",))
    add("site_pairs", "chain", "site_vectors", implicit=("topology",), boundary="local")
    add("site_update", "chain", "site_step")
    add("slot_dot", "chain", "slot_attention")
    add("slot_norms", "chain", "slot_invariants", branches=("branch",))
    add("slots", "chain", "slot_gather slot_join slot_mean slot_reverse slot_split")
    add("softmax", "attention", "softmax_receiver", implicit=("topology",), boundary="attention",
        row_map=("segment", "receiver"))
    add("species", "chain", "species", implicit=("Za", "endpoint"), boundary="free")
    add("species", "chain", "species_select", implicit=("Za", "endpoint"), boundary="select")
    add("sphere_norm", "chain", "irreps_layer_norm irreps_rms_norm sphere_norm")
    add("sphere_seed", "chain", "sphere_seed")
    add("spherical_quadrature", "chain", "lebedev_product")
    add("spin", "spin", "spin_convolution")
    add("symmetric", "chain", "irreps_symmetric")
    add("symmetric_product", "chain", "anticommutator matrix_square")
    add("tensor_product", "chain",
        "channel_product irreps_channelwise irreps_depthwise irreps_depthwise_shared irreps_fc "
        "irreps_tp sparse_cg", boundary="product")
    add("tensor_product", "chain", "group_sparse_cg irreps_fc_rs irreps_square irreps_uuu")
    add("transport", "chain", "transport_sum", implicit=("direction", "topology"))
    add("wigner_sum", "chain", "wigner_sum")
    add("zero", "chain", "cartesian_zeros", layout="rows")
    add("zonal", "chain", "zonal_seed", boundary="preserve")


def _cloud(add):
    """The lifted graph has its own layouts even for familiar spellings."""
    add("anchor_attention", "chain", "anchor_attention")
    add("cartesian", "chain", "contract")
    add("channels", "chain", "add scale")
    add("cloud_moments", "chain", "cloud_moments")
    add("cloud_norm", "chain", "cloud_norm")
    add("cloud_pairs", "chain", "cloud_pairs", branches=("branch",))
    add("cloud_shape", "chain", "cloud_shape")
    add("cloud_sum", "chain", "cloud_sum")
    add("gaussian_overlap", "chain", "gaussian_overlap")
    add("intra_cloud", "chain", "intra_cloud")
    add("restore_edges", "chain", "restore_edges")
    add("scalar_map", "chain", "attention_projection bond_projection cloud_features cloud_filters "
        "cloud_radial gaussian_shells message_projection scalar_memory")
    add("site_step", "chain", "move_cloud site_step")
    add("vector_memory", "chain", "vector_memory")


def _layers(add):
    """Applied only after exact-class and instance checks in model_symmetry."""
    add("affine", "chain", "AtomicAffineLayer")
    add("biknn", "chain", "BiKNNGeometryLayer", branches=("branch",))
    add("charge", "chain", "ChargeConservationLayer")
    add("coulomb", "chain", "ElectrostaticEnergyLayer")
    add("dipole", "output", "AtomicCharge2DipoleLayer")
    add("dispersion", "chain", "GrimmeD3EnergyLayer TSQDODispersionEnergyLayer")
    add("dispersion", "chain", "GrimmeD4EnergyLayer", branches=("branch",))
    add("distance", "chain", "DistanceLayer")
    add("drude", "drude", "DrudeEnergyLayer", branches=("branch",))
    add("edge_energy", "chain", "EdgeEnergyReduceLayer")
    add("edge_readout", "chain", "EdgeReadout")
    add("electronic", "chain", "AtomicStateEmbeddingLayer ChargeSpinEmbeddingLayer ElectronicEmbedding")
    add("fixed_embedding", "chain", "ScalarDenseEmbedding ScalarResidualMLPEmbedding GraphScalarBroadcastEmbedding")
    add("embedding_sum", "chain", "GatherAtomEmbedding")
    add("energy", "chain", "EnergyReduceLayer")
    add("ewald", "chain", "EwaldElectrostaticEnergyLayer", branches=("branch",))
    add("force", "output", "ForceLayer")
    add("hirshfeld", "chain", "HirshfeldReadout")
    add("irrep_embedding", "chain", "EquiformerNodeEmbedding")
    add("irrep_readout", "chain", "BOTNetEnergyReadout MACEEnergyReadout")
    add("packed_embedding", "chain", "XPaiNNEmbeddingLayer")
    add("pair_radial", "chain", "PairChemicalRadialLayer PairGaussianRBFLayer RadialWindowLayer "
        "SpeciesGaussianRBFLayer")
    add("pair_radial", "chain", "CAMPRadialLayer", branches=("branch",))
    add("polar", "chain", "PolarFieldLayer")
    add("radial", "chain", "BernsteinRBFLayer BesselRBFLayer SmoothBesselRBFLayer DPA4ProjectionLayer EdgeEnvelopeLayer "
        "ExpNormalSmearing ExponentialBernsteinRBFLayer ExponentialGaussianRBFLayer "
        "FACTORadialLayer GaussianRBFLayer PENNeRadialLayer PathRadialLayer")
    add("radial", "chain", "DPA3RadialLayer GRACERadialLayer HyFFRadialLayer SphericalBesselRadialLayer "
        "SubgraphRadialLayer", branches=("branch",))
    add("radial", "chain", "SphericalBesselRBFLayer", branches=("radial_clip",), boundary="window", exponent=1)
    add("range", "chain", "RangeSeparationLayer", branches=("branch",))
    add("readout", "chain", "CACEEnergyReadout CAMPEnergyReadout FACTOEnergyReadout HierachicalReadout "
        "NormalizedEnergyReadout SimpleReadout")
    add("readout", "chain", "GRACEEnergyReadout",
        resolver=_when("fractional", lambda opt: opt.get("head") == "finnis_sinclair"))
    add("reference", "chain", "IsolatedAtomResidualLayer")
    add("repulsion", "chain", "ScreenedZBLRepulsionEnergyLayer StandardZBLRepulsionEnergyLayer "
        "ZBLRepulsionEnergyLayer", branches=("branch",))
    add("role_readout", "chain", "RoleReadout")
    add("site_prior", "chain", "VirtualSiteEmbeddingLayer")
    add("site_readout", "chain", "VirtualSiteReadoutLayer")
    add("smooth_radial", "chain", "DPA4CRadialLayer DPA4RadialLayer", branches=("branch",))
    add("softened", "chain", "SoftenedDispersionEnergyLayer")
    add("species_embedding", "chain", "FACTOAtomEmbedding NuclearEmbedding OneHotAtomEmbedding RandomAtomEmbedding")
    add("sphere", "chain", "EquiformerV2FeedForwardReadout SphereSampleReadout")
    add("vector_readout", "chain", "EquivariantScalarLayer", branches=("branch",))
    add("weighted_coulomb", "chain", "WeightedCoulombEnergyLayer", branches=("branch",))


def _source(add):
    """Synthetic nodes. Their local action is supplied by the producer."""
    add("context", "chain", "model_input initial input feature final isolated_copy degree_zero "
        "A2H A2L H2A restore partition write_bank per_block sum_taps split "
        "multipole_kernel polar_update quadrature quaternion_frame CloudReadout ReadoutHead XPaiNNHead")
    add("context", "chain", "selection membership polar_balance polar_project", branches=("branch",))
    add("context", "output", "right_deformation")
    add("context", "unreviewed", "binding")


RECIPE = _registry(_recipe)
CLOUD = _registry(_cloud)
LAYERS = _registry(_layers)
SOURCE = _registry(_source)
_FAMILIES = {"recipe": RECIPE, "cloud": CLOUD, "layer": LAYERS, "source": SOURCE}


def operator_contract(operation, *, family="recipe"):
    """Look up the immutable contract in the specified source language.

    Unknown operations raise KeyError. A contract selects the checks to run.
    Use analyze_symmetry for a verdict on concrete operands and options.
    """
    return _FAMILIES[family][operation]


def node_contract(node):
    """No implicit contract for mistyped, missing or unreviewed instructions."""
    base = _FAMILIES.get(node.get("family"), {}).get(node["operation"])
    if base is None:
        return None
    contract = base.resolve(node.get("literal"), training=node.get("training", True),
                            arity=len(node.get("inputs", ())))
    if node["rule"] in ("spin_frame", "edge_frame", "lift", "neighborhood", "fragment"):
        if "branch" not in contract.branches:
            return replace(contract, branches=(*contract.branches, "branch"))
    return contract


def grid_operand(node):
    """Grid samples admit coordinate AD even if no local group action is known."""
    op = node["operation"]
    return node.get("family") == "recipe" and (
        op in GRIDS or (op in GRID_MAPS and node["port"]["irrep"].startswith("grid:"))
    )


_SCALAR_GATES = frozenset(("clamp", "kink", "extremum", "switch", "radial_clip", "receiver_floor"))


def selects_branch(node, branches, index):
    """An operand can participate both in a formula and in its selection."""
    if index == 1 and "active_set" in branches:
        return True  # attention envelope
    if index == 0 and not _SCALAR_GATES.isdisjoint(branches):
        return True
    return node["rule"] == "range"


def grammar_operations():
    """Enumerate both grammars independently of the reviewed contracts."""
    from . import clouds, ir, v2

    return {
        "recipe": set(ir._ARITY) | set(ir._WITH_LITERAL) | set(v2._PLAIN) | set(v2._LITERAL),
        "cloud": clouds.operation_names(),
    }


def contract_coverage():
    """Compare each parser's accepted instructions with local proof rules."""
    result = {}
    for family, grammar in grammar_operations().items():
        registered = _FAMILIES[family]
        result[family] = dict(
            total=len(grammar),
            missing=sorted(grammar - registered.keys()),
            stale=sorted(registered.keys() - grammar),
            unreviewed=sorted(name for name, rule in registered.items() if rule.derivative == "unreviewed"),
        )
    return result
