"""Local contracts for checked source instructions, before optimization.

A row selects a symmetry lemma and a separate pullback rule. Shape checking,
module identity and literal-dependent hypotheses still have to be checked at
the use site. In particular a new symmetry lemma never grants AD approval.
"""

from dataclasses import dataclass
from types import MappingProxyType

from .spherical_symmetry import GRID_MAPS, GRIDS


@dataclass(frozen=True)
class OperatorContract:
    """Semantics shared by the source analyses of a typed operation.

    Implicit inputs supplement the explicit recipe operands. A predicate
    influences selection only. A parameter layout is independent of rows.
    A row layout preserves the input's row correspondence and shape.
    Conditions name local hypotheses on a smooth branch, not continuity proofs.
    """

    symmetry: str
    derivative: str
    implicit: tuple[str, ...] = ()
    predicate: int | None = None
    layout: str | None = None
    condition: str | None = None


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
    add("attention", "attention", "attention", implicit=("topology",), condition="attention")
    add("axial", "chain", "axial_product", condition="branch")
    add("axial_linear", "chain", "axial_linear", implicit=("direction", "frame"))
    add("balance", "chain", "equilibrate_charge", implicit=("batch_seg",), condition="fallback")
    add("batch_normalization", "chain", "irreps_batch_norm")
    add("bilinear", "chain", "bilinear channel_outer")
    add("cartesian", "chain", "cartesian_contract cartesian_couple cartesian_project stf_apply stf_outer "
        "stf_trace_cube vector_tensor_invariants")
    add("channels", "chain", "add concat head_split replace_scalar roll_channels split split_widths sub")
    add("complex", "chain", "focus_so2_linear so2_complex so2_linear so2_uv")
    add("contract", "chain", "contract")
    add("copy_norm", "chain", "irreps_norm")
    add("copy_normalization", "chain", "irreps_shifted_layer_norm")
    add("couple", "chain", "couple")
    add("degree_mix", "chain", "degree_mix path_mix")
    add("degree_norm", "chain", "coupled_rms sphc_invariants tensor_rms")
    add("degree_norm", "chain", "degree_rms", condition="branch")
    add("degree_norm", "chain", "vector_norm", condition="extrema")
    add("degree_projection", "chain", "degree_projection")
    add("density", "chain", "density_normalize", condition="branch")
    add("dot", "chain", "channel_gram cross_gram degree_bilinear degree_dot dot irreps_dot "
        "scalar_vector_gram")
    add("dropout", "chain", "dropout")
    add("dyad", "chain", "cartesian_powers")
    add("dyad", "chain", "cartesian_dyad", condition="branch")
    add("edge_residual", "chain", "edge_residual row_residual", implicit=("topology",))
    add("feature_norm", "chain", "feature_norm")
    add("field", "chain", "multipole_field")
    add("fragment", "chain", "fragment_mean fragment_receiver fragment_residual fragment_sender "
        "sum_fragment_edges", implicit=("fragments",), condition="branch")
    add("frame_pair", "chain", "frame_pair", implicit=("topology",), condition="axial")
    add("frame_reduce", "chain", "frame_reduce", condition="axial")
    add("gate", "chain", "degree_gate degree_modulate density_product focus_gate head_mul "
        "irreps_head_mul irreps_scale mul so2_gate sphc_gate sphere_gate "
        "weighted_channels")
    add("gather", "chain", "receiver sender", implicit=("topology",))
    add("gather", "chain", "incoming outgoing", implicit=("triplets",))
    add("gaunt", "chain", "gaunt_bispectrum")
    add("graph_drop_path", "chain", "graph_drop_path", implicit=("batch_seg",))
    add("graph_softmax", "chain", "graph_softmax", implicit=("batch_seg",))
    add("grid", "chain", "s2_grid s2_project s2_swiglu")
    add("harmonics", "chain", "cartesian_harmonics neighbor_harmonics polynomial_harmonics")
    add("harmonics", "chain", "harmonics irreps_harmonics irreps_so3_harmonics unit_harmonics", implicit=("direction",))
    add("irrep_gate", "chain", "irreps_gate irreps_sigmoid_gate")
    add("layout", "chain", "degree degree_scalars irreps_bilinear_split irreps_embed irreps_pack "
        "irreps_to_sphere irreps_unpack sphere_to_irreps split_degrees")
    add("lift", "chain", "rotate_inv rotate_transpose", implicit=("direction", "frame"), condition="branch")
    add("linear", "chain", "basis_projection linear linear_no_bias zero_linear zero_linear_no_bias")
    add("linear", "chain", "species_linear", implicit=("Za",))
    add("matrix", "chain", "matrix_pack matrix_split stf_matrix")
    add("monomial", "chain", "cartesian_basis")
    add("neighbors", "chain", "mask_neighbors neighbor_receiver neighbor_sender neighbor_softmax "
        "neighbor_value_sum sum_neighbors")
    add("nonlocal", "chain", "euclidean_attention", implicit=("Ra", "batch_seg"))
    add("norm", "chain", "norm pair_distance")
    add("normalize", "chain", "normalize_moment", condition="nonzero_mass")
    add("ones", "chain", "ones", layout="rows")
    add("orders", "chain", "dynamic_degree_mix so2_merge so2_modulate so2_split")
    add("other", "chain", "sum_other_receiver", implicit=("topology",))
    add("performer", "chain", "performer", implicit=("batch_seg",), condition="branch")
    add("phase_product", "chain", "so2_product")
    add("power_filter", "chain", "power_mix")
    add("power_filter", "chain", "power_filter", layout="parameter")
    add("power_norm", "chain", "power_norm")
    add("product", "chain", "matrix_product")
    add("projection", "chain", "cartesian_conditioned cartesian_linear cartesian_path_mix focus_so3_linear "
        "irreps_affine irreps_conditioned irreps_linear irreps_linear_rs "
        "orthonormal_probe so3_linear")
    add("radial_attention", "chain", "sinc_attention")
    add("reduce", "chain", "index_add_receiver mean_receiver sum_receiver sum_sender", implicit=("topology",))
    add("reduce", "chain", "sum_triplets", implicit=("triplets",))
    add("rejection", "chain", "rejection_inner vector_rejection")
    add("reverse", "chain", "edge_reverse", implicit=("topology", "vij_sr"))
    add("rotary", "chain", "rotary_dot")
    add("rotate", "chain", "rotate", implicit=("direction", "frame"), condition="branch")
    add("route", "chain", "bank_join")
    add("rows", "chain", "node_sum row_gather row_sum")
    add("scalar", "chain", "abs asinh channel_bias coordination coordination_scale "
        "descriptor_calibration distance_divide exp_normal expert_sum fourier_basis "
        "gated_mlp gaussian_grid gelu head_dot head_linear head_norm head_score "
        "layer_norm leaky_relu learned_sum mish mix_modes normalized_silu "
        "normalized_smooth_leaky_relu order_contract power_window "
        "radial_mlp relu repeat_channels residual_mlp residual_stack rotary "
        "scaled_activation shifted_softplus sigmoid silu silut smooth_leaky_relu "
        "softplus tanh tempered windowed_sine")
    add("scalar", "chain", "complex_contract mps_phase", condition="branch")
    add("scalar", "chain", "ones_like", layout="rows")
    add("scalar", "chain", "clamp", condition="clamp")
    add("scalar", "chain", "channel_max", condition="extremum")
    add("scalar", "chain", "divide_offset", condition="nonzero_shift")
    add("scalar", "chain", "sqrt", condition="positive_root")
    add("scalar", "chain", "rsqrt_offset sqrt_offset", condition="positive_shift")
    add("scalar", "chain", "switch_window", condition="switch")
    add("scalar", "chain", "normalize_receiver pair_radial_mlp species_gates", implicit=("topology",))
    add("scalar", "chain", "where_lt", predicate=0, condition="predicate")
    add("scalar", "species", "species_mlp", implicit=("Za",))
    add("scale", "chain", "bounded_scale channel_scale divide learned_scale scale tanh_channel_scale "
        "variance_scale")
    add("shell", "chain", "shell_decay shell_gate shell_mix shell_scale")
    add("shell", "chain", "shell_filter", layout="parameter")
    add("shell_invariants", "chain", "density_invariants")
    add("site_pairs", "chain", "site_neighbors site_vectors", implicit=("topology",))
    add("site_update", "chain", "site_step")
    add("slot_dot", "chain", "slot_attention")
    add("slot_norms", "chain", "slot_invariants", condition="branch")
    add("slots", "chain", "slot_gather slot_join slot_mean slot_reverse slot_split")
    add("softmax", "attention", "softmax_receiver", implicit=("topology",))
    add("species", "chain", "species species_select", implicit=("Za", "endpoint"))
    add("sphere_norm", "chain", "irreps_layer_norm irreps_rms_norm sphere_norm")
    add("sphere_seed", "chain", "sphere_seed")
    add("spherical_quadrature", "chain", "lebedev_product")
    add("spin", "spin", "spin_convolution")
    add("symmetric", "chain", "irreps_symmetric")
    add("symmetric_product", "chain", "anticommutator matrix_square")
    add("tensor_product", "chain", "channel_product group_sparse_cg irreps_channelwise irreps_depthwise "
        "irreps_depthwise_shared irreps_fc irreps_fc_rs irreps_square irreps_tp "
        "irreps_uuu sparse_cg")
    add("transport", "chain", "transport_sum", implicit=("direction", "topology"))
    add("wigner_sum", "chain", "wigner_sum")
    add("zero", "chain", "cartesian_zeros", layout="rows")
    add("zonal", "chain", "zonal_seed")


def _cloud(add):
    """The lifted graph has its own layouts even for familiar spellings."""
    add("anchor_attention", "chain", "anchor_attention")
    add("cartesian", "chain", "contract")
    add("channels", "chain", "add scale")
    add("cloud_moments", "chain", "cloud_moments")
    add("cloud_norm", "chain", "cloud_norm")
    add("cloud_pairs", "chain", "cloud_pairs", condition="branch")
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
    add("biknn", "chain", "BiKNNGeometryLayer", condition="branch")
    add("charge", "chain", "ChargeConservationLayer")
    add("coulomb", "chain", "ElectrostaticEnergyLayer")
    add("dipole", "output", "AtomicCharge2DipoleLayer")
    add("dispersion", "chain", "GrimmeD3EnergyLayer TSQDODispersionEnergyLayer")
    add("dispersion", "chain", "GrimmeD4EnergyLayer", condition="branch")
    add("distance", "chain", "DistanceLayer")
    add("drude", "drude", "DrudeEnergyLayer", condition="branch")
    add("edge_energy", "chain", "EdgeEnergyReduceLayer")
    add("edge_readout", "chain", "EdgeReadout")
    add("electronic", "chain", "AtomicStateEmbeddingLayer ChargeSpinEmbeddingLayer ElectronicEmbedding")
    add("embedding_sum", "chain", "GatherAtomEmbedding")
    add("energy", "chain", "EnergyReduceLayer")
    add("ewald", "chain", "EwaldElectrostaticEnergyLayer", condition="branch")
    add("force", "output", "ForceLayer")
    add("hirshfeld", "chain", "HirshfeldReadout")
    add("irrep_embedding", "chain", "EquiformerNodeEmbedding")
    add("irrep_readout", "chain", "BOTNetEnergyReadout MACEEnergyReadout")
    add("packed_embedding", "chain", "XPaiNNEmbeddingLayer")
    add("pair_radial", "chain", "PairChemicalRadialLayer PairGaussianRBFLayer RadialWindowLayer "
        "SpeciesGaussianRBFLayer")
    add("pair_radial", "chain", "CAMPRadialLayer", condition="branch")
    add("polar", "chain", "PolarFieldLayer")
    add("radial", "chain", "BernsteinRBFLayer BesselRBFLayer DPA4ProjectionLayer EdgeEnvelopeLayer "
        "ExpNormalSmearing ExponentialBernsteinRBFLayer ExponentialGaussianRBFLayer "
        "FACTORadialLayer GaussianRBFLayer PENNeRadialLayer PathRadialLayer")
    add("radial", "chain", "DPA3RadialLayer GRACERadialLayer HyFFRadialLayer SphericalBesselRadialLayer "
        "SubgraphRadialLayer", condition="branch")
    add("radial", "chain", "SphericalBesselRBFLayer", condition="radial_clip")
    add("range", "chain", "RangeSeparationLayer", condition="branch")
    add("readout", "chain", "CACEEnergyReadout CAMPEnergyReadout FACTOEnergyReadout HierachicalReadout "
        "NormalizedEnergyReadout SimpleReadout")
    add("readout", "chain", "GRACEEnergyReadout", condition="fractional")
    add("reference", "chain", "IsolatedAtomResidualLayer")
    add("repulsion", "chain", "ScreenedZBLRepulsionEnergyLayer StandardZBLRepulsionEnergyLayer "
        "ZBLRepulsionEnergyLayer", condition="branch")
    add("role_readout", "chain", "RoleReadout")
    add("site_prior", "chain", "VirtualSiteEmbeddingLayer")
    add("site_readout", "chain", "VirtualSiteReadoutLayer")
    add("smooth_radial", "chain", "DPA4CRadialLayer DPA4RadialLayer", condition="branch")
    add("softened", "chain", "SoftenedDispersionEnergyLayer")
    add("species_embedding", "chain", "FACTOAtomEmbedding NuclearEmbedding OneHotAtomEmbedding RandomAtomEmbedding")
    add("sphere", "chain", "EquiformerV2FeedForwardReadout SphereSampleReadout")
    add("vector_readout", "chain", "EquivariantScalarLayer", condition="branch")
    add("weighted_coulomb", "chain", "WeightedCoulombEnergyLayer", condition="branch")


def _source(add):
    """Synthetic nodes. Their local action is supplied by the producer."""
    add("context", "chain", "model_input initial input feature final isolated_copy degree_zero "
        "A2H A2L H2A restore partition write_bank per_block sum_taps split "
        "multipole_kernel polar_update quadrature quaternion_frame CloudReadout ReadoutHead XPaiNNHead")
    add("context", "chain", "selection membership polar_balance polar_project", condition="branch")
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
    return _FAMILIES.get(node.get("family"), {}).get(node["operation"])


def grid_operand(node):
    """Grid samples admit coordinate AD even if no local group action is known."""
    op = node["operation"]
    return node.get("family") == "recipe" and (
        op in GRIDS or (op in GRID_MAPS and node["port"]["irrep"].startswith("grid:"))
    )


def branch_condition(node, contract):
    if not contract:
        return None
    kind = contract.condition
    options = node.get("literal") or {}
    if kind == "axial":
        return None if options.get("projection_smoothing") else "axial"
    if kind == "extrema":
        return "extremum" if options.get("norm_type") == "max_min" else None
    if kind == "fractional":
        return kind if options.get("head") == "finnis_sinclair" else None
    if kind == "fallback":
        return kind if options.get("fallback") == "uniform" else None
    if kind == "attention":
        return "active_set" if options.get("normalization", "softmax") in ("softmax", "dpa4") else None
    if node["rule"] in ("spin_frame", "edge_frame", "lift", "neighborhood", "fragment"):
        return "branch"
    return kind


def selects_branch(node, condition, index):
    """An operand can participate both in a formula and in its selection."""
    if condition == "active_set":
        return index == 1  # attention envelope
    if condition in ("clamp", "extremum", "switch", "radial_clip"):
        return index == 0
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
