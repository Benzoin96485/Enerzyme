"""Compose source-level symmetry rules with a built Enerzyme layer stack.

The scope is the ordinary dictionary forward, before fusion and lowering. A
layer writes new versions of its fields. Inputs, including all the E*a terms
of EnergyReduce, refer to the previous versions even across an in-place name.
"""

from dataclasses import asdict
import math

from e3nn import o3
import torch
from torch import nn

from ... import layers as L
from ...allscaip.geometry import BiKNNGeometryLayer
from ...botnet.readout import _ScalarLinear, _ScalarMLP
from ...equiformer.embedding import NodeEmbeddingNetwork
from ...facto.geometry import FACTOFilters
from ...layers.rbf import PathRadialLayer, SubgraphRadialLayer
from ...layers.readout import _IdentityResidual
from ...painn.interaction import PaiNNBlock, PaiNNEmbed, PaiNNInteraction, PaiNNMixing
from ...presets.scalar import _SchNetEmbed
from ..aggregate import Aggregate
from ..basis.envelope import CUTOFF_REGISTER, Envelope
from ..basis.fourier_bessel import SphericalBesselRadial, SphericalFourierBesselBasis
from ..block import InteractionBlock
from ..core import ComposableCore
from ..equivariant.e3nn import LinearRS
from ..head import FeatureHead, ReadoutHead
from ..message import FilterMessage
from ..nn.activation import ReluLike, ShiftedSoftplus, Swish, TanhLike
from ..nn.gate import GatedEquivariantBlock
from ..nn.guards import can_inline
from ..precision_core import _WideProjection
from ..nn.mlp import DenseLayer, GatedMLP, ResidualLayer, ResidualMLP, ResidualStack, VariancePreservingMLP
from ..update import ResidualUpdate
from .bind import _scalar_source, _ScalarStep, _vector_source, _VectorStep
from . import neighbors, physical_symmetry, spherical_readout
from .core import (RecipeBlock, _EdgeOutput, _ElementEmbed, _FeatureOutputs, _FragmentEmbed,
                   _NeighborhoodEmbed, _RecipeEmbed, _ReferenceHead, _SpinBlock, _SpinEmbed,
                   _RoutedBlock, _BiKNNEmbed, matches_window)
from .geometry import Geometry, _radial_width
from .ir import Port
from .irreps import _FlatLayout, _packed
from .optimize import plan
from .symmetry import ACTIONS, _analyze_source, _diagnostics, _record, _representations

_ASSUMPTIONS = [
    "Real arithmetic on defined inputs. The source program and standard layers are unchanged after construction. "
    "Faithful lowering is assumed. Compiler rewrites and floating-point behavior are outside this check.",
    "Use the declared inputs only. Supply Ra, Za, idx_i, idx_j and optional offsets, batch_seg, N, Q and scalar S. "
    "The parent graph, indices, species, molecule membership and periodic images co-transform with the atoms.",
    "Offsets are fixed for coordinate differentiation. Species, counts, charges and graph indices are independent "
    "of Ra. Gradients are enabled and Ra requires grad. Force conclusions hold at differentiable points "
    "on a locally fixed graph, away from contacts, angular singularities and cutoff transitions.",
]
_RULES = {
    **physical_symmetry.RULES,
    "packed_embedding": "Use scalar species and distances with natural-parity harmonics in one cyclic basis.",
    "sphere_invariant": "Only degree zero contributes, directly or by exact integration of an affine head.",
    "sphere_finite": "Apply the same scalar head at every node and evaluate it on a fixed sphere grid.",
    "sphere_antipodal": "Matching antipodal quadrature terms exchange under inversion.",
    "role_readout": "Apply separate scalar heads within each partition, then restore the original atom order.",
    "biknn": "Select neighbors by scalar distance. The resulting table contains both scalar and angular features.",
    "raw": "Coordinates transform as points. Offsets are polar vectors. Labels and row maps reindex.",
    "distance": "Subtract points with a co-transformed offset. The regularized squared length is a scalar.",
    "range": "A threshold on an invariant length selects corresponding rows. A radial window is scalar.",
    "radial": "Evaluate a shared scalar function of each edge length.",
    "edge_readout": "Apply a shared scalar readout to each edge feature.",
    "edge_energy": "Sum scalar edge energies at the corresponding endpoint of each directed edge.",
    "reference": "Subtract corresponding isolated and interacting scalar taps, preserving the node action.",
    "repulsion": "Pairwise repulsion depends on species and scalar distances. Sum it at the corresponding atom.",
    "pair_radial": "Species-conditioned channel maps of a scalar distance basis preserve the edge action.",
    "electronic": "Broadcast scalar electronic state by molecule and combine with invariant species features.",
    "fixed_embedding": "Broadcast graph scalars by membership if needed. Apply a shared scalar map per atom.",
    "embedding_sum": "Sum all active embeddings with the same scalar layout. Their count is invariant.",
    "vector_readout": "Bias-free channel maps commute with the orthogonal action. Norms and scalar gates are invariant.",
    "smooth_radial": "Smooth lengths and radial features are scalar. A displacement divided by a length remains polar.",
    "scalar_projection": "Select exactly the even scalars in storage order before applying the scalar head.",
    "hirshfeld": "Compute an atomic volume from scalar features and species.",
    "species_embedding": "Lookup by atomic number commutes with relabeling and has no spatial index.",
    "irrep_embedding": "Project one-hot scalar species into even scalar slots. Other summands start at zero.",
    "provider": "Read the declared representation from the last active producer.",
    "direction": "Normalize a displacement by an invariant scalar with the zero direction at contact.",
    "angular": "Triplet indices reindex together. Lengths and the angle between two polar vectors are invariant.",
    "feature": "Take the selected final state or combine its post-block taps along multiplicity axes.",
    "readout": "Apply shared functions of invariant scalar features at each atom, summing heads across taps if used.",
    "irrep_readout": "Each tap uses the declared direct sum in storage order and projects onto even scalars.",
    "affine": "Species-dependent scalar scale and shift preserve invariant atomic channels.",
    "charge": "Correct atomic charges by a molecular scalar divided by the atom count.",
    "dipole": "Sum positions weighted by scalar charges. Translation adds total charge times the translation.",
    "coulomb": "Sum scalar pair kernels of charges and distances over the reindexed edges.",
    "weighted_coulomb": "Sum invariant charge products over channels and corresponding molecular pairs.",
    "ewald": "Real distances, reciprocal lengths, structure-factor magnitudes, absolute volume and "
             "scalar self and background terms are invariant. Opposite modes have equal magnitudes.",
    "stress": "Differentiate the final energy under a common right deformation of positions, lattice and "
              "image vectors. Divide by absolute volume. The derivative transforms by conjugation.",
    "dispersion": "Scalar pair kernels of distances, species and optional scalar charges or volumes reindex.",
    "energy": "A scalar scale on Ea, the sum of atomic energy terms by molecule and a scalar offset preserve invariance.",
    "force": "The negative coordinate gradient of invariant energy transforms by the orthogonal action and atom permutation.",
}

# Only these inputs can discharge a premise without a writer.
_RAW = {"Ra": ("node", "point"), "Za": ("node", "0e"), "idx_i": ("edge", "index"),
        "idx_j": ("edge", "index"), "offsets": ("edge", "1o"), "N": ("graph", "0e"),
        "batch_seg": ("node", "index"), "Q": ("graph", "0e"), "S": ("graph", "0e")}
_PERIODIC = {"cell": Port("graph", "lattice", 1, 9), "pbc": Port("graph", "mask", 1, 3)}
_SCALAR_MODULES = (nn.Sequential, nn.ModuleList, nn.Linear, DenseLayer, Swish, ShiftedSoftplus, nn.SiLU,
                   ReluLike, TanhLike, nn.Sigmoid, GatedMLP, VariancePreservingMLP,
                   ResidualLayer, ResidualMLP, ResidualStack, nn.Dropout, _IdentityResidual)
_FIXED_EMBEDDINGS = (L.ScalarDenseEmbedding, L.ScalarResidualMLPEmbedding, L.GraphScalarBroadcastEmbedding)
_LAYER_RULE = {
    **dict.fromkeys(_FIXED_EMBEDDINGS, "fixed_embedding"),
    L.XPaiNNEmbeddingLayer: "packed_embedding",
    L.SphereSampleReadout: "sphere", L.EquiformerV2FeedForwardReadout: "sphere",
    **physical_symmetry.LAYERS, L.PENNeRadialLayer: "radial",
    L.PairGaussianRBFLayer: "pair_radial", L.RoleReadout: "role_readout", BiKNNGeometryLayer: "biknn",
    L.DistanceLayer: "distance", L.RangeSeparationLayer: "range",
    L.GaussianRBFLayer: "radial", L.BesselRBFLayer: "radial", PathRadialLayer: "radial",
    SubgraphRadialLayer: "radial",
    L.SmoothBesselRBFLayer: "radial",
    L.ExpNormalSmearing: "radial", L.CAMPRadialLayer: "pair_radial",
    L.BernsteinRBFLayer: "radial", L.SphericalBesselRBFLayer: "radial", L.SphericalBesselRadialLayer: "radial",
    L.ExponentialGaussianRBFLayer: "radial", L.ExponentialBernsteinRBFLayer: "radial",
    L.EdgeEnvelopeLayer: "radial", L.GRACERadialLayer: "radial", L.DPA3RadialLayer: "radial",
    L.FACTORadialLayer: "radial", L.HyFFRadialLayer: "radial",
    L.RadialWindowLayer: "pair_radial", L.SpeciesGaussianRBFLayer: "pair_radial",
    L.PairChemicalRadialLayer: "pair_radial", L.EdgeReadout: "edge_readout", L.EdgeEnergyReduceLayer: "edge_energy",
    L.EquivariantScalarLayer: "vector_readout", L.DPA4RadialLayer: "smooth_radial",
    L.DPA4CRadialLayer: "smooth_radial", L.DPA4ProjectionLayer: "radial",
    L.ChargeSpinEmbeddingLayer: "electronic", L.ElectronicEmbedding: "electronic",
    L.AtomicStateEmbeddingLayer: "electronic", L.GatherAtomEmbedding: "embedding_sum",
    L.HirshfeldReadout: "hirshfeld", L.TSQDODispersionEnergyLayer: "dispersion",
    L.GrimmeD4EnergyLayer: "dispersion", L.CACEEnergyReadout: "readout",
    L.NuclearEmbedding: "species_embedding", L.FACTOAtomEmbedding: "species_embedding",
    L.IsolatedAtomResidualLayer: "reference", L.FACTOEnergyReadout: "readout",
    L.GRACEEnergyReadout: "readout", L.NormalizedEnergyReadout: "readout",
    L.ZBLRepulsionEnergyLayer: "repulsion", L.ScreenedZBLRepulsionEnergyLayer: "repulsion",
    L.StandardZBLRepulsionEnergyLayer: "repulsion",
    L.RandomAtomEmbedding: "species_embedding", L.OneHotAtomEmbedding: "species_embedding",
    L.EquiformerNodeEmbedding: "irrep_embedding",
    L.SimpleReadout: "readout", L.HierachicalReadout: "readout",
    L.CAMPEnergyReadout: "readout", L.MACEEnergyReadout: "irrep_readout", L.BOTNetEnergyReadout: "irrep_readout",
    L.WeightedCoulombEnergyLayer: "weighted_coulomb",
    L.EwaldElectrostaticEnergyLayer: "ewald",
    L.AtomicAffineLayer: "affine", L.ChargeConservationLayer: "charge",
    L.AtomicCharge2DipoleLayer: "dipole", L.ElectrostaticEnergyLayer: "coulomb",
    L.GrimmeD3EnergyLayer: "dispersion", L.EnergyReduceLayer: "energy", L.ForceLayer: "force",
}


class _Unsupported(Exception):
    pass


def _expect(condition, reason):
    if not condition:
        raise _Unsupported(reason)


def _standard(module):
    if type(module) in (ReluLike, TanhLike, ShiftedSoftplus, Swish):
        # These modules cache a bound method. Replacing the cached function
        # bypasses checks of the public forward method.
        expected = type(module).simple_activation_fn if module.simple else type(module).activation_fn
        if (getattr(module._activation_fn, "__func__", None) is not expected
                or module._activation_fn.__self__ is not module):
            return False
    return can_inline(module) and not any(
        callable(value) and (name.startswith("get_") or name in (
            "_forward", "_get_rbf", "_cutoff_column", "_neg_coordinate_grad", "_coordinate_vjp",
            "_edge_indices", "_select_edges", "_run_layers", "_execute_layers",
            "_scalar_atom_feature", "_split_field_outputs", "context"
        ))
        for name, value in vars(module).items()
    )


def _scalar_maps(module):
    return all(type(m) in _SCALAR_MODULES and not (type(m) is nn.Dropout and m.training and m.p)
               for m in module.modules())


def _fixed_inputs(core):
    if not any(type(m) in _FIXED_EMBEDDINGS for m in core.pre_sequence):
        return {}
    from ....certification.inputs import embedding_inputs

    try:
        fields = embedding_inputs(core)
    except ValueError as error:
        raise _Unsupported(str(error)) from error
    # Do not let an auxiliary scalar impersonate a missing producer, get
    # overwritten by a layer or enter a name-based sum directly.
    for m in (*core.pre_sequence, core, *core.post_sequence):
        _expect(m is core or isinstance(m, L.BaseFFLayer), "Expected layers with declared fields.")
        keys = set(m._output_fields)
        if type(m) not in _FIXED_EMBEDDINGS:
            keys.update(m._input_fields)
        if type(m) in (L.GatherAtomEmbedding, L.EnergyReduceLayer):
            keys.update(type(m).get_relevant_input_fields(m, fields.keys()))
        conflict = fields.keys() & {m._name_mapping.get(k, k) for k in keys}
        _expect(not conflict, f"Conflicting embedding inputs {sorted(conflict)}.")
    return fields


def _fixed_map(layer, width):
    """A single channel through the optional residual stack, then one projection."""
    net = layer.embedding
    residual = type(layer) is L.ScalarResidualMLPEmbedding
    if type(net) is not (ResidualMLP if residual else DenseLayer) or not _scalar_maps(net):
        return False
    head = net.output if residual else net
    if type(head) is not DenseLayer:
        return False
    for m in net.modules():
        if type(m) in (ReluLike, TanhLike, ShiftedSoftplus, Swish, nn.SiLU, nn.Sequential, nn.Dropout):
            continue
        if type(m) not in (DenseLayer, ResidualLayer, ResidualMLP, ResidualStack):
            return False
        n = width if m is net or m is head else 1
        if (m.dim_feature_in, m.dim_feature_out) != (1, n):
            return False
        if type(m) is DenseLayer and (m.shallow_ensemble_size != 1 or m.weight.shape != (n, 1)
                                      or m.bias is not None and m.bias.shape != (n,)):
            return False
        fn = m.activation_fn
        if fn is not None and type(fn) is not nn.SiLU:
            if type(fn) not in (ReluLike, TanhLike, ShiftedSoftplus, Swish):
                return False
            channels = n if type(m) is DenseLayer else 1
            if not fn.simple and any(t.shape not in ((1,), (channels,)) for t in (fn.alpha, fn.beta)):
                return False
    return True


def _embedding_contract(layer):
    """Check the live scalar paths, including user-selectable activation factories."""
    if type(layer) is L.FACTOAtomEmbedding:
        from ...facto.descriptors import DescriptorProjection

        return (type(layer.projection) is DescriptorProjection
                and "embedding_table" not in vars(layer.projection)
                and type(layer.projection.linear) is nn.Linear and layer._input_fields == {"Za"})
    if type(layer) is L.NuclearEmbedding:
        return ("_table" not in vars(layer) and
                (not layer.use_electron_config or type(layer.config_linear) is nn.Linear))
    if type(layer) is L.ElectronicEmbedding:
        return (layer.attribute in ("charge", "spin") and _scalar_maps(layer.resblock)
                and all(type(m) is nn.Linear for m in (layer.linear_q, layer.linear_k, layer.linear_v)))
    if type(layer) is L.ChargeSpinEmbeddingLayer:
        return (layer.attribute in ("charge", "spin") and "_embed" not in vars(layer)
                and type(layer.Wq) is nn.Linear and type(layer.mlp) is nn.Sequential
                and all(type(m) in (nn.Identity, nn.Linear, nn.SiLU, nn.ReLU, nn.Tanh, nn.Sigmoid, nn.GELU)
                        for m in layer.mlp))
    if type(layer) is L.AtomicStateEmbeddingLayer:
        return (type(layer.element) is nn.Embedding and type(layer.project) in (nn.Linear, nn.Identity)
                and type(layer.condition) is nn.Linear)
    return True


def _pair_contract(layer):
    if type(layer) in (L.ExponentialGaussianRBFLayer, L.ExponentialBernsteinRBFLayer,
                       L.BernsteinRBFLayer, L.GrimmeD4EnergyLayer):
        from .residual_symmetry import layer_contract

        return layer_contract(layer)
    if type(layer) in (L.GRACERadialLayer, L.PairChemicalRadialLayer, L.EdgeEnergyReduceLayer,
                       L.EdgeReadout, L.GRACEEnergyReadout):
        from .sparse_symmetry import layer_contract

        return layer_contract(layer)
    if type(layer) in (L.DPA3RadialLayer, L.DPA4RadialLayer, L.DPA4ProjectionLayer,
                        L.DPA4CRadialLayer, L.HyFFRadialLayer):
        from .moment_symmetry import radial_contract

        return radial_contract(layer)
    if type(layer) is L.PairGaussianRBFLayer:
        from ..nn.pair import PairDistanceScale

        scale = layer.pair_scale
        return (type(scale) is PairDistanceScale and math.isfinite(scale.log_scale)
                and all(type(table) is nn.Embedding and table.max_norm is None
                        and table.weight.shape == (scale.span ** 2, 1) for table in (scale.gain, scale.offset))
                and layer.center.shape == (layer.num_rbf,) and layer.coeff.ndim == 0
                and layer._input_fields == {"Za", "idx_i_sr", "idx_j_sr", "Dij_sr"}
                and layer._output_fields == {"rbf"})
    if type(layer) is L.SpeciesGaussianRBFLayer:
        return (layer.num_rbf is not None and layer.rs.shape == layer.inta.shape == (layer.max_Za + 1, layer.num_rbf)
                and layer._input_fields == {"Za", "idx_j_sr", "Dij_sr"})
    if type(layer) is L.CAMPRadialLayer:
        from .cartesian_symmetry import camp_radial

        return camp_radial(layer)
    if type(layer) is L.WeightedCoulombEnergyLayer:
        return (layer.pairs in ("directed", "all_to_all") and 0 < layer.damping_cutoff < math.inf
                and 0 < layer.kehalf < math.inf
                and (layer.cutoff is None or 0 < layer.cutoff < math.inf)
                and (not layer.reaction_field or (layer.cutoff is not None and 0 < layer.epsilon_solvent < math.inf))
                and layer._input_fields == {"Ra", "charge_channels", "batch_seg", "idx_i", "idx_j", "Dij_lr",
                                            "_md_weighted_coulomb"})
    if type(layer) is L.ZBLRepulsionEnergyLayer and layer.switch_off is not None:
        return (type(layer.switch_off) in (float, int) and math.isfinite(layer.switch_off)
                and layer.switch_off > 0 and layer._switch is CUTOFF_REGISTER["smooth"])
    if type(layer) in (L.ScreenedZBLRepulsionEnergyLayer, L.StandardZBLRepulsionEnergyLayer):
        if type(layer.envelope_p) is not int or layer.envelope_p < 2:
            return False
        if type(layer) is L.StandardZBLRepulsionEnergyLayer and layer.flavor == "lammps_metal":
            return (type(layer.cutoff_sr) is float and 0 < layer.cutoff_sr < math.inf
                    and layer.atomic_numbers.shape == (layer.max_Za,))
        return layer.covalent_radii.ndim == 1
    if type(layer) is L.RadialWindowLayer:
        return (layer.envelope in ("none", "polynomial") and layer.attenuation in ("none", "covalent")
                and "exponents" not in vars(layer) and math.isfinite(layer.cutoff_sr) and layer.cutoff_sr > 0)
    if type(layer) is L.TSQDODispersionEnergyLayer:
        return (not any(k in vars(layer) for k in ("_atomic_parameters", "_mixing", "_pair_energy", "_gamma_from_root"))
                and (layer.cutoff_lr is None or layer._switch is CUTOFF_REGISTER["smooth"]))
    if type(layer) is L.HirshfeldReadout:
        return (type(layer.v_shift_embedding) is type(layer.q_embedding) is nn.Embedding
                and all(type(m) in (nn.Sequential, nn.Identity, nn.Linear, nn.SiLU, nn.ReLU, nn.Tanh)
                        for m in layer.transform.modules()))
    if type(layer) is L.FACTORadialLayer:
        return (type(layer.filters) is FACTOFilters and type(layer.filters.scalar_filter) is nn.Linear
                and all(type(m) is nn.Linear for m in layer.filters.tensor_filters)
                and not any(k in vars(layer.filters) for k in ("gaussian_basis", "pair_window")))
    return True


def _named_source(core):
    """Use the same specialization as binding, then follow the real invocation schedule."""
    bound = getattr(core, "block_recipe", None)
    if type(core.embed) is PaiNNEmbed:
        name = "painn"
        _expect(type(core.embed.filter_net) is DenseLayer, "Unknown radial projection.")
        for block in core.blocks:
            _expect(type(block) is (_VectorStep if bound else PaiNNBlock)
                    and type(block.message) is PaiNNInteraction and type(block.update) is PaiNNMixing,
                    "Unrecognized vector interaction.")
            mix = block.update.mu_channel_mix
            _expect(type(mix) is DenseLayer and mix.bias is None and mix.activation_fn is None,
                    "A spatial vector channel mix must be linear and bias-free.")
            _expect(_scalar_maps(block.message.interatomic_context_net)
                    and _scalar_maps(block.update.intraatomic_context_net)
                    and _scalar_maps(core.embed.filter_net), "Unverified PaiNN scalar projection.")
            first = core.blocks[0]
            _expect(block.update.epsilon == first.update.epsilon
                    and block.message.propagate_vectors == first.message.propagate_vectors
                    and block.update.use_vector_scalar_product == first.update.use_vector_scalar_product,
                    "The vector blocks need different source specializations.")
        _expect(core.embed.filter_net.dim_feature_out == 3 * core.embed.width * (
            1 if core.embed.shared_filters else len(core.schedule)), "Radial slices disagree with the schedule.")
        spec = _vector_source(core)
    elif type(core.embed) is _SchNetEmbed:
        name = "schnet"
        for block in core.blocks:
            _expect(type(block) is (_ScalarStep if bound else InteractionBlock)
                    and type(block.message) is FilterMessage and type(block.aggregate) is Aggregate
                    and block.aggregate.mode == "sum" and block.aggregate.divisor is None and block.body_order is None
                    and type(block.update) is ResidualUpdate and _scalar_maps(block.message.filter)
                    # The closed precision wrapper casts the same feature-only
                    # projection to FP64 and back. Both ports are scalar.
                    and type(block.message.pre) in (nn.Linear, _WideProjection) and _scalar_maps(block.update.net)
                    and block.message.edge_envelope is True and block.message.envelope is None
                    and type(core.embed.envelope) is Envelope and core.embed.envelope.kind == "cosine"
                    and core.embed.envelope.cuton == 0 and core.embed.envelope.c3 is None,
                    "Unverified scalar filter, window or aggregation.")
        spec = _scalar_source(core)
    else:
        raise _Unsupported("No source binding for this Core embedding.")
    if bound is not None:
        _expect(bound.get("preset") == name and bound.get("template") == spec
                and bound.get("schedule") == core.schedule
                and bound.get("bound_blocks") == list(range(len(core.blocks))),
                "Bound template or schedule differs from the live Core.")
    spec["schedule"] *= len(core.schedule)
    return spec


def _core_source(core):
    _expect(type(core) is ComposableCore and core.schedule
            and all(0 <= i < len(core.blocks) for i in core.schedule), "Expected a scheduled ComposableCore.")
    _expect(getattr(core, "layer_plan", None) is None and not getattr(core, "_precision_steps", None)
            and not getattr(core, "_precision_radial", False),
            "Layer execution plans and precision spans need separate rules.")
    _expect(_standard(core) and all(_standard(m) for parent in (core.embed, core.blocks, core.head)
                                   for m in parent.modules()), "A Core hook or call override needs its own rule.")
    if hasattr(core, "recipe_spec"):
        spec = core.recipe_spec
        names = list(dict.fromkeys(spec["schedule"]))
        block_type = RecipeBlock
        if "roles" in spec:
            from ...e2former.roles import BankTopology, RoleFeatures
            from .roles import BankEmbedding, widths

            block_type = _RoutedBlock
            routes = [spec["blocks"][name]["route"] for name in names]
            partition = BankTopology(spec["roles"]["water"], tuple(dict.fromkeys(routes)),
                                     spec["roles"].get("source_union_ratio", 0))
            _expect(type(core.embed) is BankEmbedding and type(core.head) is RoleFeatures
                    and core.role_widths == core.embed.widths == widths(spec)
                    and core.embed.coefficients == (spec["sphere"]["lmax"] + 1)**2
                    and partition in core.requires.topology
                    and [getattr(b, "route", None) for b in core.blocks] == routes,
                    "Role partition, widths or routing differ from the recipe.")
        elif "spin_grid" in spec:
            from .spin import request

            block_type = _SpinBlock
            steps = sum("spin_frame" in core.blocks[i].fixed_inputs for i in core.schedule)
            _expect(type(core.embed) is _SpinEmbed and core.embed.spin == request(spec, steps)
                    and core.embed.spin in core.requires.topology, "Unexpected spin grid or sampling schedule.")
        elif "biknn" in spec:
            from .biknn import graph_params

            _expect(type(core.embed) is _BiKNNEmbed and core.embed.graph_params == graph_params(spec)
                    and not core.embed.graph_params.use_padding, "Expected an unpadded BiKNN embedding.")
        elif "fragments" in spec or "neighbors" in spec:
            expected = _FragmentEmbed if "fragments" in spec else _NeighborhoodEmbed
            _expect(type(core.embed) is expected and core.embed.limit == spec.get("neighbors", {}).get("max_neighbors")
                    and core.embed.bounded == neighbors.bounded(spec)
                    and getattr(core.embed, "fragments", None) == spec.get("fragments"),
                    "Neighborhood selection differs from the Core specification.")
        else:
            _expect(type(core.embed) in (_RecipeEmbed, _ElementEmbed),
                    f"Unsupported recipe embedding {type(core.embed).__name__}.")
        if "edge_views" in spec:
            from .views import Views

            geometry = getattr(core.embed, "geometry", None)
            _expect(type(geometry) is Geometry and geometry.views == Views.from_spec(spec)
                    and geometry.views in core.requires.topology, "The edge views differ from the live geometry.")
        _expect(all(type(b) is block_type for b in core.blocks), "Unexpected block type in the recipe schedule.")
        source = spec.get("output_state", "x")
        head = core.head
        if direct := spec.get("readout"):
            _expect(type(head) is ReadoutHead and head.mode == direct["mode"]
                    and head.fields == tuple(direct["fields"]) and set(head.fields) <= {"Ea", "Qa"}
                    and head.ensemble_size == direct.get("ensemble_size", 1)
                    and head.block_keep_prob == direct.get("block_keep_prob", 1)
                    and (len(head.readouts) == len(core.schedule) and _scalar_maps(head.readouts)
                         if head.mode == "per_block" else _scalar_maps(head.readout)),
                    "Unverified direct scalar readout or tap count.")
        elif spec.get("output_field") == "edge_feature":
            _expect(type(head) is _EdgeOutput, "Expected a final edge feature head.")
        elif "roles" not in spec:
            heads = (_ReferenceHead,) if spec.get("isolated_references") else (FeatureHead, _FeatureOutputs)
            _expect(type(head) in heads and head.output_mode == spec.get("output_mode", "feature")
                    and head.scalar_field == "atom_feature" and not head.include_embedding,
                    "Unverified feature or isolated reference head.")
            extra = dict(spec.get("output_features", {}))
            if not spec.get("isolated_references") and ("sphere" in spec or "sphc" in spec):
                extra["atom_sphere_feature"] = "s" if "sphere" in spec else "chi"
            outputs = tuple((name, value["state"], True) if isinstance(value, dict) else (name, value, False)
                            for name, value in extra.items())
            emit = spec["vectors"] and "atom_vector_feature" not in extra
            _expect(getattr(head, "outputs", ()) == outputs
                    and head.equi_field == ("atom_vector_feature" if emit else None),
                    "The feature bindings differ from the recipe.")
        _expect(len(names) == len(core.blocks) and [names[i] for i in core.schedule] == spec["schedule"]
                and core.embed.isolated_references == spec.get("isolated_references", False)
                and ("roles" in spec or (
                    (core.embed.window is not None) == (spec.get("sphc", {}).get("init") == "weighted_sum")
                    and core.embed.window_input == spec.get("window_input")
                    and (core.embed.window is None or matches_window(core.embed, spec))
                    and core.head.source == ("scalar" if source == "x" else source)))
                and tuple(spec.get("add_embeddings", ())) == core.embed.add_fields
                and all(block.cutoff == spec["blocks"][name].get("cutoff") and matches_window(block, spec, block.cutoff)
                        for name, block in zip(names, core.blocks, strict=True)),
                "The actual schedule, window or head differs from the recipe.")
    else:
        spec = _named_source(core)
        _expect(type(core.head) in (FeatureHead, ReadoutHead) and core.head.source == "scalar"
                and not core.embed.add_fields,
                "Unsupported named Core head.")
        if type(core.head) is ReadoutHead:
            _expect(core.head.mode == "final" and _scalar_maps(core.head.readout),
                    "The named readout needs a final scalar head.")
    _expect(core.requires.edge_set == spec.get("edge_set", "sr")
            and core.requires.edge_convention == spec["edge_convention"]
            and core.embed.field == "atom_embedding", "Unverified Core graph or embedding binding.")
    _expect(len({core._name_mapping[k] for k in core._output_fields}) == len(core._output_fields),
            "Multiple Core outputs write the same field.")
    return spec


def _port(layer, field):
    if field in _RAW:
        return Port(*_RAW[field], 1)
    if field.startswith("idx_"):
        return Port("edge", "index", 1)
    if type(layer) is L.XPaiNNEmbeddingLayer:
        if field == "atom_embedding":
            return Port("node", "0e", layer.embedding.node_dim)
        if field == "edge_harmonics":
            return _packed("edge", layer.embedding.edge_irreps)
    if field in ("vij", "vij_sr"):
        return Port("edge", "1o", 1)
    if field == "biknn_graph":
        return Port("operator", "biknn", 1)
    if type(layer) is SubgraphRadialLayer:
        basis = layer.basis
        width = basis.num_radial * basis.num_spherical ** (2 if basis.repeat_m else 1)
        return Port("edge", "0e", width)
    if field == "triplet_rbf":
        return Port("edge", "0e", layer.basis.out_dim)
    if field == "edge_embedding":
        return Port("edge", "0e", layer.dim_edge)
    if field == "edge_radial_features":
        return Port("edge", "0e", (layer.lmax + 1) * layer.channels)
    if field in ("edge_frame_vector", "smooth_edge_direction"):
        return Port("edge", "1o", 1)
    if field in ("edge_envelope_weight", "smooth_edge_length", "Eij"):
        return Port("edge", "0e", 1)
    if field in ("Dij", "Dij_sr", "cutoff_values_sr", "rbf"):
        return Port("edge", "0e", _radial_width(layer) if field == "rbf" else 1)
    if type(layer) is L.AtomicStateEmbeddingLayer:
        if field == "graph_state":
            return Port("graph", "0e", 3)
        return Port("node", "0e", {"atom_embedding": layer.condition.out_features,
                                   "element_embedding": layer.element.embedding_dim, "electronic_state": 4}[field])
    if field in ("electron_embedding", "spin_embedding", "charge_embedding"):
        return Port("node", "0e", layer.dim_embedding)
    if field == "atom_embedding":
        if type(layer) is L.EquiformerNodeEmbedding:
            return _packed("node", layer.embed.irreps_node_embedding)
        return Port("node", "0e", layer.dim_embedding)
    if field in ("M2", "Fa"):
        return Port("graph" if field == "M2" else "node", "1o", 1)
    return Port("graph" if field == "E" else "node", "0e", 1)


def _scalar_projection(head, layer):
    """Check the actual input order of each projection, not only its dimension."""
    source = layer.feature_irreps
    if type(layer) is L.MACEEnergyReadout:
        return physical_symmetry.gated_projection(head, source, o3.Irreps(f"{layer.shallow_ensemble_size}x0e"))
    linear = physical_symmetry.linear_projection
    if type(head) is _ScalarLinear:
        return linear(head.linear, source, o3.Irreps("0e"))
    if type(head) is _ScalarMLP:
        hidden = head.mlp_irreps
        return (all(ir.is_scalar() for _, ir in hidden) and linear(head.linear_1, source, hidden)
                and linear(head.linear_2, hidden, o3.Irreps("0e")))
    return False


def _layer_rule(layer):
    rule = _LAYER_RULE.get(type(layer))
    if not physical_symmetry.verified(layer, rule):
        return None
    if not all(_standard(m) for m in layer.modules()):
        return None
    if rule == "sphere":
        kind = spherical_readout.contract(layer, _scalar_maps)
        return "sphere_" + kind if kind else None
    if rule == "role_readout" and not (
        len(layer.heads) == 2 and layer._output_fields <= {"Ea", "Qa"}
        and all(type(h) is L.SimpleReadout and _scalar_maps(h.head) for h in layer.heads)
    ):
        return None
    if rule in ("readout", "edge_readout"):
        if type(layer) is L.CACEEnergyReadout and (
                (layer.linear is not None and type(layer.linear) is not nn.Linear)
                or (layer.linear is None and layer.mlp is None)):
            return None
        if type(layer) is L.CAMPEnergyReadout and len(layer.heads) != layer.num_layers:
            return None
        if type(layer) is L.NormalizedEnergyReadout and not (
                len(layer.heads) == len(layer.norms) > 0
                and all(type(norm) is nn.LayerNorm and norm.normalized_shape == (layer.width,)
                        and 0 < norm.eps < math.inf for norm in layer.norms)):
            return None
        if type(layer) in (L.GRACEEnergyReadout, L.CACEEnergyReadout):
            head = layer.mlp
        elif type(layer) is L.FACTOEnergyReadout:
            head = layer.projection
        else:
            head = layer.head if type(layer) in (L.SimpleReadout, L.EdgeReadout) else layer.heads
        fields = getattr(layer, "ordered_output_fields", layer._output_fields)
        allowed = {"Eij"} if rule == "edge_readout" else {"Ea", "Qa"}
        if (head is not None and not _scalar_maps(head)) or not set(fields) <= allowed:
            return None
    if rule == "vector_readout" and (type(layer.outnet) is not nn.Sequential or not all(
            type(block) is GatedEquivariantBlock and type(block.mix_vectors) is DenseLayer
            and block.mix_vectors.bias is None and block.mix_vectors.activation_fn is None
            and (block.sactivation is None or type(block.sactivation) is nn.SiLU)
            and _scalar_maps(block.scalar_net) for block in layer.outnet)):
        return None
    if rule == "irrep_readout" and not all(_scalar_projection(h, layer) for h in layer.heads):
        return None
    if rule == "affine" and not layer._output_fields <= {"Ea", "Qa"}:
        return None
    if rule == "energy":
        for key in ("atomic_scale", "molecular_shift"):
            value = getattr(layer, key, None)
            if value is not None and (type(value) is not torch.Tensor or value.ndim != 0
                                      or value.requires_grad or not value.is_floating_point()
                                      or not torch.isfinite(value).item()):
                return None
    if rule == "force" and layer._input_fields != {"E", "Ra"}:
        return None
    if rule == "ewald" and any(k in vars(layer) for k in ("_lattices", "_sites_and_modes", "_reciprocal_graph")):
        return None
    if not _embedding_contract(layer) or not _pair_contract(layer):
        return None
    if type(layer) is L.EdgeEnvelopeLayer and type(layer.window) is not Envelope:
        return None
    if type(layer) is L.RandomAtomEmbedding and type(layer.embedding) is not nn.Embedding:
        return None
    if rule == "irrep_embedding":
        embed = layer.embed
        if type(embed) is not NodeEmbeddingNetwork or type(embed.atom_type_lin) is not LinearRS:
            return None
        projection = embed.atom_type_lin
        tp = projection.tp
        if (type(tp) is not o3.TensorProduct or tp.irreps_in1 != o3.Irreps([(embed.max_atom_type, "0e")])
                or tp.irreps_in2 != o3.Irreps("0e") or tp.irreps_out != embed.irreps_node_embedding):
            return None
        layout = tp.irreps_out.simplify()
        allowed = [s for s, (_, ir) in zip(layout.slices(), layout) if ir.is_scalar()]
        if any(s not in allowed for s in projection.bias_slices):
            return None
    if type(layer) is PathRadialLayer and type(layer.basis) is not SphericalFourierBesselBasis:
        return None
    if type(layer) is L.SphericalBesselRadialLayer and (
            type(layer.basis) is not SphericalBesselRadial or layer._input_fields != {"Dij_sr"}
            or layer.basis.num_radial * layer.basis.angular_dim != layer.num_rbf):
        return None
    if type(layer) is SubgraphRadialLayer and (
            type(layer.basis) is not SphericalBesselRadial or layer._output_fields != {layer.field}):
        return None
    cutoff = getattr(layer, "cutoff_fn", None)
    if cutoff is not None and cutoff not in CUTOFF_REGISTER.values():
        return None
    return rule


class _Pipeline:
    def __init__(self, core, spec, *, stress=False, bound_spherical_products=False, spherical_radius=None,
                 named=None, binding=None):
        self.core, self.spec = core, spec
        self.named = named
        self.binding = binding
        if named is not None:
            from .named_symmetry import owners

            self.owners = owners(binding, spec)
        self.stress = stress
        self.bound_spherical_products = bound_spherical_products
        self.spherical_radius = spherical_radius
        self.grid_weights = {}
        self.product_tables, self.product_bounds = {}, {}
        self.values, self.fields, self.layers = {}, {}, []
        inputs = {k: _port(None, k) for k in _RAW}
        self.scalars = _fixed_inputs(core)
        for k, kind in self.scalars.items():
            inputs[k] = Port("node" if kind == "atom" else "graph", "0e", 1)
        if spec.get("fragments", {}).get("mode") == "precomputed":
            inputs["cluster_ids"] = Port("node", "index", 1)
        if spec.get("roles", {}).get("water"):
            inputs["hoh_o_mask"] = Port("node", "mask", 1)
        if any(type(m) is L.VirtualSiteEmbeddingLayer for m in core.pre_sequence):
            inputs["Q_init_a"] = Port("node", "0e", 1)
        if stress or any(type(m) is L.EwaldElectrostaticEnergyLayer for m in core.post_sequence):
            inputs.update(_PERIODIC)
        for field, port in inputs.items():
            key = _record(self.values, f"input.{field}", port, [], f"inputs.{field}",
                          "model_input", "raw", None)
            self.fields[field] = (field, key)

    def read(self, layer, field, location, *, expected=None):
        name = layer._name_mapping.get(field, field)
        role, key = self.fields.get(name, (None, None))
        # A matching shape is insufficient. In particular Force must differentiate
        # the actual energy with respect to the original point coordinates.
        expected = expected or {"idx_i_lr": "idx_i", "idx_j_lr": "idx_j"}.get(field, field)
        if role == expected:
            return key
        reason = (f"No active producer for {field} (mapped to {name})." if key is None else
                  f"Expected {field} but {name} was supplied as {role}.")
        return _record(self.values, f"{location}.missing.{field}", Port("unknown", "unknown", 1),
                       [key] if key else [], location, "binding", None, ("unknown", ACTIONS, reason))

    def layer(self, layer, location):
        _expect(isinstance(layer, L.BaseFFLayer), f"{location} has no field contract.")
        _expect(type(layer).forward is L.BaseFFLayer.forward and can_inline(layer)
                and type(layer)._forward is L.BaseFFLayer._forward and "_forward" not in vars(layer),
                f"{location} has a hook or forward override that can change undeclared fields.")
        skip = (layer.test_only and not self.core.test_mode) or (layer.test_exclude and self.core.test_mode)
        skip |= (layer.train_only and not layer.training) or (layer.eval_only and layer.training)
        info = dict(location=location, operation=type(layer).__name__, training=layer.training, active=not skip)
        self.layers.append(info)
        if skip:
            return
        rule = _layer_rule(layer)
        reads = set(layer._input_fields)
        if type(layer) in _FIXED_EMBEDDINGS:
            graph = type(layer) is L.GraphScalarBroadcastEmbedding
            field = layer.embed_field if graph else layer.input_field
            output = f"{field}_embedding"
            _expect(rule == "fixed_embedding" and self.scalars.get(field) == ("graph" if graph else "atom")
                    and reads == ({field, "batch_seg"} if graph else {field})
                    and layer.output_field == output and layer._output_fields == {output}
                    and output not in self.fields and all(layer._name_mapping.get(k) == k for k in reads | {output}),
                    f"{location} requires a distinct fixed scalar and the original embedding fields.")
            _expect(_fixed_map(layer, self.spec["channels"]),
                    f"{location} needs a deterministic scalar map with matching channels.")
        if rule == "packed_embedding":
            from .packed_symmetry import provider

            _expect(self.spec.get("edge_set") == "lr" and "_md_xpainn_harmonics" not in self.fields,
                    "XPaiNNEmbedding requires the original directed edges and ordinary harmonic evaluation.")
            try:
                provider(layer, self.spec)
            except (ImportError, KeyError, ValueError, TypeError, AttributeError) as exc:
                raise _Unsupported(f"{location} — {exc}") from exc
            reads.discard("_md_xpainn_harmonics")
        if rule in ("energy", "embedding_sum") and not layer.adapted_relevant_fields:
            # Match the first forward without freezing its dynamic schema.
            reads.update(layer.get_relevant_input_fields(self.fields.keys()))
        if rule == "biknn":
            from .slot_symmetry import geometry_contract

            _expect(layer.params == getattr(self.core.embed, "graph_params", None)
                    and layer._name_mapping["cell"] not in self.fields and geometry_contract(layer),
                    "Expected the open BiKNN geometry.")
            reads.discard("cell")
        if type(layer) in physical_symmetry.LAYERS:
            reads -= {k for k in ("cell", "pbc") if layer._name_mapping.get(k, k) not in self.fields}
            if "cell" not in reads:
                reads -= {"idx_i", "idx_j", "vij_lr"}
        if rule in ("dispersion", "coulomb"):
            # The public graph contract excludes the private dense MD inputs.
            for key in reads & {"_md_dense_coulomb", "_md_dense_dispersion"}:
                _expect(layer._name_mapping[key] not in self.fields, "Explicit MD routing needs its own contract.")
            reads -= {"Ra", "_md_dense_coulomb", "_md_dense_dispersion"}
        if rule == "weighted_coulomb":
            _expect(layer._name_mapping["_md_weighted_coulomb"] not in self.fields, "Unknown MD pair routing.")
            reads.discard("_md_weighted_coulomb")
            if layer.pairs == "all_to_all":
                reads -= {"idx_i", "idx_j", "Dij_lr"}
            else:
                # The directed path uses Ra only for shape, dtype and device.
                reads -= {"Ra", "batch_seg"}
        if rule in ("range", "radial"):
            for key in ("vij_lr", "cutoff_values_sr"):
                if layer._name_mapping.get(key, key) not in self.fields:
                    reads.discard(key)
        if type(layer) is L.ZBLRepulsionEnergyLayer and rule == "repulsion":
            # The SpookyNet form consumes the upstream window if supplied.
            # Otherwise it differentiates its own registered radial window.
            if (layer._name_mapping["cutoff_values_sr"] not in self.fields
                    and getattr(layer, "cutoff_fn", None) is not None
                    and type(layer.cutoff_sr) in (float, int) and 0 < layer.cutoff_sr < math.inf):
                reads.discard("cutoff_values_sr")
        inputs = {}
        for k in sorted(reads):
            # ElectronicEmbedding renames its output to charge_embedding or spin_embedding.
            expected = None
            if rule == "embedding_sum" and k in ("charge_embedding", "spin_embedding"):
                role = self.fields.get(layer._name_mapping.get(k, k), (None,))[0]
                if role == "electron_embedding":
                    expected = role
            inputs[k] = self.read(layer, k, location, expected=expected)
        if rule and rule.startswith("sphere_"):
            source = self.values[inputs["atom_sphere_feature"]]
            _expect(source["port"] == asdict(spherical_readout.input_port(layer)),
                    "Spherical readout needs a single matching full degree-major node field.")
        if rule == "weighted_coulomb":
            port = self.values[inputs["charge_channels"]]["port"]
            weights = layer.layer_weights
            _expect(port["domain"] == "node" and port["irrep"] == "0e"
                    and (weights is None or (weights and port["width"] % len(weights) == 0
                                             and math.isfinite(sum(weights)) and sum(weights) != 0)),
                    "Weighted Coulomb requires compatible scalar charge channels and a nonzero weight sum.")
        if rule == "readout" and type(layer) is L.NormalizedEnergyReadout:
            source = self.values[inputs["atom_feature"]]
            width = source["port"]["width"]
            _expect(source["port"] == asdict(Port("node", "0e", width)) and width >= layer.width
                    and len(source["inputs"]) == len(layer.heads)
                    and all(type(h) is nn.Sequential and len(h) and type(h[0]) is nn.Linear
                            and h[0].in_features == width for h in layer.heads),
                    "Normalized energy readout needs matching scalar taps and channels.")
        if rule == "readout" and type(layer) in (L.CAMPEnergyReadout, L.CACEEnergyReadout):
            source = self.values[inputs["atom_feature"]]
            width = layer.n_channels if type(layer) is L.CAMPEnergyReadout else layer.dim_feature_in
            _expect(source["port"] == asdict(Port("node", "0e", width))
                    and (type(layer) is L.CACEEnergyReadout or len(source["inputs"]) == layer.num_layers),
                    "Cartesian readout requires the declared scalar taps and channel width.")
        if rule == "readout" and type(layer) is L.SimpleReadout and layer.feature_irreps is not None:
            supplied = self.values[inputs["atom_feature"]]["port"]
            layout = o3.Irreps(layer.feature_irreps)
            if supplied == asdict(_packed("node", layout)) and any(ir.is_scalar() for _, ir in layout):
                rule = "scalar_projection"
        if rule == "ewald":
            _expect(all(inputs.get(k) == "input." + k for k in ("Ra", "cell", "pbc", "batch_seg", "idx_i", "idx_j")),
                    "Ewald needs the original coordinates, lattice and directed image graph.")
            info["reciprocal_modes"] = "conjugate_pairs" if layer.use_fused_ewald else "full"
        writes = set(layer._output_fields)
        if type(layer) is L.DPA4CRadialLayer and not layer.cache_direction:
            writes.discard("smooth_edge_direction")
        if rule == "distance" and not layer._with_vector:
            writes.discard("vij")
        if rule == "range":
            if "vij_lr" not in inputs:
                writes.discard("vij_sr")
            if layer.cutoff_fn is None:
                writes.discard("cutoff_values_sr")
        if rule in ("readout", "scalar_projection") and hasattr(layer, "ordered_output_fields"):
            writes = set(layer.ordered_output_fields)
        physical = rule in physical_symmetry.RULES
        if physical:
            ports = {k: Port(**self.values[key]["port"]) for k, key in inputs.items()}
            taps = len(self.values[inputs["atom_feature"]]["inputs"]) if rule == "polar" else 0
            problem = physical_symmetry.check(layer, rule, ports, taps, "cell" in inputs or "pbc" in inputs)
            if rule == "polar":
                if problem and problem[1] == ACTIONS:
                    raise _Unsupported(problem[2])
                polar = physical_symmetry.polar_inputs(layer, self.values, location, inputs, problem)
        info.update(inputs=inputs, outputs={})
        for field in sorted(writes):
            target = layer._name_mapping[field]
            _expect(target not in info["outputs"], f"{location} writes {target} twice.")
            issue = None
            if rule is None:
                issue = ("unknown", ACTIONS, f"No verified layer contract for {info['operation']} producing {target}.")
            elif rule in ("sphere_finite", "sphere_antipodal"):
                actions = ("rotation",) if rule == "sphere_antipodal" else ("rotation", "inversion")
                issue = ("unknown", actions, "The finite sphere grid has no exact integration rule for this head.")
            elif physical:
                issue = problem
                if issue is None and field == "dipole":
                    issue = ("conditional", ("translation",), "The dipole translates with the net charge.")
            elif rule == "role_readout":
                expected = {f"{side}_atom_feature": Port(side, "0e", head.dim_feature_in)
                            for side, head in zip(("high", "low"), layer.heads)}
                expected["atom_restore_index"] = Port("node", "rows:joint", 1)
                if any(self.values[inputs[k]]["port"] != asdict(p) for k, p in expected.items()):
                    issue = ("unknown", ACTIONS, "Role readout requires matching bank widths and inverse partition.")
            elif rule == "vector_readout":
                required = {"atom_feature": Port("node", "0e", layer.n_in),
                            "atom_vector_feature": Port("node", "1o", layer.n_in)}
                if layer.include_l2:
                    required["atom_l2_feature"] = Port("node", "polynomial_degree:2", layer.n_in, 5)
                for k, port in required.items():
                    if k not in inputs or self.values[inputs[k]]["port"] != asdict(port):
                        issue = ("unknown", ACTIONS, f"Expected {port.irrep} node channels for {k}.")
            elif rule == "irrep_readout":
                source = self.values[inputs["atom_feature"]]
                taps = len(source["inputs"]) if self.spec.get("output_mode") == "layers" else 1
                if (source["port"] != asdict(_packed("node", layer.feature_irreps))
                        or taps != layer.num_output_blocks or taps != len(layer.heads)):
                    issue = ("unknown", ACTIONS, "Readout irreps or tap count disagree with the Core layout.")
            elif rule in ("readout", "reference", "edge_readout", "weighted_coulomb", "hirshfeld", "electronic"):
                for feature in sorted(inputs.keys() & {"charge_channels", "atom_feature", "isolated_atom_feature",
                                                       "edge_feature", "atom_embedding"}):
                    if self.values[inputs[feature]]["port"]["irrep"] != "0e":
                        issue = ("unknown", ACTIONS, f"{info['operation']} requires even scalars for {feature}.")
            elif rule == "dipole":
                issue = ("conditional", ("translation",), "The dipole is translation invariant only for zero total charge.")
            elif rule == "force" and inputs.get("Ra") != "input.Ra":
                issue = ("unknown", ACTIONS, "Force requires the original coordinates.")
            if physical:
                port = physical_symmetry.output_port(layer, field, ports)
            elif rule == "fixed_embedding":
                port = Port("node", "0e", self.spec["channels"])
            elif rule == "embedding_sum":
                ports = [self.values[key]["port"] for key in inputs.values()]
                if not ports or any(p != ports[0] or p["irrep"] != "0e" or p["domain"] != "node" for p in ports):
                    issue = ("unknown", ACTIONS, "GatherAtomEmbedding needs matching scalar node embeddings.")
                port = Port(**ports[0]) if ports else Port("unknown", "unknown", 1)
            elif type(layer) is L.RadialWindowLayer and rule:
                port = Port(**self.values[inputs["rbf"]]["port"])
            elif rule == "reference":
                port = Port(**self.values[inputs["atom_feature"]]["port"])
            else:
                port = _port(layer, field) if rule else Port("unknown", "unknown", 1)
            dependencies = [inputs["Za"], inputs[field]] if rule == "affine" else list(inputs.values())
            if rule == "packed_embedding":
                dependencies = ([inputs["Za"]] if field == "atom_embedding" else
                                [inputs[k] for k in ("Ra", "offsets", "idx_i", "idx_j")])
            literal = dict(polarization=layer.polarization) if rule == "drude" else None
            if rule == "weighted_coulomb":
                literal = dict(pairs=layer.pairs, cutoff=layer.cutoff, damping_cutoff=layer.damping_cutoff,
                               reaction_field=layer.reaction_field, epsilon_solvent=layer.epsilon_solvent,
                               layer_weights=layer.layer_weights)
            if rule and type(layer) is L.CAMPRadialLayer:
                literal = dict(cutoff=layer.cutoff_sr, path_counts=layer.path_counts, window_before_projection=True,
                               switch_width=layer.switch_width)
            if rule and type(layer) is L.GrimmeD4EnergyLayer:
                literal = dict(cutoff_bohr=layer.cutoff, cuton_bohr=layer.cuton, bohr_in_R=layer.Bohr_in_R,
                               hartree_in_E=layer.Hartree_in_E, coordination_floor=1.e-8, charge_floor=1.e-8)
            if rule and type(layer) is L.EdgeEnergyReduceLayer:
                literal = dict(center="idx_i_sr", average=layer.avg_num_neighbors, pair_symmetry=layer.pair_symmetry,
                               accumulation_precision=layer.accumulation_precision)
                dependencies = [inputs["Eij"], inputs["idx_i_sr"]]
            if rule and type(layer) is L.GRACERadialLayer:
                literal = dict(cutoff=layer.cutoff_sr, basis=layer.basis, count=layer.n_basis,
                               window_order=layer.cutoff_order, widths=list(layer.widths))
            if rule and type(layer) is L.GRACEEnergyReadout:
                literal = dict(head=layer.head, densities=layer.n_densities)
                if layer.head == "finnis_sinclair":
                    literal.update(exponents=list(layer._exponents), epsilon=layer.epsilon)
            if rule and type(layer) in (L.DPA3RadialLayer, L.DPA4RadialLayer, L.DPA4CRadialLayer, L.HyFFRadialLayer):
                from .moment_symmetry import radial_options

                literal = radial_options(layer)
                # atom_embedding supplies a dtype only. Its values never
                # participate in these distance or displacement maps.
                dependencies = [v for k, v in inputs.items() if k != "atom_embedding"]
            if rule == "polar":
                dependencies = polar[field]
                literal = dict(backend=layer.electrostatics_backend, updates=layer.num_update,
                               published_s=layer.published_s_readout, nonlocal_energy=layer.add_nonlocal_energy)
            if type(layer) is SubgraphRadialLayer and rule:
                literal = dict(cutoff=layer.basis.cutoff, repeat_m=layer.basis.repeat_m)
            if rule == "repulsion":
                if type(layer) is L.ZBLRepulsionEnergyLayer:
                    window = "input" if "cutoff_values_sr" in inputs else "radial"
                    literal = dict(window=window, switch_off=layer.switch_off)
                elif type(layer) is L.StandardZBLRepulsionEnergyLayer and layer.flavor == "lammps_metal":
                    literal = dict(window="radial", exponent=layer.envelope_p, cutoff=layer.cutoff_sr)
                else:
                    literal = dict(window="covalent", exponent=layer.envelope_p)
            key = _record(self.values, f"{location}.{field}", port, dependencies, location,
                          info["operation"], rule, issue, literal)
            if rule and type(layer) in (L.DPA3RadialLayer, L.DPA4RadialLayer, L.DPA4CRadialLayer):
                self.values[key]["layout_inputs"] = [inputs["atom_embedding"]]
            if rule and type(layer) is L.EdgeEnergyReduceLayer:
                self.values[key]["layout_inputs"] = [inputs["Za"]]
            role = {"Dij": "Dij_lr", "vij": "vij_lr"}.get(field, field)
            self.fields[target] = role, key
            info["outputs"][target] = key

    def bind_input(self, name, port, initial, rule, issue):
        """Replace the standalone Core assumptions by actual pipeline dependencies."""
        def read(field):
            return self.read(self.core, field, "Core")

        def radial(basis):
            field = "recipe_" + basis
            if self.binding is not None:
                subgraph = self.binding.get("subgraph_radials", {}).get(basis)
                if subgraph:
                    source, view, repeat_m = subgraph
                    key = read(source)
                    options = self.values[key].get("literal", {})
                    _expect(options.get("cutoff") == self.spec["edge_views"][view]["cutoff"]
                            and options.get("repeat_m") == repeat_m,
                            f"{basis} must follow the strict {view} cutoff and magnetic layout.")
                    return key
                field = self.binding.get("radial_sources", {}).get(field, field)
            return self.read(self.core, field, "Core", expected="rbf")

        def provider(keys):
            for key in keys:
                actual = self.values[key]["port"]
                if actual["domain"] != "unknown" and actual != asdict(port):
                    reason = f"{key} supplies {actual}, expected {asdict(port)} for {name}."
                    return keys, None, ("unknown", ACTIONS, reason)
            return keys, "provider", None

        if name == "slot_harmonics" and "biknn" in self.spec:
            return [read("biknn_graph")], rule, issue
        if rule is None or rule == "zero":
            return [], rule, issue
        if initial:
            if self.named and self.named["preset"] == "facto":
                return [read("Za")], "species_embedding", None
            # FieldEmbed skips optional additions absent from the input dictionary.
            fields = ["atom_embedding"] + [f for f in self.spec.get("add_embeddings", ())
                                          if self.core._name_mapping.get(f, f) in self.fields]
            keys = []
            for field in fields:
                role = self.fields.get(self.core._name_mapping.get(field, field), (None,))[0]
                expected = "electron_embedding" if (
                    field in ("charge_embedding", "spin_embedding") and role == "electron_embedding") else field
                keys.append(self.read(self.core, field, "Core", expected=expected))
            return provider(keys)
        if rule == "spin_frame":
            return [read("vij_sr")], rule, issue
        if rule == "slots":
            return [read("biknn_graph")], rule, issue
        if rule == "center":
            return [read("Ra"), read("batch_seg")], rule, None
        if rule == "fragment":
            # Membership and edge selection are locally fixed. The center,
            # displacements and distances are recomputed from live coordinates.
            if port.irrep in ("index", "mask"):
                return [], rule, None
            keys = [read("Ra"), read("batch_seg")]
            if self.spec["fragments"]["center"] == "atomic_number":
                keys.append(read("Za"))
            return keys, rule, None
        if rule == "neighborhood":
            keys = []
            if name == "neighbor_rbf":
                key = read("rbf")
                if self.values[key]["port"] != asdict(Port("edge", "0e", port.width)):
                    issue = ("unknown", ACTIONS, "Neighbor radial channels disagree with the edge basis.")
                keys.append(key)
            elif port.irrep not in ("index", "mask"):
                keys.append(read("vij_sr"))
            return keys, rule, issue
        if name == "charge_embedding" and self.named and self.named["preset"] == "penne":
            keys = [read("initial_charge"), read("initial_core")]
            if port == Port("node", "0e", 2) and all(
                    self.values[k]["port"] == asdict(Port("node", "0e", 1)) for k in keys):
                return keys, "channels", None
            return keys, None, ("unknown", ACTIONS, "Expected two scalar virtual-site inputs.")
        if name in ("charge_embedding", "spin_embedding"):
            role = self.fields.get(self.core._name_mapping.get(name, name), (None,))[0]
            expected = "electron_embedding" if role == "electron_embedding" else name
            return provider([self.read(self.core, name, "Core", expected=expected)])
        if name == "rbf" and self.binding is not None:
            source = self.binding.get("radial_sources", {}).get(name, name)
            return provider([self.read(self.core, source, "Core", expected="rbf")])
        if name in ("rbf", "atom_embedding", "edge_embedding", "edge_radial_features"):
            return provider([read(name)])
        if name == "atom_vector_embedding":
            if self.core._name_mapping.get(name, name) not in self.fields:
                # initial_angular_features creates a zero tensor on this path.
                return [], "zero", None
            return provider([read(name)])
        if rule in ("bond", "rows"):
            return [*self.topology, read("Dij_sr"), read("vij_sr")], rule, issue
        if rule == "views":
            # Selection and incidence maps are discrete. The continuous
            # operands of a gather or an angle must remain on the AD path.
            if name.endswith("_rbf"):
                view = self.spec["edge_views"][port.domain.removeprefix("edges:")]
                basis = view.get("radial", "rbf")
                key = read("rbf") if basis == "rbf" else radial(basis)
                actual = self.values[key]["port"]
                if actual != asdict(Port("edge", "0e", port.width)):
                    return [key], None, ("unknown", ACTIONS, f"Radial provider {key} disagrees with {name}.")
                return [key], rule, issue
            return [read("vij_sr")] if port.irrep == "0e" else [], rule, issue
        if rule == "edge_frame":
            return [*self.topology, read("vij_sr"), read("Ra"), read("batch_seg"), read("N")], rule, issue
        if name == "sh":
            return [read("vij_sr")], "harmonics", None
        if name == "bond_vector" and self.spec.get("sphere_backend") == "quaternion" and "edge_frame_vector" in self.fields:
            return provider([read("edge_frame_vector")])
        if name in ("direction", "bond_direction"):
            return [read("vij_sr"), read("Dij_sr")], "direction", None
        if name in ("angular", "triplet_window"):
            keys = [*self.topology, read("Dij_sr")]
            if name == "angular":
                keys.append(read("vij_sr"))
                if "triplet_rbf" in self.core._input_fields:
                    keys.append(read("triplet_rbf"))
            return keys, "angular", None
        if name == "window":
            external = self.spec.get("window_input")
            if external and self.core._name_mapping.get(external, external) in self.fields:
                return [read(external)], "provider", None
            return [read("Dij_sr")], "radial", None
        if name == "edge_harmonics":
            return provider([read(name)])
        if any(entry["name"] == name for entry in self.spec.get("radial_inputs", ())):
            return provider([radial(name)])
        if name == "total_charge":
            return [read("Q"), read("batch_seg")], "provider", None
        field = {"attributes": "Za", "bond_length": "Dij_sr", "bond_vector": "vij_sr"}.get(name, name)
        if rule == "external" and field not in self.fields:
            return [], rule, issue
        return [read(field)], "provider", None

    def partition_inputs(self):
        fields = ["Za", "hoh_o_mask"] if self.spec["roles"]["water"] else ["Za"]
        return [*self.topology, *(self.read(self.core, k, "Core") for k in fields)]

    def fragment_inputs(self):
        fields = ["Ra", "Za", "batch_seg"]
        if self.spec["fragments"]["mode"] == "precomputed":
            fields.append("cluster_ids")
        return [self.read(self.core, k, "Core") for k in fields]

    def distance_only(self, node):
        return (node["operation"] == "input" and node["rule"] == "provider" and len(node["inputs"]) == 1
                and self.values[node["inputs"][0]]["rule"] == "radial")

    def harmonic_inputs(self, op, inputs):
        field = "smooth_edge_direction"
        if self.named is None or self.core._name_mapping.get(field, field) not in self.fields:
            return inputs
        key = self.read(self.core, field, "Core")
        node = self.values[key]
        _expect(node["operation"] == "DPA4CRadialLayer" and node["rule"] == "smooth_radial"
                and node["literal"]["epsilon"] == op.literal["epsilon"] and op.inputs == ("bond_vector",),
                "The cached Cartesian direction must use the declared displacement and smoothing radius.")
        return [key]

    def stochastic(self, step):
        if self.named is not None:
            paths = self.owners[step]
            return any(m.training for path in (paths or [""]) for m in self.core.get_submodule(path).modules())
        block = self.core.blocks[self.core.schedule[step]]
        return any(module.training for module in block.modules())

    def implicit_inputs(self, op, rule):
        if op.kind in ("species_gates", "pair_radial_mlp", "normalize_receiver"):
            return self.topology
        if op.kind in ("species_linear", "species_mlp"):
            return [self.read(self.core, "Za", "Core")]
        if op.kind == "edge_reverse":
            return [*self.topology, self.read(self.core, "vij_sr", "Core")]
        if op.kind in ("performer", "graph_softmax", "graph_drop_path"):
            return [self.read(self.core, "batch_seg", "Core")]
        if op.kind == "euclidean_attention":
            return [self.read(self.core, k, "Core") for k in ("Ra", "batch_seg")]
        if rule == "species":
            rows = [] if op.literal["endpoint"] == "node" else self.topology
            return [self.read(self.core, "Za", "Core"), *rows]
        if rule == "balance":
            return [self.read(self.core, "batch_seg", "Core")]
        if rule in ("rotate", "lift", "axial_linear"):
            _expect(self.core._name_mapping.get("edge_rot_mat", "edge_rot_mat") not in self.fields,
                    "An external edge frame needs an alignment and coordinate derivative contract.")
            if self.spec.get("sphere_backend") == "quaternion" and "edge_frame_vector" in self.fields:
                return [self.read(self.core, k, "Core") for k in ("edge_frame_vector", "smooth_edge_length")]
        if rule in ("gather", "reduce", "other", "edge_residual", "frame_pair", "softmax", "transport", "attention", "site_pairs"):
            return self.topology
        return []

    def check_axial_tables(self, name, program):
        """The linear extension through zero requires the actual degree-one coupling."""
        from ..equivariant.so2.paths import SO2_TP_givenl2, sparse_coefficients
        from .axial import AxialFrame, _layout

        lmax = program.sphere.lmax
        paths, groups = _layout(lmax)
        index, weight = sparse_coefficients(paths)
        reason = f"Block {name} needs canonical axial frame and Clebsch-Gordan tables."

        def check(indices, coefficients):
            _expect(indices.device.type != "meta" and coefficients.device.type != "meta"
                    and indices.dtype == torch.long and coefficients.is_floating_point()
                    and not coefficients.requires_grad and torch.equal(indices.cpu(), index)
                    and torch.equal(coefficients.cpu(), weight.to(dtype=coefficients.dtype)), reason)

        if self.named is None:
            frame = getattr(self.core.embed, "axial", None)
            _expect(type(frame) is AxialFrame and frame.lmax == lmax and frame.groups == groups, reason)
            check(frame.index, frame.weight)
            return
        embed = self.core.embed
        _expect(embed.use_frames and embed.lmax == lmax and embed.paths == groups, reason)
        owners = self.owners[self.spec["schedule"].index(name)]
        bindings = self.binding["bindings"][name]
        products = [op.outputs[0] for op in program.ops if op.kind == "path_mix"]
        _expect(owners and products, reason)
        for path in owners:
            owner = self.core.get_submodule(path)
            for key in products:
                _expect(isinstance(bindings.get(key), str), reason)
                try:
                    table = owner.get_submodule(bindings[key])
                except AttributeError as error:
                    raise _Unsupported(reason) from error
                _expect(type(table) is SO2_TP_givenl2 and table.l3_sequential == groups, reason)
                check(table.selected_idx, table.CG_weight)

    def bound_operand(self, name, index, op, *, parameter=False, buffer=False):
        """Look up a reviewed instruction on its live inline or native owner."""
        if self.named is None:
            return self.core.blocks[index].fn.get_submodule("op_" + op.name.lstrip("_"))
        core, binding = self.core, self.binding
        if binding.get("interaction_program") == name:
            # A single program can span multiple native blocks.
            owners = [(core.blocks[i], binding["bindings"][key])
                      for i, key in zip(binding["bound_blocks"], binding["interaction_ports"], strict=True)]
            owners.extend([(core.embed, binding.get("embedding_bindings", {})),
                           (core.head, binding.get("head_bindings", {}))])
        elif binding.get("embedding_program") == name:
            owners = [(core.embed, binding["embedding_bindings"])]
        elif name not in binding["bindings"] and "stages" in binding:
            # A split interaction can have distinct programs on one owner
            # with a flat binding map. Use only the named program's paths.
            owners = [(core.get_submodule(s["owner"]), s["paths"])
                      for s in binding["stages"].values() if s["source"] == name]
        else:
            paths = dict.fromkeys(path for step, group in zip(self.spec["schedule"], self.owners, strict=True)
                                  if step == name for path in group)
            owners = [(core.get_submodule(path), binding["bindings"][name]) for path in paths]
            if name == self.spec["schedule"][-1] and binding.get("head_bindings"):
                owners.append((core.head, binding["head_bindings"]))
        matches = [(owner, keys[op.name]) for owner, keys in owners if op.name in keys]
        if len(matches) != 1:
            raise ValueError(f"Expected one binding for {op.name}.")
        owner, path = matches[0]
        if buffer:
            return owner.get_buffer(path)
        return owner.get_parameter(path) if parameter else owner.get_submodule(path)

    def check_programs(self, programs):
        """Reject stale public recipe metadata without rebuilding trainable modules."""
        from . import (attention_symmetry, cartesian_symmetry, focus_symmetry, moment_symmetry, phase_symmetry,
                       residual_symmetry, slot_symmetry, sparse_symmetry)
        from .coupling_symmetry import PRODUCTS, check_products
        from .spherical_symmetry import TABLE_OPS, checked_tables

        if self.spec.get("edge_set") == "lr":
            from .packed_symmetry import full_edges

            try:
                full_edges(self.core, self.spec, programs)
            except (ValueError, KeyError, TypeError, AttributeError) as exc:
                raise _Unsupported(str(exc)) from exc
            for field in ("atom_embedding", "rbf", "edge_harmonics", "edge_envelope_weight"):
                _expect(field in self.fields and self.values[self.fields[field][1]]["rule"] == "packed_embedding",
                        f"Expected one verified full-edge producer for {field}.")
        if self.named and "fragments" in self.spec:
            index = self.core._force_topology_block
            _expect(type(index) is int and 0 <= index < len(self.core.blocks), "Missing fragment graph stage.")
            graph = self.core.blocks[index]
            if self.named["preset"] == "visnet_lsrm":
                from ...visnet.lsr import FragmentEdges

                _expect(type(graph) is FragmentEdges and graph.active, "Expected the active fragment graph.")
                config = dict(mode=graph.mode, center=graph.center, cutoff=graph.cutoff_lr,
                              min_nodes=graph.min_nodes_per_group, seed=graph.kmeans_random_state)
            else:
                from ...e2former.stages import FragmentGraph
                from .bind_e2former import _FragmentStep

                expected = FragmentGraph if self.named["backend"] == "native" else _FragmentStep
                _expect(type(graph) is expected, "Expected the bounded fragment graph.")
                config = dict(mode=graph.mode, center="geometric", cutoff=graph.cutoff,
                              min_nodes=graph.min_nodes, seed=graph.random_state,
                              max_neighbors=graph.max_neighbors, exclude_self=True)
            _expect(config == self.spec["fragments"], "The fragment assignment differs from the live graph.")

        if self.named and self.named["preset"] == "gemnet-oc":
            from ...gemnet.stages_oc import GemNetOCEmbed, GemNetOCGraphRequest
            from .bind_gemnet import _views

            embed = self.core.embed
            _expect(type(embed) is GemNetOCEmbed and type(embed.graph_request) is GemNetOCGraphRequest
                    and embed.graph_request in self.core.requires.topology and self.core.head.include_nodes,
                    "Expected the GemNet-OC graph request on the live Core.")
            actual = _views(self.core)
            _expect(all(actual.get(k) == self.spec.get(k) for k in ("edge_views", "angle_views", "torsion_views")),
                    "The GemNet-OC edge views differ from the live graph request.")

        try:
            with torch.device("cpu"):
                self.polar_provider = focus_symmetry.check_frame(self, programs)
                residual_symmetry.check_head(self)
        except (ValueError, AttributeError, KeyError, TypeError) as error:
            raise _Unsupported(str(error)) from error

        if any("field_operator" in program.fixed_inputs for program in programs.values()):
            from ..nonlocal_.pima import PIMABlock

            options = self.spec.get("multipoles")
            if self.named is None:
                geometry = getattr(self.core.embed, "geometry", None)
                _expect(type(geometry) is Geometry and geometry.multipoles == options
                        and geometry.swap == (self.spec["edge_convention"] == "swap"),
                        "The multipole geometry differs from the source.")
            else:
                block = self.core.blocks[-1]
                _expect(type(block) is PIMABlock and block.input_fields == ("idx_i", "idx_j", "vij_lr")
                        and {"switch_width": 0.0, **options} == dict(
                            cutoff=block.cutoff, backend=block.backend, charges=block.charge is not None,
                            switch_width=block.switch_width),
                        "The multipole response needs matching pair inputs and kernel options.")
        cache = {}
        for index, (name, program) in enumerate(programs.items()):
            try:
                with torch.device("cpu"):
                    attention_symmetry.check(program, self, name, index)
                    sparse_symmetry.check(program, self, name, index)
                    residual_symmetry.check(program, self, name, index)
                    slot_symmetry.check(program, self, name, index)
                    phase_symmetry.check(program, self, name, index)
            except (ValueError, AttributeError, KeyError, TypeError, IndexError) as error:
                raise _Unsupported(f"Block {name} — {error}") from error
            if any(op.kind == "axial_product" for op in program.ops):
                self.check_axial_tables(name, program)
            if any(op.kind in PRODUCTS for op in program.ops):
                try:
                    if self.named is None:
                        check_products(program, self.core.blocks[index].fn, cache)
                    else:
                        owners = dict.fromkeys(path for step, group in zip(self.spec["schedule"], self.owners)
                                               if step == name for path in group)
                        _expect(owners, f"Block {name} has no product owner.")
                        taps = {key.removeprefix(name + "."): v for key, v in self.binding.get("head_bindings", {}).items()
                                if key.startswith(name + ".")}
                        for path in owners:
                            bindings = (self.binding["embedding_bindings"] if path == "embed"
                                        else self.binding["bindings"][name])
                            check_products(program, self.core.get_submodule(path), cache, bindings,
                                           head=self.core.head, taps=taps)
                except (ValueError, AttributeError, KeyError, TypeError) as error:
                    raise _Unsupported(f"Block {name} — {error}") from error
        if self.named is not None:
            for name, program in programs.items():
                try:
                    with torch.device("cpu"):
                        cartesian_symmetry.check_named(program, self, name)
                        focus_symmetry.check_named(program, self, name)
                        moment_symmetry.check_named(program, self, name)
                except (ValueError, AttributeError, KeyError, TypeError) as error:
                    raise _Unsupported(f"Block {name} — {error}") from error
                if not any(op.kind in TABLE_OPS for op in program.ops):
                    continue
                owners = {path for called, group in zip(self.spec["schedule"], self.owners, strict=True)
                          if called == name for path in group}
                paths = self.binding["bindings"].get(name)
                _expect(paths is not None and len(owners) == 1,
                        f"Block {name} needs a unique spherical table owner.")
                owner = self.core.get_submodule(next(iter(owners)))
                try:
                    weights = self.grid_weights.setdefault(name, {}) if self.spherical_radius is not None else None
                    self.product_tables[name] = checked_tables(program, owner, paths=paths, weights=weights,
                                                               antipodal=self.polar_provider)
                except ValueError as error:
                    raise _Unsupported(f"Block {name} — {error}") from error
            return
        if not hasattr(self.core, "recipe_spec"):
            return
        saved = self.core.recipe_plan
        for index, (name, program) in enumerate(programs.items()):
            expected = saved["blocks"].get(name)
            lowered, _ = plan(program, saved["optimize"], fuse_edges=saved["fuse_edges"])
            description = lowered.describe()
            _expect(expected is not None and description == expected["program"]
                    and description == getattr(self.core.blocks[index], "_recipe_program", None),
                    f"Source block {name} differs from the program used to build this Core.")
            try:
                with torch.device("cpu"):
                    cartesian_symmetry.check_inline(lowered, self.core.blocks[index].fn)
                    focus_symmetry.check(lowered, self.core.blocks[index].fn)
                    moment_symmetry.check_inline(lowered, self.core.blocks[index].fn)
            except (ValueError, AttributeError, KeyError, TypeError) as error:
                raise _Unsupported(f"Block {name} — {error}") from error
            if any(op.kind in TABLE_OPS for op in lowered.ops):
                try:
                    weights = self.grid_weights.setdefault(name, {}) if self.spherical_radius is not None else None
                    self.product_tables[name] = checked_tables(lowered, self.core.blocks[index].fn, weights=weights)
                except ValueError as error:
                    raise _Unsupported(f"Block {name} — {error}") from error

    def check_grid(self, site, key, name, out, sphere):
        tables = self.product_tables.get(name, {}).get(out)
        if self.spherical_radius is not None and site["grid_band"] is None:
            try:
                from .spherical_silu import silu_bound
            except ModuleNotFoundError as error:
                if error.name != "flint":
                    raise
                raise ValueError("spherical_radius requires the optional python-flint package") from error
            try:
                site["silu_bound"] = silu_bound(site, self.values, key, sphere, tables,
                                                self.grid_weights.get(name, {}), self.spherical_radius)
            except ValueError as error:
                site["silu_bound"] = dict(status="unsupported", reason=str(error))
        # Product bounds cover only the isolated angular product even in a longer grid MLP.
        if not self.bound_spherical_products or not site["nonlinear"]:
            return
        if not site["projection_band"] or site["grid_band"] != 2 * site["projection_band"]:
            return
        from .spherical_bounds import product_bound

        _expect(tables is not None, f"Missing stored spherical product tables for {name}.{out}.")
        if (name, out) not in self.product_bounds:
            order = sphere.mmax if site["frame"] == "local" else None
            self.product_bounds[name, out] = product_bound(*tables, sphere.lmax, order)
        site["product_bound"] = self.product_bounds[name, out]

    def run(self, *, sites=None):
        core = self.core
        for position, layer in enumerate(core.pre_sequence):
            self.layer(layer, f"pre_sequence[{position}]")
        original = self.spec.get("edge_set") == "lr"
        indices = ("idx_i", "idx_j") if original else ("idx_i_sr", "idx_j_sr")
        self.topology = [self.read(core, k, "Core") for k in indices]
        if any("cutoff" in block for block in self.spec["blocks"].values()):
            self.topology.append(self.read(core, "Dij_lr" if original else "Dij_sr", "Core"))
        source = _analyze_source(self.spec, self, sites=sites)
        _expect("unsupported" not in source, source.get("unsupported"))
        if self.named is not None:
            source["binding"] = self.named
            for step, owners in zip(source["steps"], self.owners, strict=True):
                step["modules"] = owners
        else:
            for step, index in zip(source["steps"], core.schedule, strict=True):
                step["module"] = f"blocks.{index}"
                if type(core.embed) is PaiNNEmbed:
                    step["filter_slice"] = 0 if core.embed.shared_filters else step["step"]
        features = source.pop("outputs")
        for field, result in features.items():
            issue = None
            if any(d["operation"] == "declaration" for d in result["diagnostics"]):
                issue = ("unknown", ("inversion",), "Only SO(3) was declared.")
            port = Port(**result["source_port"])
            if field == "atom_feature" and port.irrep == "sphere":
                layout = getattr(core.head, "flat_layout", None)
                expected = o3.Irreps([(port.width, (degree, (-1)**degree))
                                      for degree in range(self.spec["sphere"]["lmax"] + 1)])
                _expect(type(layout) is _FlatLayout and layout.irreps == expected,
                        "Expected a complete natural-parity sphere layout at the feature head.")
                port = _packed("node", expected)
            key = _record(self.values, f"Core.{field}", port, result["inputs"],
                          "Core.head", "feature", "feature", issue)
            if field in core._output_fields:
                self.fields[core._name_mapping[field]] = field, key
        if self.named and self.named["preset"] == "xpainn":
            _expect(self.values["Core.atom_feature"]["port"] == asdict(Port("node", "0e", self.spec["channels"])),
                    "Expected even scalar inputs to the XPaiNN head.")
            atomic = _record(self.values, "Core.Ea", Port("node", "0e", 1), ["Core.atom_feature"],
                             "Core.head", "XPaiNNHead", "readout", None)
            inputs = [atomic, self.read(core, "batch_seg", "Core"), self.read(core, "N", "Core")]
            energy = _record(self.values, "Core.E", Port("graph", "0e", 1), inputs,
                             "Core.head", "XPaiNNHead", "energy", None)
            self.fields["E"] = "E", energy
        if type(core.head) is ReadoutHead and "readout" not in self.spec:
            for field in core.head.fields:
                key = _record(self.values, f"Core.{field}", _port(core.head, field), ["Core.atom_feature"],
                              "Core.head", "ReadoutHead", "readout", None)
                self.fields[core._name_mapping[field]] = field, key
        return self.finish(source, features)

    def finish(self, source, features):
        for position, layer in enumerate(self.core.post_sequence):
            self.layer(layer, f"post_sequence[{position}]")
        outputs = {}
        for field in ("E", "Fa"):
            if field not in self.fields:
                continue
            role, key = self.fields[field]
            node = self.values[key]
            if field == "Fa":
                energy = self.fields.get("E", (None, None))[1]
                valid = node["rule"] == "force" and energy in node["inputs"] and role == "Fa"
            else:
                valid = node["rule"] == "energy" and role == "E"
            if not valid and node["rule"] is not None:
                reason = "Expected the reduced energy E and its negative coordinate gradient Fa."
                key = _record(self.values, f"output.{field}", Port(**node["port"]), [key], "outputs",
                              "binding", None, ("unknown", ACTIONS, reason))
                node = self.values[key]
            outputs[field] = dict(inputs=[key], source_port=node["port"], checks=node["checks"],
                                  diagnostics=list(_diagnostics(self.values, [key])))
        if self.stress:
            _expect("E" in outputs and "Fa" in outputs, "Stress requires a final energy and its force layer.")
            roots = [outputs[name]["inputs"][0] for name in ("E", "Fa")]
            roots.extend(("input.Ra", "input.cell", "input.offsets"))
            port = Port("graph", "stress", 1, 9)
            key = _record(self.values, "derived.stress", port, roots, "calibration._stress",
                          "right_deformation", "stress", None)
            outputs["stress"] = dict(inputs=[key], source_port=asdict(port), checks=self.values[key]["checks"],
                                     diagnostics=list(_diagnostics(self.values, [key])), derived=True)
        if "input.cell" in self.values:
            source["periodic"] = dict(cell="row_vectors", boundary="3D", stress=self.stress,
                                      fixed_membership=["real_images", "reciprocal_shell"])
        if self.scalars:
            source["embedding_inputs"] = self.scalars
        rules = {**source["rules"], **_RULES}
        source.update(outputs=outputs, core_outputs=features, layers=self.layers,
                      representations=_representations(self.values, self.spec),
                      rules={v["rule"]: rules[v["rule"]] for v in self.values.values() if v["rule"]})
        return source


def _named_pipeline(core, **options):
    from .named_symmetry import specialize

    _expect(getattr(core, "layer_plan", None) is None and not getattr(core, "_precision_steps", None)
            and not getattr(core, "_precision_radial", False),
            "Layer execution plans and precision spans need separate rules.")
    _expect(_standard(core) and all(_standard(m) for parent in (core.embed, core.blocks, core.head)
                                   for m in parent.modules()), "A Core hook or call override needs its own rule.")
    _expect(len({core._name_mapping[k] for k in core._output_fields}) == len(core._output_fields),
            "Multiple Core outputs write the same field.")
    try:
        # Check settings after the wiring rules, which can usually name
        # a stale physical operator or feature assignment.
        binding, spec, info = specialize(core, check_settings=False)
        if "spin_grid" in spec:
            from .spin import request

            projection = request(spec, len(core.blocks))
            _expect(core.embed.projection == projection and projection in core.requires.topology,
                    "The live spin projection does not match the declared sampling rule.")
            scaled = core.embed._scaled_basis is not None
            _expect(scaled == core.scale_distances == ("scaled_rbf" in core.requires.fields)
                    and binding.get("radial_sources", {}) == ({"rbf": "scaled_rbf"} if scaled else {}),
                    "The selected spin basis differs from the live radial input.")
            if scaled:
                _expect(core.pre_sequence[core._direct_inputs["scaled_rbf"]] is core.embed._scaled_basis
                        and core._name_mapping.get("scaled_rbf", "scaled_rbf") ==
                        core.embed._scaled_basis._name_mapping["rbf"],
                        "The pair Gaussian input is disconnected from the spin embedding.")
        return _Pipeline(core, spec, named=info, binding=binding, **options)
    except (KeyError, IndexError, TypeError, ValueError, AttributeError, NotImplementedError) as exc:
        raise _Unsupported(f"Cannot specialize the named source: {exc}") from exc


def analyze_model(core, *, stress=False, sites=None, bound_spherical_products=False, spherical_radius=None):
    """Inspect an already assembled pipeline in its current mode, without a forward."""
    from ...tucip import CloudCore

    try:
        if type(core) is CloudCore:
            from .cloud_symmetry import analyze_cloud_model

            _expect(not stress, "Cloud lift supports nonperiodic molecules only.")
            report = analyze_cloud_model(core)
        elif hasattr(core, "_preset_source") and type(core.embed) not in (PaiNNEmbed, _SchNetEmbed):
            pipeline = _named_pipeline(core, stress=stress, bound_spherical_products=bound_spherical_products,
                                       spherical_radius=spherical_radius)
            report = pipeline.run(sites=sites)

            from ...preset_source import matches_settings

            if not matches_settings(core):
                # Native adapters can specialize a freshly changed option
                # (e.g. stochastic clusters) into a conditional source.
                diagnostic = next((d for v in report["outputs"].values() for d in v.get("diagnostics", ())), None)
                detail = f" Live source at {diagnostic['location']}: {diagnostic['reason']}" if diagnostic else ""
                raise _Unsupported(f"Named Core settings changed after construction.{detail}")
        else:
            report = _Pipeline(core, _core_source(core), stress=stress, spherical_radius=spherical_radius,
                               bound_spherical_products=bound_spherical_products).run(sites=sites)
        # Report specific wiring errors first when the ordinary rules find one.
        if hasattr(core, "recipe_spec"):
            from ...preset_source import matches_recipe

            _expect(matches_recipe(core), "Expected the original recipe module structure and settings.")
    except _Unsupported as error:
        report = dict(version=1, outputs={}, unsupported=str(error))
    assumptions = report.get("assumptions", []) if type(core) is CloudCore else list(_ASSUMPTIONS)
    report.update(scope="model_source", assumptions=assumptions, training=core.training,
                  test_mode=core.test_mode, architecture=getattr(core, "architecture", None))
    if "binding" in report:
        report["architecture"] = report["binding"]["preset"]
        assumptions.append("The registered preset adapter describes the native embedding, interactions, "
                           "state transfers and feature head. Lowering and runtime kernels are separate obligations.")
    if report.get("graph", {}).get("edge_set") == "lr":
        from .packed_symmetry import ASSUMPTION

        assumptions.append(ASSUMPTION)
    if "input.Q_init_a" in report.get("values", {}):
        report["assumptions"].append(
            "Q_init_a, when supplied, is a coordinate-independent scalar per atom. Require converged molecular "
            "Drude iterations. Force denotes the implemented partial coordinate gradient at co-transformed, "
            "detached displacements, without a claim of exact stationarity or an exact SCF Hessian."
        )
    if "periodic" in report:
        report["assumptions"][1] = (
            "Ordinary dictionary inputs Ra, Za, idx_i, idx_j and nonsingular cell with optional offsets, "
            "batch_seg, N, Q and fully periodic pbc. Co-transform lattice rows and image offsets. Use a "
            "complete directed real-space image list. Keep image and reciprocal shell memberships fixed."
        )
        if stress:
            report["assumptions"].append(
                "For calibration stress use one scalar energy in one cell. Cell and Cartesian image offsets "
                "are independent gradient leaves before applying the common deformation."
            )
    if scalars := report.get("embedding_inputs"):
        fields = ", ".join(f"{k} ({v})" for k, v in sorted(scalars.items()))
        assumptions.append(f"Additional inputs: {fields}. Supply one invariant scalar per indicated row. "
                           "Reindex atom values with the atoms and graph values with the graphs. "
                           "Hold all these scalars fixed under coordinate and cell changes.")
    return report
