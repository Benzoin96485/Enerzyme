"""Compose source-level symmetry rules with a built Enerzyme layer stack.

The scope is the ordinary dictionary forward, before fusion and lowering. A
layer writes new versions of its fields. Inputs, including all the E*a terms
of EnergyReduce, refer to the previous versions even across an in-place name.
"""

from dataclasses import asdict

from e3nn import o3
from torch import nn

from ... import layers as L
from ...botnet.readout import _ScalarLinear, _ScalarMLP
from ...equiformer.embedding import NodeEmbeddingNetwork
from ...layers.rbf import PathRadialLayer
from ...mace.blocks import GatedIrrepsMLP
from ...painn.interaction import PaiNNBlock, PaiNNEmbed, PaiNNInteraction, PaiNNMixing
from ...presets.scalar import _SchNetEmbed
from ..aggregate import Aggregate
from ..basis.envelope import CUTOFF_REGISTER, Envelope
from ..basis.fourier_bessel import SphericalFourierBesselBasis
from ..block import InteractionBlock
from ..core import ComposableCore
from ..equivariant.e3nn import LinearRS
from ..head import FeatureHead, ReadoutHead
from ..message import FilterMessage
from ..nn.activation import ShiftedSoftplus, Swish
from ..nn.guards import can_inline
from ..nn.mlp import DenseLayer
from ..update import ResidualUpdate
from .bind import _scalar_source, _ScalarStep, _vector_source, _VectorStep
from .core import RecipeBlock, _FeatureOutputs, _RecipeEmbed
from .ir import Port
from .irreps import _FlatLayout, _packed
from .optimize import plan
from .symmetry import ACTIONS, _analyze_source, _diagnostics, _record, _representations

_ASSUMPTIONS = [
    "Real arithmetic on defined inputs. The source program and standard layers are unchanged after construction. "
    "Faithful lowering is assumed. Compiler rewrites and floating-point behavior are outside this check.",
    "Ordinary dictionary forward with only Ra, Za, idx_i, idx_j and optional offsets, batch_seg, N and Q. "
    "The parent graph, indices, species, molecule membership and periodic images co-transform with the atoms.",
    "Offsets are fixed for coordinate differentiation. Species, counts, charges and graph indices are independent "
    "of Ra. Gradients are enabled and Ra requires grad. Force conclusions hold at differentiable points "
    "on a locally fixed graph, away from contacts, angular singularities and cutoff transitions.",
]
_RULES = {
    "raw": "Coordinates transform as points. Offsets are polar vectors. Labels and row maps reindex.",
    "distance": "Subtract points with a co-transformed offset. The regularized squared length is a scalar.",
    "range": "A threshold on an invariant length selects corresponding rows. A radial window is scalar.",
    "radial": "Evaluate a shared scalar function of each edge length.",
    "pair_radial": "Species-conditioned channel maps of a scalar distance basis preserve the edge action.",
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
    "dispersion": "Coordination numbers and D3 pair energies depend only on species and invariant distances.",
    "energy": "Add all active atomic energy terms, then sum over each molecule by reindexing.",
    "force": "The negative coordinate gradient of invariant energy transforms by the orthogonal action and atom permutation.",
}

# Only these inputs can discharge a premise without a writer.
_RAW = {"Ra": ("node", "point"), "Za": ("node", "0e"), "idx_i": ("edge", "index"),
        "idx_j": ("edge", "index"), "offsets": ("edge", "1o"), "N": ("graph", "0e"),
        "batch_seg": ("node", "index"), "Q": ("graph", "0e")}
_PERIODIC = {"cell": Port("graph", "lattice", 1, 9), "pbc": Port("graph", "mask", 1, 3)}
_SCALAR_MODULES = (nn.Sequential, nn.ModuleList, nn.Linear, DenseLayer, Swish, ShiftedSoftplus, nn.SiLU)
_LAYER_RULE = {
    L.DistanceLayer: "distance", L.RangeSeparationLayer: "range",
    L.GaussianRBFLayer: "radial", L.BesselRBFLayer: "radial", PathRadialLayer: "radial",
    L.ExpNormalSmearing: "radial", L.CAMPRadialLayer: "pair_radial",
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
    return can_inline(module) and not any(
        callable(value) and (name.startswith("get_") or name in (
            "_forward", "_get_rbf", "_neg_coordinate_grad", "_run_layers", "_execute_layers", "context"
        ))
        for name, value in vars(module).items()
    )


def _scalar_maps(module):
    return all(type(m) in _SCALAR_MODULES for m in module.modules())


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
                    and type(block.message.pre) is nn.Linear and _scalar_maps(block.update.net)
                    and type(core.embed.envelope) is Envelope, "Unverified scalar filter or aggregation.")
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
    _expect(getattr(core, "layer_plan", None) is None and not getattr(core, "_precision_steps", None),
            "Layer execution plans and precision spans need separate rules.")
    _expect(_standard(core) and all(_standard(m) for parent in (core.embed, core.blocks, core.head)
                                   for m in parent.modules()), "A Core hook or call override needs its own rule.")
    if hasattr(core, "recipe_spec"):
        spec = core.recipe_spec
        _expect(type(core.embed) is _RecipeEmbed and all(type(b) is RecipeBlock for b in core.blocks)
                and type(core.head) in (FeatureHead, _FeatureOutputs), "Unsupported recipe embedding, blocks or head.")
        names = list(dict.fromkeys(spec["schedule"]))
        source = spec.get("output_state", "x")
        _expect(len(names) == len(core.blocks) and [names[i] for i in core.schedule] == spec["schedule"]
                and core.head.output_mode == spec.get("output_mode", "feature")
                and core.head.source == ("scalar" if source == "x" else source)
                and tuple(spec.get("add_embeddings", ())) == core.embed.add_fields
                and all(block.window_input == spec.get("window_input") and type(block.window) is Envelope
                        for block in core.blocks),
                "The actual schedule or head differs from the recipe.")
    else:
        spec = _named_source(core)
        _expect(type(core.head) in (FeatureHead, ReadoutHead) and core.head.source == "scalar"
                and not core.embed.add_fields,
                "Unsupported named Core head.")
        if type(core.head) is ReadoutHead:
            _expect(core.head.mode == "final" and _scalar_maps(core.head.readout),
                    "The named readout needs a final scalar head.")
    _expect(core.requires.edge_set == "sr" and core.requires.edge_convention == spec["edge_convention"]
            and core.embed.field == "atom_embedding", "Unverified Core graph or embedding binding.")
    _expect(len({core._name_mapping[k] for k in core._output_fields}) == len(core._output_fields),
            "Multiple Core outputs write the same field.")
    return spec


def _port(layer, field):
    if field in _RAW:
        return Port(*_RAW[field], 1)
    if field.startswith("idx_"):
        return Port("edge", "index", 1)
    if field in ("vij", "vij_sr"):
        return Port("edge", "1o", 1)
    if field == "triplet_rbf":
        return Port("edge", "0e", layer.basis.out_dim)
    if field in ("Dij", "Dij_sr", "cutoff_values_sr", "rbf"):
        return Port("edge", "0e", getattr(layer, "num_rbf", 1))
    if field == "atom_embedding":
        if type(layer) is L.EquiformerNodeEmbedding:
            return _packed("node", layer.embed.irreps_node_embedding)
        return Port("node", "0e", layer.dim_embedding)
    if field in ("M2", "Fa"):
        return Port("graph" if field == "M2" else "node", "1o", 1)
    return Port("graph" if field == "E" else "node", "0e", 1)


def _scalar_projection(head, source):
    """Check the actual input order of each projection, not only its dimension."""
    def linear(module, left, right):
        return type(module) is o3.Linear and module.irreps_in == left and module.irreps_out == right

    if type(head) is _ScalarLinear:
        return linear(head.linear, source, o3.Irreps("0e"))
    if type(head) is _ScalarMLP:
        hidden = head.mlp_irreps
        return (all(ir.is_scalar() for _, ir in hidden) and linear(head.linear_1, source, hidden)
                and linear(head.linear_2, hidden, o3.Irreps("0e")))
    if type(head) is GatedIrrepsMLP:
        hidden = head.hidden_irreps
        return (head.gate is None and all(ir.is_scalar() for _, ir in hidden)
                and all(ir.is_scalar() for _, ir in head.irreps_out)
                and linear(head.linear_1, source, hidden) and linear(head.linear_mid, hidden, hidden)
                and linear(head.linear_2, hidden, head.irreps_out))
    return False


def _layer_rule(layer):
    rule = _LAYER_RULE.get(type(layer))
    if not all(_standard(m) for m in layer.modules()):
        return None
    if rule == "readout":
        head = layer.head if type(layer) is L.SimpleReadout else layer.heads
        fields = getattr(layer, "ordered_output_fields", layer._output_fields)
        if not _scalar_maps(head) or not set(fields) <= {"Ea", "Qa"}:
            return None
    if rule == "irrep_readout" and not all(_scalar_projection(h, layer.feature_irreps) for h in layer.heads):
        return None
    if rule == "affine" and not layer._output_fields <= {"Ea", "Qa"}:
        return None
    if rule == "force" and layer._input_fields != {"E", "Ra"}:
        return None
    if rule == "ewald" and any(k in vars(layer) for k in ("_lattices", "_sites_and_modes", "_reciprocal_graph")):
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
    cutoff = getattr(layer, "cutoff_fn", None)
    if cutoff is not None and cutoff not in CUTOFF_REGISTER.values():
        return None
    return rule


class _Pipeline:
    def __init__(self, core, spec, *, stress=False):
        self.core, self.spec = core, spec
        self.stress = stress
        self.values, self.fields, self.layers = {}, {}, []
        inputs = {k: _port(None, k) for k in _RAW}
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
        if rule == "energy" and not layer.adapted_relevant_fields:
            # Match the first forward without freezing its dynamic schema.
            reads.update(layer.get_relevant_input_fields(self.fields.keys()))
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
        if rule in ("range", "radial"):
            for key in ("vij_lr", "cutoff_values_sr"):
                if layer._name_mapping.get(key, key) not in self.fields:
                    reads.discard(key)
        inputs = {k: self.read(layer, k, location) for k in sorted(reads)}
        if rule == "ewald":
            _expect(all(inputs.get(k) == "input." + k for k in ("Ra", "cell", "pbc", "batch_seg", "idx_i", "idx_j")),
                    "Ewald needs the original coordinates, lattice and directed image graph.")
            info["reciprocal_modes"] = "conjugate_pairs" if layer.use_fused_ewald else "full"
        writes = set(layer._output_fields)
        if rule == "distance" and not layer._with_vector:
            writes.discard("vij")
        if rule == "range":
            if "vij_lr" not in inputs:
                writes.discard("vij_sr")
            if layer.cutoff_fn is None:
                writes.discard("cutoff_values_sr")
        if rule == "readout" and hasattr(layer, "ordered_output_fields"):
            writes = set(layer.ordered_output_fields)
        info.update(inputs=inputs, outputs={})
        for field in sorted(writes):
            target = layer._name_mapping[field]
            _expect(target not in info["outputs"], f"{location} writes {target} twice.")
            issue = None
            if rule is None:
                issue = ("unknown", ACTIONS, f"No verified layer contract for {info['operation']} producing {target}.")
            elif rule == "irrep_readout":
                source = self.values[inputs["atom_feature"]]
                taps = len(source["inputs"]) if self.spec.get("output_mode") == "layers" else 1
                if (source["port"] != asdict(_packed("node", layer.feature_irreps))
                        or taps != layer.num_output_blocks or taps != len(layer.heads)):
                    issue = ("unknown", ACTIONS, "Readout irreps or tap count disagree with the Core layout.")
            elif rule in ("readout", "weighted_coulomb"):
                feature = "charge_channels" if rule == "weighted_coulomb" else "atom_feature"
                if self.values[inputs[feature]]["port"]["irrep"] != "0e":
                    issue = ("unknown", ACTIONS, f"{info['operation']} requires even scalars for {feature}.")
            elif rule == "dipole":
                issue = ("conditional", ("translation",), "The dipole is translation invariant only for zero total charge.")
            elif rule == "force" and inputs.get("Ra") != "input.Ra":
                issue = ("unknown", ACTIONS, "Force requires the original coordinates.")
            port = _port(layer, field) if rule else Port("unknown", "unknown", 1)
            dependencies = [inputs["Za"], inputs[field]] if rule == "affine" else list(inputs.values())
            key = _record(self.values, f"{location}.{field}", port, dependencies, location,
                          info["operation"], rule, issue)
            role = {"Dij": "Dij_lr", "vij": "vij_lr"}.get(field, field)
            self.fields[target] = role, key
            info["outputs"][target] = key

    def bind_input(self, name, port, initial, rule, issue):
        """Replace the standalone Core assumptions by actual pipeline dependencies."""
        def read(field):
            return self.read(self.core, field, "Core")

        def provider(keys):
            for key in keys:
                actual = self.values[key]["port"]
                if actual["domain"] != "unknown" and actual != asdict(port):
                    reason = f"{key} supplies {actual}, expected {asdict(port)} for {name}."
                    return keys, None, ("unknown", ACTIONS, reason)
            return keys, "provider", None

        if rule is None or rule == "zero":
            return [], rule, issue
        if initial:
            # FieldEmbed skips optional additions absent from the input dictionary.
            fields = ["atom_embedding"] + [f for f in self.core.embed.add_fields
                                          if self.core._name_mapping.get(f, f) in self.fields]
            return provider([read(f) for f in fields])
        if name in ("rbf", "atom_embedding"):
            return provider([read(name)])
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
            if type(self.core.embed) is PaiNNEmbed:
                external = "cutoff_values_sr"
            if external and self.core._name_mapping.get(external, external) in self.fields:
                return [read(external)], "provider", None
            return [read("Dij_sr")], "radial", None
        if any(entry["name"] == name for entry in self.spec.get("radial_inputs", ())):
            return provider([self.read(self.core, "recipe_" + name, "Core", expected="rbf")])
        if name == "total_charge":
            return [read("Q"), read("batch_seg")], "provider", None
        field = {"attributes": "Za", "bond_length": "Dij_sr", "bond_vector": "vij_sr"}.get(name, name)
        if rule == "external" and field not in self.fields:
            return [], rule, issue
        return [read(field)], "provider", None

    def implicit_inputs(self, op, rule):
        if rule == "species":
            rows = [] if op.literal["endpoint"] == "node" else self.topology
            return [self.read(self.core, "Za", "Core"), *rows]
        if rule == "balance":
            return [self.read(self.core, "batch_seg", "Core")]
        if rule in ("rotate", "lift"):
            _expect(self.core._name_mapping.get("edge_rot_mat", "edge_rot_mat") not in self.fields,
                    "An external edge frame needs an alignment and coordinate derivative contract.")
        if rule in ("gather", "reduce", "softmax", "transport", "attention", "site_pairs"):
            return self.topology
        return []

    def check_programs(self, programs):
        """Reject stale public recipe metadata without rebuilding trainable modules."""
        if not hasattr(self.core, "recipe_spec"):
            return
        saved = self.core.recipe_plan
        for name, program in programs.items():
            expected = saved["blocks"].get(name)
            lowered, _ = plan(program, saved["optimize"], fuse_edges=saved["fuse_edges"])
            description = asdict(lowered)
            if not lowered.fixed_inputs:
                description.pop("fixed_inputs")
            _expect(expected is not None and description == expected["program"],
                    f"Source block {name} differs from the program used to build this Core.")

    def run(self, *, sites=None):
        core = self.core
        for position, layer in enumerate(core.pre_sequence):
            self.layer(layer, f"pre_sequence[{position}]")
        self.topology = [self.read(core, k, "Core") for k in ("idx_i_sr", "idx_j_sr")]
        if any("cutoff" in block for block in self.spec["blocks"].values()) or "triplets" in self.spec:
            self.topology.append(self.read(core, "Dij_sr", "Core"))
        source = _analyze_source(self.spec, self, sites=sites)
        _expect("unsupported" not in source, source.get("unsupported"))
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
        if type(core.head) is ReadoutHead:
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
        rules = {**source["rules"], **_RULES}
        source.update(outputs=outputs, core_outputs=features, layers=self.layers,
                      representations=_representations(self.values),
                      rules={v["rule"]: rules[v["rule"]] for v in self.values.values() if v["rule"]})
        return source


def analyze_model(core, *, stress=False, sites=None):
    """Inspect an already assembled pipeline in its current mode, without a forward."""
    from ...tucip import CloudCore

    try:
        if type(core) is CloudCore:
            from .cloud_symmetry import analyze_cloud_model

            _expect(not stress, "Cloud lift supports nonperiodic molecules only.")
            report = analyze_cloud_model(core)
        else:
            report = _Pipeline(core, _core_source(core), stress=stress).run(sites=sites)
    except _Unsupported as error:
        report = dict(version=1, outputs={}, unsupported=str(error))
    assumptions = report.get("assumptions", []) if type(core) is CloudCore else list(_ASSUMPTIONS)
    report.update(scope="model_source", assumptions=assumptions, training=core.training,
                  test_mode=core.test_mode, architecture=getattr(core, "architecture", None))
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
    return report
