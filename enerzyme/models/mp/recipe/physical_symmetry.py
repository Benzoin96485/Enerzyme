"""Additional contracts for open-boundary electrostatics and virtual sites."""

import torch
from e3nn import o3
from e3nn.nn import Gate
from torch import nn

from ... import layers as L
from ...layers.gto_electrostatics import GaussianMultipoleEnergy, GaussianPotentialFeatures, _SelfOverlap
from ...mace.blocks import GatedIrrepsMLP, InvariantChannelDot, ScalarModulation, SiLUMLP
from ...mace.polar import NonlocalEnergyHead, OneBodyFieldUpdate, _field_irreps, _LayerLinearSum, _spin_irreps
from .ir import Port
from .irreps import _packed


LAYERS = {
    L.PolarFieldLayer: "polar", L.VirtualSiteEmbeddingLayer: "site_prior",
    L.VirtualSiteReadoutLayer: "site_readout", L.DrudeEnergyLayer: "drude",
    L.SoftenedDispersionEnergyLayer: "softened",
}
RULES = {
    "polar": "Contract natural-parity multipoles with the isotropic Gaussian kernel and its derivatives. "
             "Redistribute only the monopoles and project to scalar energies.",
    "polar_balance": "Sum monopoles and normalize scalar response weights separately for each molecule and spin.",
    "polar_project": "Project the two spin densities at the current coordinates using the selected field kernel.",
    "polar_update": "Use invariant channel dots and species scalars to modulate equivariant feature channels.",
    "site_prior": "Use species scalars and atomic charges or an equal share of the molecular charge.",
    "site_readout": "Scalar channels and vector norms predict site parameters. Bias-free polar offsets "
                    "are rescaled by a function of their lengths.",
    "drude": "Distance-dependent fields update polar offsets. Anderson mixing uses the residual Gram matrix "
             "and stops by the largest squared residual norm. The spring energy is radial.",
    "softened": "Sum the scalar softened dispersion kernel over all unordered molecular pairs.",
}


def linear_projection(module, source, target):
    return type(module) is o3.Linear and module.irreps_in == source and module.irreps_out == target


def gated_projection(module, source, target):
    if (type(module) is not GatedIrrepsMLP or "_activate" in vars(module)
            or module.irreps_in != source or module.irreps_out != target):
        return False
    if module.gate is None:
        before = after = module.hidden_irreps
        if not all(ir.is_scalar() for _, ir in before):
            return False
    elif type(module.gate) is Gate:
        before, after = module.gate.irreps_in, module.gate.irreps_out
    else:
        return False
    return (linear_projection(module.linear_1, source, before) and linear_projection(module.linear_mid, after, before)
            and linear_projection(module.linear_2, after, target))


def _product(module, cls, left, right, target):
    return (type(module) is cls and type(module.tp) is o3.TensorProduct
            and module.tp.irreps_in1 == left and module.tp.irreps_in2 == right and module.tp.irreps_out == target)


def _polar_layout(layer):
    kernel, energy = layer.potential, layer.coulomb
    if not (type(kernel) is GaussianPotentialFeatures and type(energy) is GaussianMultipoleEnergy
            and layer.density_max_l in (0, 1) and layer.field_max_l in (0, 1)
            and kernel.density_max_l == layer.density_max_l == energy.max_l
            and kernel.projection_max_l == layer.field_max_l
            and layer.electrostatics_backend in ("analytic", "displaced")
            and type(layer.sources) is type(layer.mixer) is _LayerLinearSum
            and type(layer.nonlocal_head) is NonlocalEnergyHead and len(layer.updates) == layer.num_update):
        return False
    # These calls bypass Module.forward, so a forward-hook check cannot
    # detect a replaced normalization or projection with a stopped gradient.
    if (vars(layer).keys() & {"_batch", "_graph_total", "_equilibrate", "_normalize_fukui", "_dipole",
                              "_spin_potential", "_share_projection"}
            or vars(kernel).keys() & {"analytic_features", "prepare_projection", "project", "_dipole_projection",
                                     "md_features"}
            or vars(energy).keys() & {"analytic_energy", "atomic_energy", "_monopole_energy", "_dipole_energy",
                                     "_md_energy"}):
        return False
    node, spin = layer.node_irreps, _spin_irreps(layer.density_max_l)
    field = _field_irreps(layer.field_max_l, kernel.num_radial)
    potential = field + field
    if not (node.dim and spin == layer.spin_irreps and layer.spin_width == 2 * layer.nlm == spin.dim
            and potential == layer.potential_irreps and kernel.out_dim == field.dim
            and all(t.shape == (kernel.num_radial,) for t in (kernel.l0_factors, kernel.l1_factors, kernel.total_width))
            and layer.field_feature_norms.shape == (potential.dim,)
            and not layer.field_feature_norms.is_meta and not (layer.field_feature_norms == 0).any()
            and torch.isfinite(layer.field_feature_norms).all()
            and all(linear_projection(m, node, spin) for m in layer.sources.linears)
            and all(linear_projection(m, node, node) for m in layer.mixer.linears)
            and gated_projection(layer.fukui, node, o3.Irreps("2x0e"))):
        return False
    features = node.simplify()
    scalars = o3.Irreps([(features[0].mul, "0e")])
    species = o3.Irreps([(layer.max_Za + 1, "0e")])
    for update in layer.updates:
        if not (type(update) is OneBodyFieldUpdate and linear_projection(update.embed_features, node, node)
                and linear_projection(update.embed_potential, potential, node) and linear_projection(update.embed_charges, spin, node)
                and linear_projection(update.species, species, scalars)
                and _product(update.dot, InvariantChannelDot, features, features, scalars)
                and _product(update.modulate, ScalarModulation, features, scalars, features)
                and gated_projection(update.readout, node, spin + o3.Irreps("2x0e"))):
            return False
    head = layer.nonlocal_head
    return (linear_projection(head.embed_density, spin, node) and linear_projection(head.embed_potential, potential, node)
            and all(_product(dot, InvariantChannelDot, features, features, scalars)
                    for dot in (head.dot_density, head.dot_potential))
            and all(type(m.mlp) is SiLUMLP and type(m.mlp.net) is nn.Sequential
                    and all(type(part) in (nn.Linear, nn.SiLU) for part in m.mlp.net)
                    for m in (*layer.updates, head)))


def _isotropic_overlap(kernel, radial, target):
    if not kernel.include_self:
        return True
    table = kernel.self_overlap
    if (type(table) is not _SelfOverlap or table.feature_dim != target or table.source_index.is_meta
            or table.overlap.is_meta or table.source_index.dtype != torch.long):
        return False
    source_l = kernel.density_max_l if type(kernel) is GaussianPotentialFeatures else kernel.max_l
    indices = [0] * radial + ([1, 2, 3] * radial if source_l and target > radial else [])
    if table.source_index.tolist() != indices or table.overlap.shape != (len(indices),):
        return False
    gains = table.overlap[radial:].reshape(-1, 3)
    return torch.equal(gains, gains[:, :1].expand_as(gains))


def verified(layer, rule):
    if rule == "site_prior":
        return type(layer.species) is nn.Embedding
    if rule == "site_readout":
        return (type(layer.project) is nn.Linear and layer.project.bias is None
                and type(layer.network) is nn.Sequential
                and all(type(m) in (nn.Linear, nn.GELU) for m in layer.network))
    if rule == "polar":
        return _polar_layout(layer)
    if rule == "drude":
        return not any(k in vars(layer) for k in ("_system", "_pair_energy", "_field", "_pairs"))
    return True


def check(layer, rule, ports, taps, periodic):
    """Check the common premises once for all outputs of a physical layer."""
    all_actions = ("rotation", "inversion", "translation", "permutation")
    if rule in ("polar", "drude", "softened") and periodic:
        return "unknown", all_actions, f"The {rule} rule requires open boundaries without a periodic mesh."
    if rule == "site_readout":
        if (ports["atom_vector_feature"] != Port("node", "1o", layer.channels)
                or any(ports[k].irrep != "0e" for k in ("atom_feature", "charge_feature", "initial_core", "initial_alpha"))):
            return "unknown", all_actions, "Site readout needs polar vectors and scalar features."
    if rule == "drude" and ports["site_offset"].irrep != "1o":
        return "unknown", all_actions, "The Drude sites need polar offsets."
    if rule == "polar":
        if (ports["atom_feature"] != _packed("node", layer.node_irreps)
                or taps != layer.num_output_blocks or taps != len(layer.sources.linears)
                or taps != len(layer.mixer.linears)):
            return "unknown", all_actions, "Polar field irreps or tap count differ from the Core."
        if layer.electrostatics_backend == "displaced" and (layer.density_max_l or layer.field_max_l):
            return "unknown", ("rotation", "inversion"), (
                "Fixed +x, +y and +z displaced charges approximate Gaussian multipoles in laboratory axes. "
                "The legacy y,z,x stencil also differs from the trainable MACE Core's x,y,z basis. "
                "Use the analytic kernel for an isotropic field."
            )
        if not (_isotropic_overlap(layer.potential, layer.potential.num_radial, layer.potential.out_dim)
                and _isotropic_overlap(layer.coulomb, 1, layer.nlm)):
            return "unknown", ("rotation", "inversion"), "Self overlap needs matching multipoles and isotropic gains."
        for sl, (mul, ir) in zip(layer.potential_irreps.slices(), layer.potential_irreps):
            gains = layer.field_feature_norms[sl].reshape(mul, ir.dim)
            if not torch.equal(gains, gains[:, :1].expand_as(gains)):
                return "unknown", ("rotation",), "The field gains must agree on every magnetic component."
    return None


def polar_inputs(layer, values, location, inputs, issue):
    """Trace the finite recurrence, including the alternate published readout."""
    from .symmetry import _record

    def emit(name, port, sources, op, problem=None):
        return _record(values, f"{location}.{name}", port, sources, location, op, op, problem)

    taps = inputs["atom_feature"]
    geometry = [inputs["Ra"], inputs["batch_seg"]]
    totals = [inputs[k] for k in ("Q", "S", "batch_seg")]
    spin = _packed("node", layer.spin_irreps)
    potential = _packed("node", layer.potential_irreps)
    correction = _packed("node", layer.spin_irreps + o3.Irreps("2x0e"))
    # The first balance consumes the raw sources and Fukui logits from
    # the taps. Later balances split each correction into delta and weights.
    density = initial = emit("density.0", spin, [taps, *totals], "polar_balance")
    for i in range(len(layer.updates)):
        field = emit(f"field.{i}", potential, [density, *geometry], "polar_project", issue)
        update = emit(f"update.{i}", correction, [taps, inputs["Za"], field, density], "polar_update")
        density = emit(f"density.{i+1}", spin, [density, update, *totals], "polar_balance")
    nonlocal_inputs = []
    if layer.add_nonlocal_energy:
        if layer.published_s_readout and len(layer.updates):
            nonlocal_inputs = [taps, initial, density, field]
        else:
            field = emit("field.final", potential, [density, *geometry], "polar_project", issue)
            nonlocal_inputs = [taps, density, field]
    return dict(Qa=[density], Sa=[density], spin_multipole=[density], dipole=[density, *geometry],
                E_coulomb_a=[density, *geometry], E_nonlocal_a=nonlocal_inputs)


def output_port(layer, field, inputs):
    if field == "charge_embedding":
        return Port("node", "0e", 2)
    if field == "site_offset":
        return Port("node", "1o", layer.sites)
    if field == "drude_offset":
        return inputs["site_offset"]
    if field == "spin_multipole":
        return _packed("node", layer.spin_irreps)
    if field == "dipole":
        return Port("graph", "1o", 1)
    return Port("graph" if field == "Embd" else "node", "0e", 1)
