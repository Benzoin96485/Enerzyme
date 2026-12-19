"""Additional contracts for open-boundary electrostatics and virtual sites."""

import torch
from torch import nn

from ... import layers as L
from ...layers.gto_electrostatics import GaussianMultipoleEnergy, GaussianPotentialFeatures
from ...mace.polar import NonlocalEnergyHead, OneBodyFieldUpdate, _LayerLinearSum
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
    "site_prior": "Use species scalars and atomic charges or an equal share of the molecular charge.",
    "site_readout": "Scalar channels and vector norms predict site parameters. Bias-free polar offsets "
                    "are rescaled by a function of their lengths.",
    "drude": "Distance-dependent fields update polar offsets. Anderson mixing uses the residual Gram matrix "
             "and stops by the largest squared residual norm. The spring energy is radial.",
    "softened": "Sum the scalar softened dispersion kernel over all unordered molecular pairs.",
}


def verified(layer, rule):
    if rule == "site_prior":
        return type(layer.species) is nn.Embedding
    if rule == "site_readout":
        return (type(layer.project) is nn.Linear and layer.project.bias is None
                and type(layer.network) is nn.Sequential
                and all(type(m) in (nn.Linear, nn.GELU) for m in layer.network))
    if rule == "polar":
        return (type(layer.sources) is type(layer.mixer) is _LayerLinearSum
                and type(layer.nonlocal_head) is NonlocalEnergyHead
                and all(type(u) is OneBodyFieldUpdate for u in layer.updates)
                and type(layer.potential) is GaussianPotentialFeatures
                and type(layer.coulomb) is GaussianMultipoleEnergy
                and layer.density_max_l in (0, 1) and layer.field_max_l in (0, 1)
                and layer.electrostatics_backend in ("analytic", "displaced")
                and not any(k in vars(layer) for k in ("_equilibrate", "_spin_potential", "_share_projection")))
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
                "Use the analytic kernel for an isotropic field."
            )
        for sl, (mul, ir) in zip(layer.potential_irreps.slices(), layer.potential_irreps):
            gains = layer.field_feature_norms[sl].reshape(mul, ir.dim)
            if not torch.equal(gains, gains[:, :1].expand_as(gains)):
                return "unknown", ("rotation",), "The field gains must agree on every magnetic component."
    return None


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
