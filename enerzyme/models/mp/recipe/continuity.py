"""Local sufficient conditions for continuity under discrete changes of a recipe graph.

Combine specialized row and leg proofs with live output, domain and branch
obligations. Orders are local sufficient conditions under the stated smooth
fixed-branch hypotheses. Never specialize to current trainable parameters.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from functools import partial

from .contracts import RECIPE, operator_contract
from .ir import check_recipe

# Only derivatives through order two are requested. Three is also a conservative
# bound on flat bump functions and on a window already zero near the boundary.
_POWERS = {
    "bessel_root": operator_contract("SphericalBesselRBFLayer", family="layer").exponent,
    "smooth_bessel": 3,
    "cosine": 2,
    "cosine_multiply_first": 2,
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
_SUM = {name for name, rule in RECIPE.items() if rule.boundary == "sum"}
_LOCAL = {name for name, rule in RECIPE.items() if rule.boundary == "local"}


def _resolved(op, *, training=True):
    return operator_contract(op.kind).resolve(op.literal, training=training, arity=len(op.inputs))


@dataclass(frozen=True)
class _Fact:
    power: int | float | None
    reason: str
    path: tuple[str, ...]
    # A packed field can contain both gates and raw channels. Mixing channels
    # drops the partition, while a direct split retains the selected columns.
    columns: tuple[_Fact, ...] = ()
    # Strictly positive below this radius and zero beyond it. A zero at
    # the graph boundary alone does not establish a softmax active set.
    support: float | None = None
    distance: bool = False
    # A clipped primitive may end strictly before the list changes. Keep
    # its own zero order separate from its (flat) outer-boundary behavior.
    clip: tuple[float, int] | None = None
    # A finite row of unspecified order is safe under multiplication
    # by a gate. An unresolved domain is not.
    regular: bool = True
    # A signed order p controls D^k f = O(t^(p-k)) for k = 0, 1, 2.
    # A matching lower bound on |f| is stronger. A projection, sum or
    # contraction can cancel, so a generic transfer forgets that bound.
    two_sided: bool = False

    def via(self, name, *, support=None, two_sided=False):
        return _Fact(self.power, self.reason, (*self.path, name), support=support,
                     regular=self.regular, two_sided=two_sided)

    def growth(self):
        p = self.power if self.regular else None
        bounded = None
        if p is not None and (p >= 0 or self.two_sided):
            bounded = p >= 0
        return dict(order=p, bounded=bounded, two_sided=self.two_sided,
                    derivative_orders=[p - 1, p - 2] if p is not None else None)


@dataclass(frozen=True)
class _Columns:
    fields: tuple
    lower_bounds: tuple = ()

    def at(self, name, cutoff):
        columns = []
        for width, field, kind, radius in self.fields:
            fact = (
                _window(field, kind, radius, cutoff)
                if radius is not None
                else _Fact(None if kind.startswith("unknown_") else 0, kind, (field,))
            )
            columns.extend([fact] * width)
        return _packed(name, columns)


def _packed(name, columns):
    weakest = _weakest(columns)
    return _Fact(weakest.power, weakest.reason, (*weakest.path, name), tuple(columns))


def _window(name, kind, radius, boundary, *, positive=False):
    if kind == "ones":
        return _Fact(0, "ungated_message", (name,))
    if kind == "raw_gaussian":
        # The centers depend on a length scale, but the basis has no compact support.
        return _Fact(0, "nonzero_radial", (name,))
    if radius is None or not 0 < radius < math.inf:
        return _Fact(None, "unknown_window", (name,))
    if kind == "unclamped_cosine":
        # A bare cosine reopens beyond its first zero. The caller owns the
        # list, so even a wider radius needs a separate check.
        if radius != boundary:
            return _Fact(0, "window_radius_mismatch", (name,))
        kind = "cosine"
    if kind not in _POWERS:
        return _Fact(None, "unknown_window", (name,))
    support = radius if positive else None
    if radius > boundary:
        return _Fact(0, "window_too_wide", (name,), support=support)
    power = _POWERS[kind]
    if radius < boundary:
        # Only actual compact-support branches create internal surfaces.
        clipped = kind in {"exponential", "cosine", "cosine_multiply_first", "xplor", "bessel_root"}
        return _Fact(3, "window", (name,), support=support, clip=(radius, power) if clipped else None)
    return _Fact(power, "window" if power else "nonzero_window", (name,), support=support)


def _weakest(facts):
    for fact in facts:
        if not fact.regular or (fact.power or 0) < 0:
            return fact
    return min(
        facts, key=lambda f: (0 if f.power == 0 else 1 if f.power is None else 2, f.power or 0, -len(f.path))
    )


def _product(facts):
    # An operand with no proven bound cannot spend a zero from another row.
    for fact in facts:
        if not fact.regular:
            return fact
    power = sum(f.power or 0 for f in facts)
    if power or any((f.power or 0) < 0 for f in facts):
        path = dict.fromkeys(k for f in facts if f.power for k in f.path)
        return _Fact(power, "window" if power > 0 else "singular_factor", tuple(path))
    # Prefer actionable causes over a longer but uninformative path through
    # the node features. In particular, flag a mismatch of radii at its source.
    priority = {"ungated_message": 0, "affine_bias": 1, "last_neighbor": 2}
    return max(facts, key=lambda f: (f.power is None, priority.get(f.reason, 3), len(f.path)))


def _preserves_zero(op):
    if op.kind == "irreps_linear":
        # Only even scalars admit an e3nn bias. It may move away
        # from zero during training even when initialized to zero.
        if not isinstance(op.literal, dict) or not op.literal.get("bias"):
            return True
        from e3nn import o3

        return not any(ir.is_scalar() for _, ir in o3.Irreps(op.literal["out"]))
    return _resolved(op).boundary == "preserve"


def _power_factor(contract, base, name, cutoff, domain):
    """Transfer y = (x + offset)^a, including a denominator's reciprocal."""
    if not domain or domain[0] not in ("separated", "simple_root"):
        return _Fact(None, "unproved_domain", (*base.path, name), regular=False)
    if not base.regular:
        return _Fact(None, "unproved_growth", (*base.path, name), regular=False)
    if domain[0] == "simple_root":
        # A simple zero at the list cutoff is separated from an inner clip.
        order = domain[1] if domain[2] == cutoff else 0
    elif (base.power or 0) < 0:
        # A finite shift preserves a proven pole. The chain rule includes
        # b^(a-2) (Db)^2, so a one-sided O bound on b is insufficient even
        # for a positive square root with an argument bounded below by 1.
        if not base.two_sided:
            return _Fact(None, "unproved_growth", (*base.path, name), regular=False)
        order = contract.exponent * base.power
    else:
        order = 0
    reason = "singular_factor" if order < 0 else "bounded_factor"
    return _Fact(order, reason, (*base.path, name), two_sided=True)


def _edge(op, name, facts, cutoff, domain=None):
    kind = op.kind
    contract = _resolved(op)
    rule = contract.boundary
    if rule == "domain":
        factor = _power_factor(contract, facts[-1], name, cutoff, domain)
        if len(facts) == 1:
            return factor
        return _product([facts[0], factor]).via(name, two_sided=facts[0].two_sided and factor.two_sided)
    if rule == "product":
        support = None
        if kind == "mul" and all(f.support is not None for f in facts):
            support = min(f.support for f in facts)
        two_sided = kind == "mul" and all(f.two_sided for f in facts)
        return _product(facts).via(name, support=support, two_sided=two_sided)
    if any(not f.regular or (f.power or 0) < 0 for f in facts) and kind not in ("scale", "divide"):
        # A nonlinear map of a divergent argument need not admit a power
        # expansion. Do not silently preserve or discard the singularity.
        return _Fact(None, "unproved_growth", (*op.inputs, name), regular=False)
    if kind in {"switch_window", "power_window", "windowed_sine", "exp_normal"} and not facts[0].distance:
        # Scalar type and spelling are insufficient. In particular, a user
        # instruction may bind bond_length before its first free reference.
        return _Fact(None, "unverified_distance", (*op.inputs, name))
    if kind == "exp_normal":
        return _window(name, "cosine", op.literal["cutoff_sr"], cutoff)
    if rule == "window":
        radius = op.literal["cutoff"]
        support = radius if kind in ("power_window", "switch_window") else None
        if radius > cutoff:
            return _Fact(0, "window_too_wide", (name,), support=support)
        # Ignore the additional sine zero. Modes can be rounded.
        power = contract.exponent
        clip = (radius, power) if radius < cutoff else None
        return _Fact(power if radius == cutoff else 3, "window", (name,), support=support, clip=clip)
    if kind == "gated_mlp":
        # The value branch has a zero-preserving activation. LayerNorm can
        # introduce a shift. Batch statistics can also couple surviving rows.
        if op.literal.get("norm") == "batch":
            return None
        if op.literal["bias"] or op.literal.get("norm") == "layer":
            return _Fact(0, "affine_bias", (name,))
        return facts[0].via(name)
    if kind == "cartesian_powers":
        # The degree-zero component is the weight itself.
        return facts[1].via(name)
    if rule == "select":
        return _weakest(facts[-2:]).via(name)
    if kind == "shell_decay":
        # exp(-r / r0) is finite and nonzero. Only density and window
        # contribute powers, even if the distance argument itself tends to zero.
        return _product([facts[0], facts[2]]).via(name)
    if kind == "s2_swiglu":
        # The grid branch multiplies two linear images before projection.
        # The additive scalar branch is SiLU(a) * b. A sigmoid can scale
        # the grid product, but cannot protect the scalar contribution.
        weakest = _weakest(facts)
        return _product([weakest, weakest]).via(name)
    if kind == "sphc_invariants":
        # The scalar CG contraction is homogeneous of degree two.
        return _product([facts[0], facts[0]]).via(name)
    if rule == "mix":
        return _weakest(facts).via(name)
    if _preserves_zero(op):
        constant = kind in {"scale", "divide"} and isinstance(op.literal, (int, float))
        support = facts[0].support if constant and op.literal > 0 else None
        return facts[0].via(name, support=support, two_sided=constant and op.literal != 0 and facts[0].two_sided)
    if rule == "affine":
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
    if rule == "free":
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
    from ..fusion import _active
    from ...layers.camp_radial import CAMPRadialLayer
    from ...layers.dpa3_radial import DPA3RadialLayer
    from ...layers.gaussian_filters import FACTORadialLayer
    from ...layers.radial_window import RadialWindowLayer
    from ...layers.xpainn_embedding import XPaiNNEmbeddingLayer
    from ...layers.dpa4_radial import DPA4ProjectionLayer, DPA4RadialLayer
    from ...layers.dpa4c_radial import DPA4CRadialLayer
    from ...layers.geometry import EdgeEnvelopeLayer, RadiusGraphLayer, RangeSeparationLayer
    from ...layers.grace_radial import GRACERadialLayer
    from ...layers.pair_embedding import PairChemicalRadialLayer
    from ...layers.rbf import (
        BaseRBF,
        BesselRBFLayer,
        ExpNormalSmearing,
        GaussianRBFLayer,
        PairGaussianRBFLayer,
        PathRadialLayer,
        SpeciesGaussianRBFLayer,
        SphericalBesselRadialLayer,
        SmoothBesselRBFLayer,
        SphericalBesselRBFLayer,
    )
    from ..basis.envelope import CUTOFF_REGISTER

    def transition(layer):
        kind = next((k for k, fn in CUTOFF_REGISTER.items() if layer.cutoff_fn is fn), None)
        return kind, layer.cutoff_sr

    windows, radii, caps = {}, [], []
    for layer in getattr(core, "pre_sequence", ()):
        if not _active(core, layer):
            continue
        names = getattr(layer, "_name_mapping", {})
        radial = names.get("rbf", "rbf")
        gate = names.get("cutoff_values_sr", "cutoff_values_sr")
        envelope = names.get("edge_envelope_weight", "edge_envelope_weight")
        if isinstance(layer, RangeSeparationLayer):
            radii.append(layer.cutoff_sr)
            if layer.cutoff_fn is None:
                windows.setdefault(gate, None)  # No write. The recipe may use its own window.
            else:
                windows[gate] = transition(layer)
            continue
        # Every active writer replaces the previous field, even if its own
        # vanishing order is unknown. RadialWindow only multiplies its input.
        if type(layer) is not RadialWindowLayer:
            for key in getattr(layer, "_output_fields", ()):
                windows.pop(names.get(key, key), None)
        if isinstance(layer, RadiusGraphLayer):
            radii.append(layer.cutoff)
            if layer.max_num_neighbors is not None:
                caps.append(("RadiusGraph", layer.max_num_neighbors))
        elif isinstance(layer, EdgeEnvelopeLayer):
            windows[envelope] = (layer.window.kind, layer.window.cutoff)
        elif isinstance(layer, ExpNormalSmearing):
            windows[radial] = ("cosine", layer.cutoff_sr)
        elif isinstance(layer, PathRadialLayer):
            windows[names.get("triplet_rbf", "triplet_rbf")] = ("polynomial_p", layer.basis.cutoff)
        elif isinstance(layer, SmoothBesselRBFLayer):
            windows[radial] = ("smooth_bessel", layer.cutoff_sr)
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
        elif type(layer) is XPaiNNEmbeddingLayer and hasattr(layer, "embedding"):
            # The optional upstream module returns an unclipped gate on the
            # caller's list. Only recognize the inspected implementation.
            try:
                from xequinet.nn.rbf import CosineCutoff
                from xequinet.nn.xpainn import XEmbedding
            except ImportError:
                continue
            if type(layer.embedding) is XEmbedding and type(layer.embedding.cutoff_fn) is CosineCutoff:
                windows[envelope] = ("unclamped_cosine", layer.embedding.cutoff_fn.cutoff)
        elif type(layer) is RadialWindowLayer:
            # Attenuation alone is not a cutoff. With the explicit envelope
            # the previous expansion need only be bounded here.
            if layer.envelope == "polynomial":
                windows[radial] = ("polynomial_p", layer.cutoff_sr)
        elif type(layer) is FACTORadialLayer and layer.filters is not None:
            from ...facto.geometry import FACTOFilters

            filters = layer.filters
            if type(filters) is not FACTOFilters:
                continue
            windows[envelope] = ("facto", filters.cutoff)
            if all(_projection_issue(m) is None for m in filters.tensor_filters):
                windows[radial] = ("facto", filters.cutoff)
        elif type(layer) is DPA3RadialLayer and layer.num_rbf is not None:
            windows[radial] = _Columns(
                (
                    (1, "distance", "ungated_message", None),
                    (1, "edge_switch", layer.switch, layer.e_rcut),
                    (1, "angle_switch", layer.switch, layer.a_rcut),
                    (1, "protected_r2", "ungated_message", None),
                    (layer.num_rbf - 4, "edge_seed", "affine_bias", None),
                ),
                # The fourth channel is clamp_min(r + protection, 1e-12)^2.
                lower_bounds=(0, 0, 0, max(1.e-12, layer.env_protection) ** 2, -math.inf),
            )
        elif type(layer) is CAMPRadialLayer and layer.banks:
            fields = []
            for bank in layer.banks:
                for path in bank.paths:
                    issue = _projection_issue(path)
                    if issue:
                        fields.append((layer.dim_embedding, "path_projection", issue, None))
                    else:
                        fields.append((layer.dim_embedding, "pair_basis", "polynomial_p", layer.cutoff_sr))
            windows[radial] = _Columns(tuple(fields))
        elif type(layer) in (DPA4RadialLayer, DPA4CRadialLayer):
            from .moment_symmetry import radial_contract

            if radial_contract(layer):
                windows[envelope] = ("c3", layer.cutoff_sr)
                # DPA4C exports a separate envelope and *raw* amplitudes.
                if type(layer) is DPA4RadialLayer:
                    windows[radial] = windows[envelope]
        elif isinstance(layer, (PairChemicalRadialLayer, DPA4ProjectionLayer)) and radial in windows:
            # These two producers use a bias-free projection of the same
            # expansion. A user-supplied replacement still needs inspection.
            pair = isinstance(layer, PairChemicalRadialLayer)
            projection = layer.basis if pair else layer.radial_feat_mlp
            field = "edge_embedding" if pair else "edge_radial_features"
            if _projection_issue(projection) is None:
                windows[names.get(field, field)] = windows[radial]
        elif type(layer) in (PairGaussianRBFLayer, SpeciesGaussianRBFLayer):
            # Changing the distance or Gaussian parameters by species adds no envelope.
            windows[radial] = ("raw_gaussian", None)
        elif isinstance(layer, BaseRBF):
            # DistanceBasis.get_rbf uses the supplied range weight in preference
            # to its own transition. Certain bases include an internal envelope.
            if layer.apply_cutoff_fn:
                windows[radial] = windows.get(gate) or transition(layer)
            elif type(layer) is GaussianRBFLayer:
                windows[radial] = (
                    ("polynomial_p", layer.cutoff_sr)
                    if layer.flavor == "gemnet-oc"
                    else ("raw_gaussian", None)
                )
            elif isinstance(layer, BesselRBFLayer) and layer.flavor in {
                "dimenet",
                "nequip",
                "esen",
                "gemnet",
                "mace",
            }:
                radius = layer.basis_cutoff if layer.flavor == "gemnet" else layer.cutoff_sr
                if layer.flavor == "nequip":
                    from ..basis.envelope import PolynomialEnvelope
                    from ..nn.guards import can_inline

                    taper = layer.envelope
                    if type(taper) is not PolynomialEnvelope or not can_inline(taper):
                        windows.pop(radial, None)
                        continue
                    radius = taper.cutoff
                windows[radial] = ("polynomial_p", radius)
    # Resolve aliases at the consumer after all pre-Core writes.
    fields = windows.copy()
    for key, name in getattr(core, "_name_mapping", {}).items():
        if key != name:
            if name in fields:
                windows[key] = fields[name]
            else:
                windows.pop(key, None)
    return windows, radii, caps


def _bound_radials(core, binding, windows):
    """Use the adapter's actual providers before checking individual leg radii."""
    from ...layers.rbf import SubgraphRadialLayer
    from ..basis.fourier_bessel import SphericalBesselRadial
    from ..fusion import _active, _plain
    from ..radial_stack import producer

    views = binding["template"].get("edge_views", {})
    subgraphs = binding.get("subgraph_radials", {})
    aliases = binding.get("radial_sources") or {}
    names = getattr(core, "_name_mapping", {})
    for entry in binding["template"].get("radial_inputs", ()):
        name = entry["name"]
        key = "recipe_" + name
        subgraph = subgraphs.get(name)
        field = subgraph[0] if subgraph else aliases.get(key)
        if field is None:
            continue
        source = windows.get(field)
        windows.pop(key, None)
        layer = producer(getattr(core, "pre_sequence", ()), names.get(field, field))
        if (layer is None or not _active(core, layer) or not _plain(layer, "get_rbf", "_get_rbf")
                or layer._name_mapping.get("Dij_sr") != names.get("Dij_sr", "Dij_sr")):
            continue
        if subgraph:
            _, view, repeat_m = subgraph
            if (type(layer) is SubgraphRadialLayer and type(layer.basis) is SphericalBesselRadial
                    and _plain(layer.basis) and layer.basis.cutoff == views[view]["cutoff"]
                    and layer.basis.repeat_m == repeat_m
                    and layer.basis.angular_dim * layer.basis.num_radial == entry["width"]):
                windows[key] = ("polynomial_p", layer.basis.cutoff)
        elif isinstance(source, tuple) and getattr(layer, "num_rbf", None) == entry["width"]:
            windows[key] = source


def _source(core, radii, windows):
    if isinstance(core, dict):
        return core, None, "recipe"
    if getattr(core, "recipe_spec", None) is not None:
        return core.recipe_spec, None, "recipe"
    from .bind import BINDINGS, bind_recipe_blocks
    from .named_symmetry import _adapter_view, _inspection_copy

    binding = getattr(core, "block_recipe", None)
    source = "bound_recipe" if binding else "native_template"
    if hasattr(core, "_preset_source"):
        if not binding and core._preset_source[0] not in BINDINGS:
            return None, None, "native"
        try:
            # Use the same live owners, specialization and schedule as
            # symmetry checks. A template alone cannot establish gating.
            projected, _, _, _ = _adapter_view(core)
            binding = projected.block_recipe
        except ValueError:
            return None, None, "changed_named_source"
    elif not binding:
        import torch

        if getattr(core, "architecture", None) not in BINDINGS:
            return None, None, "native"
        with torch.random.fork_rng(devices=[]):
            shadow = _inspection_copy(core)
            bind_recipe_blocks(shadow, cutoff=min(radii, default=getattr(core, "cutoff_sr", None)))
            binding = shadow.block_recipe
    spec = binding.get("template")
    if spec:
        _bound_radials(core, binding, windows)
    if spec and binding.get("missing_window") == "ones":
        field = spec.get("window_input")
        if field in windows and windows[field] is None:
            windows[field] = ("ones", None)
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
    return _window("window", *(windows.get(field) or (kind, radius)), cutoff, positive=True)


def _inputs(spec, program, cutoff, windows):
    facts = {"window": _input_window(spec, windows, cutoff, program.cutoff)}
    for key, domain in (("bond_length", "edge"), ("fragment_distance", "fragment_edge")):
        if key in program.fixed_inputs and program.ports[key].domain == domain:
            facts[key] = _Fact(0, "ungated_message", (key,), distance=True)
    for key in ("rbf", "edge_embedding", "edge_radial_features"):
        if key != "rbf" and key not in spec.get("embedding_inputs", {}):
            continue
        if isinstance(windows.get(key), _Columns):
            facts[key] = windows[key].at(key, cutoff)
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


def _attention(op, args, emit, boundary):
    """Check surviving weights and the joint zero-mass limit separately."""
    if op.kind == "softmax_receiver":
        emit(_Fact(0, "softmax_denominator", (op.inputs[0],)), role="denominator")
        return _Fact(0, "ungated_message", (op.name,))
    options = op.literal or {}
    mode = options.get("normalization", "softmax")
    score, gate = args[:2]
    if not score.regular or (score.power or 0) < 0:
        # A positive null mass bounds the denominator from below. It does
        # not bound exp(score) times a shrinking window from above.
        issue = _Fact(None, "unbounded_logit", score.path, regular=False)
        emit(issue, role="logit", normalization=mode)
        return issue.via(op.name)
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
    # A row masked out on an open interval is identically zero there.
    # Its actual last-neighbor limit is checked at the inner radius.
    if options.get("null_mass") or (gate.support is not None and gate.support < boundary):
        return gate.via(op.name)
    # With u_i = exp(s_i) w_i, the denominator in unshifted units is
    # sum(u) + c + eps * max(c, max(u)). Only c is a positive lower bound.
    # For c=0 the sole active edge has weight 1/(1+eps) until it vanishes.
    return _Fact(0, "last_neighbor", (op.name,))


def _inner_boundaries(program, values, boundary, order, record, trace, limits, prefix):
    """Trace clips and positive softmax masses inside a larger fixed graph."""
    masks = {}
    for op in program.ops:
        if op.name not in values or op.kind != "attention" or (op.literal or {}).get("normalization", "softmax") != "softmax":
            continue
        gate = values.get(op.inputs[1])
        if gate is None or not gate.power:
            continue  # Already unguarded or unresolved at the list boundary.
        if gate.support is None:
            # A signed feature can cross zero anywhere, even if it has a
            # perfect outer gate. segment_softmax tests envelope > 0.
            record("short", boundary, _Fact(None, "unknown_attention_support", (*gate.path, op.name)),
                   operation=op.kind, output=op.name, role="active_set")
        elif gate.support < boundary:
            masks.setdefault(("short", gate.support), set()).add(op.name)

    # Revisit only live paths from a clipped feature. Its vanishing
    # order on the larger list says nothing about this inner radius.
    clips = {k: v.clip for k, v in values.items() if isinstance(v, _Fact) and v.clip}
    if clips:
        reads = set(program.returns).union(*(op.inputs for op in program.ops
                    if any(limits.live(prefix + name) for name in op.outputs)))
        for name, (radius, power) in clips.items():
            if name not in reads:
                continue
            graph = _DOMAINS[program.ports[name].domain]
            if power <= order:
                masks.setdefault((graph, radius), set()).add(name)
            elif (graph, radius) not in masks:
                # Keep a smooth control available at the same probe radius.
                record(graph, radius, _Fact(power, "window", (name,)),
                       operation="window", output=name, role="inner_window")

    for (domain, radius), roots in masks.items():
        clipped = bool(roots.intersection(clips))
        # Do not require unrelated sums to vanish at an internal mask.
        affected = set(roots)
        for op in program.ops:
            if any(k in affected and program.ports[k].domain != "node" for k in op.inputs):
                affected.update(op.outputs)

        def check(graph, cutoff, fact, *, affected=affected, **where):
            if where.get("output") in affected:
                if clipped:
                    where.setdefault("role", "inner_window")
                record(graph, cutoff, fact, **where)

        # Re-evaluate both the denominator and the eventual message gate
        # here. A later window protects the last row, never the other rows'
        # normalization. State powers at the outer cutoff cannot be reused.
        inner = (trace("shared", boundary, {}, check, fragment_radius=radius) if domain == "fragment"
                 else trace("shared", radius, {}, check))
        for key in program.returns:
            if key in affected and _DOMAINS.get(program.ports[key].domain) == domain and key in inner:
                op = "window" if clipped else "attention"
                record(domain, radius, inner[key], operation=op, output=key, role="edge_state")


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
            source = options["basis"].get("radial")
            if source:
                key = "recipe_" + source
                radial = (_window(source, *windows[key], boundary) if key in windows
                          else _Fact(None, "unspecified_radial_gate", (source,)))
            incoming = radial.via("angular")
        result["angular"] = _Legs(incoming, outgoing)
    return result


def _triplet_op(op, program, args, values, cutoff, region, record, domain):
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
        incoming = _edge(op, name, [a.incoming for a in pairs], cutoff, domain)
        outgoing = _edge(op, name, [a.outgoing for a in pairs], cutoff, domain)
        if incoming is None:
            if name == op.name and op.kind not in _LOCAL:
                emit(_Fact(None, "unknown_row_coupling", ()), "both")
            incoming = outgoing = _Fact(None, "unknown_operation", (name,))
        values[name] = _Legs(incoming, outgoing)


def _cloud_block(program, cutoff, record):
    """Follow pair envelopes through anchored weights and edge-memory increments.

    check_clouds enforces a single distance source, tethered center updates
    and restoration of the previous memories when a row becomes inactive.
    The cloud candidate list includes the motion bounds of both endpoints.
    """
    values = {}
    for op in program.ops:
        args = [values.get(k, _Fact(None, "unknown_cloud_path", (k,))) for k in op.inputs]

        def emit(fact, role, **extra):
            record("cloud", cutoff, fact.via(op.name), operation=op.kind, output=op.name, role=role, **extra)

        if op.kind == "cloud_radial":
            # The softened distance maps the physical cutoff to one with a
            # finite nonzero derivative. Both outputs include the C3 gate.
            for name in op.outputs:
                values[name] = _window(name, "c3", cutoff, cutoff)
        elif op.kind in {"scalar_memory", "vector_memory"}:
            # Track the increment, not the value of the persistent memory.
            gate = args[4] if op.kind == "scalar_memory" else args[2]
            values[op.name] = gate.via(op.name)
        elif op.kind == "restore_edges":
            emit(_weakest(args[3:]), "memory_increment")
        elif op.kind == "anchor_attention":
            # mass = exp(4 tanh(anchor / 4)) stays strictly positive.
            emit(args[3], "denominator", positive_null_mass=True)
            values[op.name] = args[3].via(op.name)
        elif op.kind == "cloud_filters":
            for name in op.outputs:
                values[name] = args[0].via(name)
        elif op.kind == "cloud_sum":
            # Every scalar, vector and tensor summand is linear in one of
            # these three filters. The geometric coefficients can be nonzero.
            emit(_weakest(args[1:4]), "message")
        elif op.kind == "contract" and any(program.ports[k].domain == "cloud_pair" for k in op.inputs):
            emit(_Fact(None, "unknown_cloud_path", op.inputs), "contraction")


def _empty_limit(op, updates):
    """Limit of an update that is skipped when its last source row leaves."""
    name = op.inputs[1]
    return updates.get(name, _Fact(None, "empty_graph_branch", (name,)))


def _propagate_update(op, updates):
    # These are *node* (or bond) updates relative to zero on an empty list.
    # Ordinary persistent node states do not have that zero reference.
    if len(op.inputs) != 1 or op.inputs[0] not in updates:
        return
    fact = updates[op.inputs[0]]
    if _preserves_zero(op):
        for name in op.outputs:
            updates[name] = fact.via(name)
    elif op.kind in {"linear", "so3_linear", "irreps_linear"}:
        if isinstance(op.literal, dict) and op.literal.get("bias") is False:
            updates[op.name] = fact.via(op.name)
        else:
            updates[op.name] = _Fact(0, "affine_bias", (op.name,))


def _block(program, carry, inputs, radii, record, region, spec, views, evaluation, limits, prefix):
    updates = {}
    bounds = dict(spec.get("site_bounds", {}))
    values = {**carry, **inputs}
    for op in program.ops:
        if not any(limits.live(prefix + name) for name in op.outputs):
            continue
        training = not evaluation and limits.values.get(prefix + op.name, {}).get("training", True)
        contract = _resolved(op, training=training)
        if op.kind == "dropout" and (not training or op.literal["p"] == 0):
            # Evaluation is the identity. In training a changed row count may
            # instead resample masks on surviving rows.
            op = replace(op, kind="scale", literal=1.0)
        _propagate_update(op, updates)
        domains = [program.ports[k].domain for k in op.inputs]
        if (
            "roles" in spec
            and "source" in domains
            and op.kind
            not in {
                "sender",
                "row_gather",
                "pair_radial_mlp",
                "degree_bilinear",
                "linear",
                "linear_no_bias",
                "layer_norm",
                "silu",
                "so3_linear",
            }
        ):
            # A role graph can compress its source bank to the reached rows.
            # This is transparent only to row-local maps followed by gathers.
            record(
                "roles",
                radii["short"],
                _Fact(None, "unknown_row_coupling", (op.name,)),
                operation=op.kind,
                output=op.name,
            )
        args = [values.get(k, _Fact(0, "ungated_message", (k,))) for k in op.inputs]
        if views and views.apply(op, program, domains, args, values, record):
            continue
        if "triplet" in domains or any(program.ports[name].domain == "triplet" for name in op.outputs):
            _triplet_op(op, program, args, values, radii["short"], region, record,
                        limits.domains.get(prefix + op.name))
            continue
        edges = [a for a, d in zip(args, domains) if d in _DOMAINS]
        graph = next((_DOMAINS[d] for d in domains if d in _DOMAINS), "short")

        def emit(fact, **context):
            if region != "inside":
                record(graph, radii[graph], fact.via(op.name), operation=op.kind, output=op.name, **context)

        if op.kind == "dropout" and contract.row_guard is not None and domains[0] == "node":
            emit(_Fact(None, "empty_graph_branch", (op.inputs[0],)), role="empty_graph")
        elif (op.kind == "divide" and contract.row_guard is not None
                and domains[0] not in ("edge", "triplet")):
            # The implementation returns x rather than x / d when the
            # final edge leaves. A gated sum has a zero limit. A persistent
            # state need not, even if every edge message vanishes.
            key = op.inputs[0]
            if op.literal.get("trainable") or op.literal["value"] != 1:
                emit(updates.get(key, _Fact(0, "empty_graph_branch", (key,))), role="empty_graph")
        elif contract.boundary == "empty_zero":
            # This mixer returns zero on an empty list. Its linear image
            # must converge to zero on the nonempty side.
            key = op.inputs[0]
            if key not in updates:
                emit(_Fact(None, "empty_graph_branch", (key,)), role="empty_graph")
            else:
                updates[op.name] = updates[key].via(op.name)
        elif op.kind == "site_step":
            bounds[op.name] = op.literal["radius"]
        elif op.kind == "site_neighbors":
            # The schema validates the two offset bounds. Recheck the *actual*
            # parent radius since an earlier range layer may be narrower.
            a, b, _ = op.inputs
            delta, distance, support = op.outputs
            required = op.literal + bounds[a] + bounds[b]
            values[delta] = _Fact(0, "ungated_message", (delta,))
            values[distance] = _Fact(0, "ungated_message", (distance,))
            values[support] = _window(support, "c3", required, radii["short"])
        elif op.kind in {"split_widths", "split"} and args[0].columns:
            start = 0
            for name in op.outputs:
                stop = start + program.ports[name].width
                values[name] = _packed(name, args[0].columns[start:stop])
                start = stop
        elif op.kind in _SUM:
            emit(args[0])
            if op.kind in {"sum_receiver", "sum_sender"}:
                updates[op.name] = args[0].via(op.name)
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
            emit(_empty_limit(op, updates), role="empty_graph")
        elif op.kind in {"attention", "softmax_receiver"}:
            values[op.name] = _attention(op, args, emit, radii[graph])
        else:
            for name in op.outputs:
                domain = program.ports[name].domain
                if domain in _DOMAINS:
                    graph = _DOMAINS[domain]
                    key = prefix + name
                    value = _edge(op, name, args, radii[graph], limits.domains.get(key))
                    if contract.boundary == "domain" and key in limits.domains and radii[graph] == limits.radii[key]:
                        limits.growth[key] = value.growth()
                    if value is None and name == op.name and op.kind not in _LOCAL:
                        # An opaque operation might change *other* rows too,
                        # independently of any gate on the disappearing row.
                        emit(_Fact(None, "unknown_row_coupling", ()))
                    values[name] = value or _Fact(None, "unknown_operation", (name,))
                elif edges:
                    emit(_Fact(None, "unknown_reduction", (op.inputs[0],)))
                    break
    return values


_FIELD_INPUTS = ("idx_i", "idx_j", "vij_lr")


def _field_kernel(model):
    """Resolve the recipe geometry or the equivalent live native operator."""
    if isinstance(model, dict):
        return model.get("multipoles")
    from torch.nn import ModuleList
    from ..nonlocal_.pima import PIMABlock
    from .geometry import Geometry

    geometry = getattr(getattr(model, "embed", None), "geometry", None)
    if type(geometry) is Geometry:
        return geometry.multipoles
    blocks = getattr(model, "blocks", ())
    if isinstance(blocks, (ModuleList, list, tuple)) and blocks:
        block = blocks[-1]
        if type(block) is PIMABlock and block.input_fields == _FIELD_INPUTS:
            return dict(cutoff=block.cutoff, charges=block.charge is not None, backend=block.backend,
                        switch_width=block.switch_width)
    return None


def _field_boundary(model, options, external_cutoff):
    cutoff = options["cutoff"]
    if external_cutoff is not None and external_cutoff < cutoff:
        return external_cutoff, _Fact(0, "truncated_pair_term", ("input_pairs", "field_operator"))
    if not options.get("switch_width"):
        return cutoff, _Fact(0, "hard_multipole_cutoff", ("field_operator",))
    # The same quintic multiplies every charge/dipole component in the
    # dense and sparse kernels. Do not infer a taper from stale metadata.
    kernel = _field_kernel(model)
    defaults = dict(charges=False, backend="auto", switch_width=0.)
    if not isinstance(kernel, dict) or {**defaults, **kernel} != {**defaults, **options}:
        return cutoff, _Fact(None, "unverified_multipole_kernel", ("field_operator",))
    return cutoff, _window("field_operator", "smoothstep", cutoff, cutoff)


def input_pair_consumers(model):
    """Terms that read the original pair list independently of the local cutoff."""
    result = []
    field = _field_kernel(model)
    if isinstance(field, dict):
        result.append(dict(layer="multipole_field", fields=list(_FIELD_INPUTS), radius=field.get("cutoff")))
    if getattr(model, "post_sequence", ()):
        from .continuity_pairs import post_pair_consumers

        result.extend(post_pair_consumers(model))
    return result


def explain_continuity(model, *, order=1, max_neighbors=None, external_cutoff=None, suggest=False):
    """Inspect a standalone recipe dict or built core without changing its execution.

    Order 0/1/2 requests continuity of energy/forces/Hessian at graph changes.
    Supply an external neighbor cap if the graph was truncated outside the model.
    For edge_set=lr or field and post-Core terms reading the original pair list,
    external_cutoff declares the actual input list radius.
    A guarded report is conditional on smooth fixed-graph operations and on the
    specified graph construction. Follow live data and branch decisions to
    energy (or the exposed features of a bare Core), including the readout,
    internal radial windows and scalar switching surfaces. Set suggest=True for advice
    and a checked candidate for supported local edits. Nothing is applied.
    """
    if type(order) is not int or order not in (0, 1, 2):
        raise ValueError("order must be 0, 1 or 2")
    if max_neighbors is not None and (type(max_neighbors) is not int or max_neighbors < 1):
        raise ValueError("max_neighbors must be a positive integer")
    return _inspect(model, order, max_neighbors, external_cutoff=external_cutoff, suggest=suggest)


def _live_mismatch(model, spec, programs):
    from ...preset_source import matches_recipe

    # Plain source dictionaries and hypothetical edits do not own a
    # concrete schedule. A live standalone recipe does.
    if not hasattr(model, "recipe_plan"):
        return
    from .core import matches_window
    from .optimize import plan

    names = list(programs)
    if len(names) != len(model.blocks) or tuple(map(names.index, spec["schedule"])) != tuple(model.schedule):
        return ("schedule",)
    if spec.get("sphc", {}).get("init") == "weighted_sum" and not matches_window(model.embed, spec):
        return ("embedding", "window")
    options = model.recipe_plan
    if "clouds" in spec:
        from .clouds import support_mismatch

        if mismatch := support_mismatch(model, spec):
            return mismatch
    for name, block in zip(names, model.blocks, strict=True):
        program = programs[name]
        if "clouds" not in spec and (
            getattr(block, "cutoff", None) != program.cutoff or not matches_window(block, spec, program.cutoff)
        ):
            return (name, "window")
        target, _ = plan(program, options["optimize"], fuse_edges=options["fuse_edges"])
        if target.describe() != getattr(block, "_recipe_program", None):
            return (name, "program")
    if not matches_recipe(model):
        return ("module_structure",)


def _inspect(model, order, max_neighbors, *, external_cutoff=None, assumed_input=None, suggest=False):
    windows, radii, caps = _layers(model)
    spec, repeats, source = _source(model, radii, windows)
    external = spec is not None and spec.get("edge_set") == "lr"
    readers = input_pair_consumers(model)
    if external_cutoff is not None:
        if not (external or readers) or type(external_cutoff) not in (float, int) or not 0 < external_cutoff < math.inf:
            raise ValueError("external_cutoff requires a finite positive radius and edge_set=lr or an input pair consumer")
    if assumed_input is not None:
        field, family, radius = assumed_input
        windows[field] = (family, radius)
    checks = []
    report = dict(order=order, source=source, scope="local_recipe_topology", checks=checks)

    if readers:
        report["input_pair_consumers"] = readers
    if external_cutoff is not None:
        report["external_cutoff"] = external_cutoff

    def record(graph, cutoff, fact, **location):
        if external and graph == "short" and location.get("role") != "pair_energy":
            graph = "long"
        power = fact.power
        status = "unknown" if power is None else "guarded" if power > order else "risk"
        reason = "insufficient_order" if power is not None and 0 < power <= order else fact.reason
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

    if external_cutoff is not None:
        for reader in readers:
            if "radius" in reader:
                continue  # Checked at the live operation or energy reduction.
            fact = _Fact(None, "pair_term_boundary", ("input_pairs", reader["layer"]))
            record("long", external_cutoff, fact, operation=reader["layer"])
    if max_neighbors is not None:
        caps.append(("external", max_neighbors))
    views = None
    programs = {}
    if spec is None:
        if source == "changed_named_source":
            record("short", min(radii, default=None), _Fact(None, "live_recipe_mismatch", ("named_source",)))
        else:
            record("short", None, _Fact(None, "missing_recipe", ()))
    else:
        state, programs = check_recipe(spec)
    if spec is not None and source == "recipe" and (mismatch := _live_mismatch(model, spec, programs)):
        # Retain real crossing radii for numerical probes, without
        # attributing the source's vanishing order to the changed code.
        radius = external_cutoff if external else min(radii, default=None)
        live = {block.cutoff for block in model.blocks if getattr(block, "cutoff", None)}
        if radius is not None:
            live = {r for r in live if r < radius} | {radius}
        for value in sorted(live) or [None]:
            record("short", value, _Fact(None, "live_recipe_mismatch", mismatch))
        spec = None
    if spec is not None:
        cutoff = external_cutoff or spec["cutoff"]
        if not external:
            cutoff = min([cutoff, spec["cutoff"], *radii])
        fragments = spec.get("fragments", {})
        if fragments and fragments["mode"] != "precomputed":
            record("fragment", fragments["cutoff"], _Fact(None, "changing_fragments", ("fragments",)))
        for key in ("neighbors", "biknn", "spin_grid", "fragments"):
            cap = spec.get(key, {}).get("max_neighbors")
            if cap:
                caps.append((key, cap))
        if "bond_graph" in spec or "edge_views" in spec:
            from .continuity_views import ViewTrace

            views = ViewTrace(spec, windows, cutoff, record)
        if "clouds" in spec:
            # The lift uses a nuclear graph. The interaction uses the separate
            # graph of moving centers whose distances are recomputed per step.
            record(
                "short",
                spec["cutoff"],
                _window("cloud_window", "c3", spec["cutoff"], spec["cutoff"]),
                operation="cloud_lift",
                output="cloud_embedding",
            )
        if spec.get("local_frame"):
            record("local_frame", None, _Fact(None, "unsupported_topology", ("local_frame",)))
        if external and external_cutoff is None and assumed_input is None:
            record("long", None, _Fact(None, "external_topology", ("edge_set",)))

    for key, cap in caps:
        record(
            "fragment" if key == "fragments" else "short",
            None,
            _Fact(0, "neighbor_cap", (key,)),
            max_neighbors=cap,
        )

    if spec is not None:
        from .boundary_limits import BoundaryLimits

        limits = BoundaryLimits(model, spec, programs, cutoff, repeats, windows)
        if limits.features:
            report["energy_features"] = limits.features
        carry = {}
        if spec.get("sphc", {}).get("init") == "weighted_sum":
            # Geometry seeds the spherical coordinates before the first block.
            gate = _input_window(spec, windows, cutoff)
            record("short", cutoff, gate.via("chi"), operation="weighted_sum", output="chi")
            if gate.clip:
                radius, _ = gate.clip
                record("short", radius, _input_window(spec, windows, radius).via("chi"),
                       operation="weighted_sum", output="chi", role="inner_window")
        triplet_cutoff = spec.get("triplets", {}).get("cutoff", cutoff)
        if "multipoles" in spec:
            field_radius, field = _field_boundary(model, spec["multipoles"], external_cutoff)
        evaluation = False
        if hasattr(model, "modules") and any(op.kind == "dropout" for p in programs.values() for op in p.ops):
            from ..nn.guards import has_hooks

            evaluation = not any(m.training or has_hooks(m) for m in model.modules())
        for step, block in enumerate(spec["schedule"] * (repeats or 1)):
            program = programs[block]
            boundary = min(cutoff, program.cutoff or cutoff)
            sink = partial(record, step=step, block=block)
            if "clouds" in spec:
                _cloud_block(program, spec["cutoff"], sink)
                continue
            if "multipoles" in spec:
                for op in program.ops:
                    if op.kind == "multipole_field":
                        sink("long", field_radius, field.via(op.name), operation=op.kind, output=op.name)

            # Evaluate the same edge expressions at the actual boundary of
            # each graph. An outer window is generally nonzero at an inner cutoff.
            regions = (
                (("inside", triplet_cutoff), ("outside", boundary))
                if triplet_cutoff < boundary
                else (("shared", boundary),)
            )

            def trace(region, radius, previous, emit, *, fragment_radius=None):
                inputs = _inputs(spec, program, radius, windows)
                inputs.update(_triplet_inputs(spec, windows, radius, inputs["rbf"]))
                if views:
                    inputs.update(views.inputs(program))
                return _block(
                    program,
                    previous,
                    inputs,
                    {"short": radius, "fragment": fragment_radius or fragments.get("cutoff")},
                    emit,
                    region,
                    spec,
                    views,
                    evaluation,
                    limits,
                    f"{step}.{block}.",
                )

            for region, radius in regions:
                values = trace(region, radius, carry.get(region, {}), sink)
                if region != "inside":
                    _inner_boundaries(program, values, radius, order, sink, trace, limits, f"{step}.{block}.")
                carry[region] = {
                    key: values[ret]
                    for key, ret in zip(state, program.returns)
                    if (
                        state[key].domain in _DOMAINS
                        or state[key].domain == "triplet"
                        or (views and state[key].domain in views.axes)
                    )
                    and ret in values
                }
        if spec.get("output_field") == "edge_feature":
            key = spec["output_state"]
            outer_state = carry.get("outside", carry.get("shared", {}))
            features = outer_state.get(key, _Fact(None, "unknown_edge_state", (key,)))
            record("short", cutoff, _edge_readout(model, features), operation="edge_readout", output="Ea")
        limits.finish(report, record)
    if not checks:
        record("short", None, _Fact(None, "no_reductions", ()))
    if getattr(model, "post_sequence", ()):
        from .continuity_pairs import pair_energy_checks

        molecular = pair_energy_checks(model, external_cutoff, record)
        if molecular:
            report["molecular_pair_outputs"] = molecular
    statuses = {row["status"] for row in checks}
    report["status"] = "risk" if "risk" in statuses else "guarded" if statuses == {"guarded"} else "unknown"
    if suggest:
        from .continuity_design import design_advice

        report["design"] = design_advice(model, report, max_neighbors, programs, windows)
    return report
