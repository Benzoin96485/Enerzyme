"""Geometry shared by the scheduled blocks of one recipe invocation."""

import torch
from torch import nn

from ..basis.envelope import polynomial_envelope
from ..basis.fourier_bessel import SphericalFourierBesselBasis
from ..basis.radial import SphericalBesselBasis, alignn_gaussian_terms, gaussian_expansion
from ..basis.triplet import bond_angle, joint_zonal_basis, line_graph_cosine, triplet_angles
from ..core import initial_angular_features
from ..ops import one_hot
from ..graph import TripletRequest
from . import bonds
from .v2 import geometry_ports
from .views import Views


def _local_frames(ctx, center, eps, node, edge):
    from ..message.frame.geometry import (
        alphanet_edge_frame,
        leftnet_edge_frame,
        leftnet_node_frame,
        require_matching_distance,
        require_same_graph,
        subtract_graph_mean,
        unit_vector,
    )

    i, j = ctx.receiver, ctx.sender
    pos = ctx.inputs["Ra"]
    if pos.shape != (ctx.num_nodes, 3):
        raise ValueError("Ra must have shape (atoms, 3)")
    require_same_graph(ctx.batch, i, j)
    if center == "neighbors" and edge:
        axes, direction = alphanet_edge_frame(pos, ctx.vec, ctx.dist, i, j, eps)
    else:
        require_matching_distance(ctx.vec, ctx.dist)
        if node or edge:
            pos = subtract_graph_mean(pos, ctx.batch, ctx.inputs.get("N"))
        if node:
            ctx.cache["recipe_input", "node_frame"] = leftnet_node_frame(pos, i, j, eps, ctx.batch, ctx.inputs.get("N"))
        if edge:
            axes, direction = leftnet_edge_frame(pos, ctx.vec, i, j, eps)
        else:
            direction = unit_vector(ctx.vec, eps)
    if edge:
        ctx.cache["recipe_input", "edge_frame"] = axes
    ctx.cache["recipe_input", "frame_direction"] = direction.unsqueeze(-1)


def triplet_request(spec, cutoff=None):
    options = spec.get("triplets", {})
    kind = options.get("kind", "line_graph")
    return TripletRequest(
        kind, edge_cutoff=cutoff, cutoff=options.get("cutoff"),
        exclude_backtracking=kind != "receiver" and not options.get("backtracking", False),
        include_self=options.get("include_self", False), strict=options.get("strict", False),
        exclude_same_sender=options.get("exclude_same_sender", False),
    )


def triplet_indices(ctx, request):
    """Always gather from the first index and reduce onto the second."""
    left, right = request.prepare(ctx)
    return (right, left) if request.kind == "receiver" else (left, right)


def _check_edge_providers(core):
    from ...layers.xpainn_embedding import XPaiNNEmbeddingLayer

    spec = core.recipe_spec
    original = core.requires.edge_set == "lr"
    for layer in core.pre_sequence:
        if isinstance(layer, XPaiNNEmbeddingLayer):
            if not original or not hasattr(layer, "embedding"):
                raise ValueError("XPaiNNEmbedding requires edge_set lr and explicit edge_irreps")
            if layer.num_rbf != spec["num_rbf"]:
                raise ValueError("XPaiNNEmbedding must match num_rbf")
            if "edge_harmonics" in spec.get("embedding_inputs", {}):
                from .irreps import _layout

                expected = _layout(geometry_ports(spec)["edge_harmonics"])
                if layer.embedding.edge_irreps.simplify() != expected:
                    raise ValueError("XPaiNNEmbedding must match edge_harmonics")
        elif original and "rbf" in layer._output_fields:
            # A small batch can have identical full and short-range edge
            # counts, masking a wrong graph until the next batch.
            if layer._name_mapping.get("Dij_sr") == "Dij_sr":
                raise ValueError("edge_set lr cannot use a short-range RBF on Dij_sr")


def build_stack(core, layers):
    """Bind additional pre-Core expansions in declaration order."""
    if getattr(core, "_direct_inputs", None):
        from ..radial_stack import build_radial_stack

        build_radial_stack(core, layers)
    else:
        core.adopt_radius_stack(layers)
    spec = core.recipe_spec
    if hasattr(core, "charge_channels_dim"):
        from ...layers.electrostatics import WeightedCoulombEnergyLayer, expand_coulomb_weights

        for layer in core.post_sequence:
            if (isinstance(layer, WeightedCoulombEnergyLayer)
                    and layer._name_mapping["charge_channels"] == core._name_mapping["charge_channels"]):
                expand_coulomb_weights(layer.layer_weights, core.charge_channels_dim, torch.zeros(1))
    if isinstance(spec.get("embedding_inputs", {}).get("atom_embedding"), dict):
        _check_embedding_layout(core)
    _check_edge_providers(core)
    if "edge_embedding" in spec.get("embedding_inputs", {}):
        field = core._name_mapping["edge_embedding"]
        for layer in reversed(core.pre_sequence):
            if any(layer._name_mapping[key] == field for key in layer._output_fields):
                if getattr(layer, "dim_edge", core.dim_edge) != core.dim_edge:
                    raise ValueError(f"edge_embedding width must match the declared {core.dim_edge} channels")
                break
    basis = spec.get("triplets", {}).get("basis", {})
    extra = spec.get("radial_inputs", [])
    if not extra and not basis and "edge_views" not in spec:
        return
    # Pair-conditioned and projected embeddings also expose an rbf port.
    # Their extra outputs (e.g. a separate window) retain their names.
    expansions = [m for m in core.pre_sequence if "rbf" in m._output_fields]
    if len(expansions) != 1 + len(extra):
        raise ValueError("expected one primary RBF plus one expansion per radial_inputs entry")
    primary = expansions[0]
    if basis.get("kind") == "zonal":
        zonal = primary
        if "radial" in basis:
            zonal = next(m for m, entry in zip(expansions[1:], extra) if entry["name"] == basis["radial"])
        if not (isinstance(zonal, SphericalBesselBasis) and zonal.max_l == basis["degrees"]
                and zonal.num_rbf == spec["num_rbf"] and zonal.cutoff_sr == spec["cutoff"]):
            slot = basis.get("radial", "primary")
            raise ValueError(f"zonal triplets require a matching {slot} SphericalBesselRBF")
    if (basis.get("kind") != "zonal" or "radial" in basis) and _radial_width(primary) != spec["num_rbf"]:
        raise ValueError("primary RBF width must match num_rbf")
    for m, entry in zip(expansions[1:], extra):
        if _radial_width(m) != entry["width"]:
            raise ValueError(f"radial input {entry['name']} has incompatible width")
        m.reset_field_name(rbf="recipe_" + entry["name"])
    if "edge_views" in spec:
        from ..radial_stack import guard_shared_radial_views

        providers = {"rbf": primary, **{entry["name"]: m for entry, m in zip(extra, expansions[1:])}}
        guard_shared_radial_views(core, (providers[v.get("radial", "rbf")] for v in spec["edge_views"].values()))


def _radial_width(layer):
    return getattr(layer, "degree", getattr(layer, "num_rbf", None))


def _check_embedding_layout(core):
    """Check degree and parity when the last writer advertises its layout."""
    from e3nn import o3
    from ...layers.atom_embedding import BaseAtomEmbedding
    from .irreps import _layout

    expected = _layout(geometry_ports(core.recipe_spec)["atom_embedding"])
    field = core._name_mapping["atom_embedding"]
    for layer in reversed(core.pre_sequence):
        if not any(layer._name_mapping[key] == field for key in layer._output_fields):
            continue
        actual = getattr(layer, "irreps_node_embedding", None)
        if actual is None and isinstance(layer, BaseAtomEmbedding):
            actual = f"{layer.dim_embedding}x0e"
        if actual is not None and o3.Irreps(actual).simplify() != expected:
            raise ValueError(f"atom_embedding layout {actual} does not match declared {expected}")
        break


class Geometry(nn.Module):
    """Publish read-only tensors in this graph's cache. No model-level activation cache."""

    def __init__(self, spec, fixed):
        super().__init__()
        self.request = triplet_request(spec)
        self.reverse = "_reverse" in fixed
        # A named angle view called "triplet" also exports triplet_target.
        # Its rows address the selected graph and must not be overwritten.
        self.triplet_target = (
            "triplet_target" in fixed
            and spec.get("triplets", {}).get("basis", {}).get("kind") == "legendre"
        )
        self.element_types = spec.get("element_types") if "attributes" in fixed else None
        self.bond_direction = "bond_direction" in fixed
        self.bond_length = "bond_length" in fixed
        self.bond_vector = "bond_vector" in fixed
        self.quaternion = spec.get("sphere_backend") == "quaternion"
        self.swap = spec["edge_convention"] == "swap"
        self.radial_degrees = spec["sphere"]["lmax"] + 1 if "edge_radial_features" in fixed else None
        self.total_charge = "total_charge" in fixed
        self.views = Views.from_spec(spec) if "edge_views" in spec else None
        self.bonds = bonds.request(spec) if "bond_graph" in spec else None
        self.angle_radians = "angle_radians" in fixed
        self.local_frame = None
        if "local_frame" in spec and fixed.intersection(("frame_direction", "edge_frame", "node_frame")):
            frame = spec["local_frame"]
            self.local_frame = (frame["center"], frame["eps"], "node_frame" in fixed, "edge_frame" in fixed)
        self.harmonics = None
        if "sphc" in spec and "sh" in fixed:
            from ..basis.angular import RealSphericalHarmonics

            self.harmonics = RealSphericalHarmonics(spec["sphc"]["degrees"])
            self.edge_sign = spec["sphc"]["edge_sign"]
        options = spec.get("triplets", {})
        basis = options["basis"] if "angular" in fixed else {}
        self.degrees = basis.get("degrees")
        self.zonal_radial = basis.get("radial")
        self.legendre = basis.get("kind") == "legendre"
        self.cosine = basis.get("kind") == "gaussian_cosine"
        if self.cosine:
            centers, coeff = alignn_gaussian_terms(-1.0, 1.0, basis["width"])
            self.register_buffer("angle_centers", centers)
            self.register_buffer("angle_coeff", coeff)
        self.radial = spec["num_rbf"]
        self.cutoff = options.get("cutoff", spec["cutoff"])
        self.exponent = options["window_exponent"] if "triplet_window" in fixed else None
        radial_fields = fixed | {view.get("radial", "rbf") for view in spec.get("edge_views", {}).values()}
        if self.zonal_radial:
            radial_fields = radial_fields | {self.zonal_radial}
        self.fields = tuple((r["name"], r["width"]) for r in spec.get("radial_inputs", ()) if r["name"] in radial_fields)
        ports = geometry_ports(spec)
        vector = ports.get("atom_vector_embedding")
        self.vector_dim = vector.coefficients if vector and vector.coefficients else 3
        self.multipoles = spec["multipoles"] if "field_operator" in fixed else None
        self.embeddings = tuple(
            (key, ports[key].width) for key in spec.get("embedding_inputs", {}) if key in fixed
        )
        self.spherical = None
        if basis.get("kind") == "spherical_bessel":
            # Only the pre-Core provider registers the joint basis's buffers.
            object.__setattr__(self, "spherical", SphericalFourierBesselBasis(
                self.degrees, self.radial, spec["cutoff"], basis["exponent"]
            ))

    def forward(self, ctx):
        if self.multipoles is not None:
            from ..nonlocal_.pima import prepare_multipoles

            # One long-range operator shared by all induced responses and energies.
            i, j, vij = (ctx.inputs.get(k) for k in ("idx_i", "idx_j", "vij_lr"))
            if i is None or j is None or vij is None:
                raise ValueError("multipoles requires long-range idx_i, idx_j and vij_lr")
            if self.swap:
                i, j, vij = j, i, -vij
            options = self.multipoles
            rows = ctx.cache.get(("multipole_rows", options["cutoff"]))
            ctx.cache["recipe_input", "field_operator"] = prepare_multipoles(
                i, j, vij, ctx.num_nodes, ctx.rbf.dtype, options["cutoff"],
                options.get("charges", False), options.get("backend", "auto"), options.get("switch_width", 0.0),
                **({"rows": rows} if rows is not None else {}),
            )
        for name, width in self.fields:
            values = ctx.inputs.get("recipe_" + name)
            if values is None or values.shape != (ctx.num_edges, width):
                raise ValueError(f"radial input {name} must have shape (edges, {width})")
            ctx.cache["recipe_input", name] = values
        if self.views is not None:
            self.views.publish(ctx)
        if self.bonds is not None:
            bonds.publish(ctx, self.bonds, self.angle_radians)
        if self.reverse:
            ctx.cache["recipe_input", "_reverse"] = ctx.reverse_edge()
        if self.total_charge:
            from ...layers.electrostatics import resolve_total_charge

            total = resolve_total_charge(ctx.num_nodes, ctx.inputs.get("Q"), ctx.batch, ctx.rbf)
            ctx.cache["recipe_input", "total_charge"] = total.unsqueeze(-1)
        if self.bond_direction:
            from ..ops.self_pairs import unit_direction

            direction = unit_direction(ctx.vec, ctx.dist)
            ctx.cache["recipe_input", "bond_direction"] = direction.unsqueeze(-1)
        if self.bond_length:
            ctx.cache["recipe_input", "bond_length"] = ctx.dist.unsqueeze(-1)
        if self.bond_vector:
            vector = ctx.vec
            if self.quaternion:
                from .focus import frame_inputs

                vector, _ = frame_inputs(ctx, self.swap)
            ctx.cache["recipe_input", "bond_vector"] = vector.unsqueeze(-1)
        if self.element_types is not None:
            ctx.cache["recipe_input", "attributes"] = one_hot(
                ctx.inputs["Za"].reshape(-1).long(), self.element_types, ctx.rbf.dtype
            )
        if self.local_frame is not None:
            _local_frames(ctx, *self.local_frame)
        for key, width in self.embeddings:
            values = ctx.inputs.get(key)
            if key == "graph_state":
                if not torch.is_tensor(values) or values.ndim != 2 or values.shape[1] != width:
                    raise ValueError(f"graph_state must have shape (graphs, {width})")
                batch = ctx.batch if ctx.batch is not None else ctx.receiver.new_zeros(ctx.num_nodes)
                values = values.index_select(0, batch)
            if key == "atom_vector_embedding":
                ctx.cache["recipe_input", key] = initial_angular_features(
                    values, ctx.rbf, ctx.num_nodes, self.vector_dim, width,
                )
                continue
            if key == "edge_radial_features":
                shape = (ctx.num_edges, self.radial_degrees, width // self.radial_degrees)
                if not torch.is_tensor(values) or values.shape != shape:
                    raise ValueError(f"edge_radial_features must have shape {shape}")
                ctx.cache["recipe_input", key] = values.flatten(1)
                continue
            edges = key in ("edge_embedding", "edge_harmonics")
            count = ctx.num_edges if edges else ctx.num_nodes
            if not torch.is_tensor(values) or values.shape != (count, width):
                raise ValueError(f"{key} must have shape ({'edges' if edges else 'atoms'}, {width})")
            ctx.cache["recipe_input", key] = values
        if self.harmonics is not None:
            vector = -ctx.vec if self.edge_sign == -1 else ctx.vec
            ctx.cache["recipe_input", "sh"] = self.harmonics(vector)
        if self.degrees is None and self.exponent is None and not self.triplet_target and not self.cosine:
            return
        incoming, outgoing = triplet_indices(ctx, self.request)
        if self.triplet_target:
            ctx.cache["recipe_input", "triplet_target"] = outgoing
        if self.cosine:
            cosine = line_graph_cosine(ctx.vec, incoming, outgoing)
            ctx.cache["recipe_input", "angular"] = gaussian_expansion(cosine, self.angle_centers, self.angle_coeff)
        elif self.legendre:
            from ...gemnet.basis import y_lm0
            from ..quadruplets import angle_between

            angles = angle_between(ctx.vec[outgoing], ctx.vec[incoming])
            ctx.cache["recipe_input", "angular"] = y_lm0(angles, self.degrees)
        elif self.spherical is not None:
            angles = triplet_angles(ctx.vec, incoming, outgoing)
            ctx.cache["recipe_input", "angular"] = self.spherical(
                ctx.dist, angles, incoming, radial=ctx.inputs["triplet_rbf"]
            )
        elif self.degrees is not None:
            angles = bond_angle(ctx.vec, outgoing, incoming)
            ctx.cache["recipe_input", "angular"] = joint_zonal_basis(
                ctx.cache["recipe_input", self.zonal_radial] if self.zonal_radial else ctx.rbf,
                angles, incoming, self.degrees, self.radial
            )
        if self.exponent is not None:
            w = polynomial_envelope(ctx.dist, self.cutoff, self.exponent)
            ctx.cache["recipe_input", "triplet_window"] = (w[outgoing] * w[incoming]).unsqueeze(-1)
