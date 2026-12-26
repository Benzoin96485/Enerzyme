"""GemNet-OC Core — interaction hierarchy on the GemNet message stack.

Gasteiger, Shuaibi, Sriram, Günnemann, Ulissi, Zitnick, and Das, TMLR 2022.
The Core owns the capped graphs and the interaction blocks. The species
embedding and the Gaussian radial basis stay outside
(``GaussianRBF`` with ``flavor: gemnet-oc``). Each block emits an atom
latent for :class:`~enerzyme.models.layers.readout.HierachicalReadout`.
Forces of this stack are ``Fa = -∇E``.

The published OC20 model predicts forces directly from edge states and
restricts quadruplets with atom tags. Neither choice is part of this Core.
fairchem checkpoints do not load.
"""

from __future__ import annotations

from ..mp.block import BlockState
from ..mp.core import Embed
from ..mp.message.triplet_graph import check_gemnet_edges

from dataclasses import dataclass
from typing import List, NamedTuple

import torch
from torch import Tensor
from torch.nn import Module

from ..layers import BaseAtomEmbedding
from ..layers.geometry import RangeSeparationLayer
from ..layers.rbf import GaussianRBFLayer
from .basis import legendre_outer, y_lm0
from ..mp.graph import GraphContext
from ..mp.quadruplets import dihedral_geometry, quadruplet_indices
from .geometry import (
    canonical_edge_indices,
    mixed_graph_triplets,
    mixed_triplet_indices,
    symmetrize_edges,
)
from .layers import BasisDownProjection
from .oc_tiles import IncomingEdges, OCQuadruplets, OCTriplets, _recompute
from .stages import _use_md_batched_sums
from ..mp.nn.md_kernels import md_cuda_enabled


def _cutoff(name: str, value: float) -> float:
    if float(value) <= 0:
        raise ValueError(f"{name} must be positive, got {value}")
    return float(value)


class OCIndices(NamedTuple):
    capped: Tensor
    canonical: Tensor | None
    atom_edge: Tensor | None
    atom_atom: Tensor | None
    quad_edges: Tensor | None
    triplets: tuple | None
    atom_to_edge: tuple | None
    edge_to_atom: tuple | None
    quadruplets: tuple | None
    reverse: Tensor | None = None


def _main_graph(capped, canonical, reverse=None):
    if reverse is not None:
        return capped, reverse

    def build():
        i, j, d, v, swap = symmetrize_edges(
            capped.receiver, capped.sender, capped.dist, capped.vec, canonical)
        return GraphContext(i, j, capped.num_nodes, vec=v, dist=d), swap

    return capped.cached("gemnet_oc_main", build)


def _tile_indices(main):
    return (not torch.compiler.is_compiling() and main.num_edges >= 512
            and md_cuda_enabled(main.dist))


def _geometry_view(ctx):
    # OC computes role-specific radial bases at different cutoffs. Gathering
    # the root radial tensor can otherwise copy gigabytes for atom-atom edges.
    # Keep the same graph identity but a fresh cache and no radial fields.
    # Dynamo on older PyTorch cannot inline dataclasses.replace.
    return ctx.cached("gemnet_oc_geometry", lambda: GraphContext(
        ctx.receiver, ctx.sender, ctx.num_nodes, vec=ctx.vec, dist=ctx.dist,
        batch=ctx.batch, inputs=ctx.inputs, key=ctx.key, _origin=ctx._origin,
    ))


@dataclass(frozen=True)
class GemNetOCGraphRequest:
    """Neighbor caps, periodic image matches and integer interaction tables."""

    main: tuple
    atom_edge: tuple | None
    atom_atom: tuple | None
    quadruplet: tuple | None
    use_a2e: bool
    use_e2a: bool
    symmetric_neighbors: bool = False

    @property
    def force_cache_key(self):
        return ("gemnet_oc_indices", self.main, self.atom_edge, self.atom_atom, self.quadruplet,
                self.use_a2e, self.use_e2a, self.symmetric_neighbors)

    def prepare(self, ctx):
        return ctx.cached(self.force_cache_key, lambda: self._indices(ctx))

    def neighbor_view(self, ctx, kind, indices):
        """Reuse a role's neighbor list when its cutoff and cap agree."""
        return ctx.subset(indices, key=("gemnet_oc", kind, getattr(self, kind), self.symmetric_neighbors))

    def _indices(self, ctx, explicit=False):
        num_nodes = ctx.num_nodes
        if torch.compiler.is_compiling():
            torch._assert_async(((ctx.receiver >= 0) & (ctx.receiver < num_nodes)
                                 & (ctx.sender >= 0) & (ctx.sender < num_nodes)).all(),
                                "edge index is outside atom_embedding")
        elif ctx.receiver.numel() and (
            int(ctx.receiver.min()) < 0
            or int(ctx.sender.min()) < 0
            or int(ctx.receiver.max()) >= num_nodes
            or int(ctx.sender.max()) >= num_nodes
        ):
            raise ValueError("edge index is outside atom_embedding")

        # PreparedTopology builds an indices-only graph (no RBF input) for
        # compiled forces. It must receive complete tables even in an MD scope.
        defer = not explicit and ctx.rbf is not None and _tile_indices(ctx)
        if ctx.rbf is not None:
            ctx = _geometry_view(ctx)
        if self.symmetric_neighbors:
            capped_ids, reverse = ctx.closest_with_reverse(*self.main)
        else:
            capped_ids, reverse = ctx.closest_indices(*self.main), None
        capped = self.neighbor_view(ctx, "main", capped_ids)
        canonical = (None if self.symmetric_neighbors
                     else canonical_edge_indices(capped.receiver, capped.sender, capped.vec))
        main, _ = _main_graph(capped, canonical, reverse)
        mode = "include_ties" if self.symmetric_neighbors else "strict"
        atom_edge = ctx.closest_indices(*self.atom_edge, mode=mode) if self.atom_edge else None
        atom_atom = ctx.closest_indices(*self.atom_atom, mode=mode) if self.atom_atom else None
        quad_edges = ctx.closest_indices(*self.quadruplet, mode=mode) if self.quadruplet else None
        # An MD receiver tile enumerates its own image-qualified neighbors.
        # The compiled force and ordinary training paths use explicit tables.
        if defer and _tile_indices(main):
            return OCIndices(capped_ids, canonical, atom_edge, atom_atom, quad_edges, None, None, None, None, reverse)
        ae = self.neighbor_view(ctx, "atom_edge", atom_edge) if atom_edge is not None else None
        return OCIndices(
            capped_ids, canonical, atom_edge, atom_atom, quad_edges,
            mixed_triplet_indices(main, main),
            mixed_triplet_indices(main, ae) if self.use_a2e else None,
            mixed_triplet_indices(ae, main) if self.use_e2a else None,
            quadruplet_indices(main, self.neighbor_view(ctx, "quadruplet", quad_edges), images=True)
            if quad_edges is not None else None,
            reverse,
        )


class GemNetOCEmbed(Embed):
    def __init__(
        self,
        quad_interaction,
        atom_edge_interaction,
        edge_atom_interaction,
        atom_interaction,
        dim_embedding,
        num_rbf,
        cutoff,
        cutoff_qint,
        cutoff_aeaint,
        cutoff_aint,
        max_neighbors,
        max_neighbors_qint,
        max_neighbors_aeaint,
        max_neighbors_aint,
        num_spherical,
        emb_size_cbf,
        edge_emb,
        mlp_rbf_tint,
        mlp_rbf_h,
        mlp_rbf_out,
        mlp_cbf_tint,
        mlp_rbf_qint,
        mlp_cbf_qint,
        mlp_sbf_qint,
        mlp_rbf_aeint,
        mlp_cbf_aeint,
        mlp_rbf_eaint,
        mlp_cbf_eaint,
        mlp_rbf_aint,
        symmetric_neighbors=False,
    ):
        super().__init__()
        self.quad_interaction = quad_interaction
        self.atom_edge_interaction = atom_edge_interaction
        self.edge_atom_interaction = edge_atom_interaction
        self.atom_interaction = atom_interaction
        self.dim_embedding = dim_embedding
        self.num_rbf = num_rbf
        self.cutoff = cutoff
        self.cutoff_qint = cutoff_qint
        self.cutoff_aeaint = cutoff_aeaint
        self.cutoff_aint = cutoff_aint
        self.max_neighbors = max_neighbors
        self.max_neighbors_qint = max_neighbors_qint
        self.max_neighbors_aeaint = max_neighbors_aeaint
        self.max_neighbors_aint = max_neighbors_aint
        self.graph_request = GemNetOCGraphRequest(
            (cutoff, max_neighbors),
            (cutoff_aeaint, max_neighbors_aeaint) if atom_edge_interaction or edge_atom_interaction else None,
            (cutoff_aint, max_neighbors_aint) if atom_interaction else None,
            (cutoff_qint, max_neighbors_qint) if quad_interaction else None,
            atom_edge_interaction, edge_atom_interaction, symmetric_neighbors,
        )
        self.num_spherical = num_spherical
        self.emb_size_cbf = emb_size_cbf
        self.radial_basis = None
        self.precomputed_cutoff = None
        self.edge_emb = edge_emb
        self.mlp_rbf_tint = mlp_rbf_tint
        self.mlp_rbf_h = mlp_rbf_h
        self.mlp_rbf_out = mlp_rbf_out
        self.mlp_cbf_tint = mlp_cbf_tint
        self.mlp_rbf_qint = mlp_rbf_qint
        self.mlp_cbf_qint = mlp_cbf_qint
        self.mlp_sbf_qint = mlp_sbf_qint
        self.mlp_rbf_aeint = mlp_rbf_aeint
        self.mlp_cbf_aeint = mlp_cbf_aeint
        self.mlp_rbf_eaint = mlp_rbf_eaint
        self.mlp_cbf_eaint = mlp_cbf_eaint
        self.mlp_rbf_aint = mlp_rbf_aint

    def _basis(self, distance: Tensor, cutoff: float) -> Tensor:
        radial = self.radial_basis
        if radial is None:
            raise RuntimeError("GemNetOCCore.build has not adopted a gemnet-oc GaussianRBF")
        return radial.expansion(distance, cutoff)

    def _down(self, layer: BasisDownProjection, raw: Tensor) -> Tensor:
        n_angular = int(layer.weight.shape[0])
        return layer(raw.unsqueeze(1).expand(-1, n_angular, -1).contiguous())

    def _md_down(self, layer, raw):
        from .layers import project_shared_basis

        degree, _, channels = layer.weight.shape
        return project_shared_basis(layer, raw).view(raw.shape[0], channels, degree)

    def _view_basis(self, graph, cutoff, root_basis, rows):
        # A shorter cutoff changes both the scaled Gaussian and its envelope.
        # Only rows from the identical expansion can be shared.
        if self.precomputed_cutoff == cutoff and root_basis is not None:
            return root_basis.index_select(0, rows)
        return self._basis(graph.dist, cutoff)

    def _quadruplet_basis(self, main, interaction, rbf_main, indices, root_basis, rows) -> dict:
        assert self.mlp_rbf_qint is not None
        assert self.mlp_cbf_qint is not None
        assert self.mlp_sbf_qint is not None
        n_sph = self.num_spherical * self.num_spherical
        radial_w4 = self._down(self.mlp_sbf_qint, rbf_main)
        rbf_q = self.mlp_rbf_qint(rbf_main)
        quads = dihedral_geometry(main, interaction, indices)
        if quads.edge_ca.numel() == 0:
            cbf_q = rbf_main.new_zeros(0, self.emb_size_cbf)
            angular4 = rbf_main.new_zeros(0, n_sph)
        else:
            # Each bridge can support many dihedrals. Project its radial
            # filter once before gathering the participating outer pairs.
            central = self._down(self.mlp_cbf_qint, self._view_basis(interaction, self.cutoff_qint, root_basis, rows))
            angular = y_lm0(quads.angle_abd, self.num_spherical)
            cbf_q = (central[quads.int_local] * angular.unsqueeze(1)).sum(dim=-1)
            angular4 = legendre_outer(quads.angle_cab, quads.dihedral, self.num_spherical)
        return {
            "rbf_q": rbf_q,
            "cbf_q": cbf_q,
            "radial_w4": radial_w4,
            "angular4": angular4,
            "edge_db": quads.edge_db,
            "edge_ca": quads.edge_ca,
        }

    def _tile_modules(self, blocks):
        # The Gaussian belongs to pre_sequence in assembled models, while
        # standalone Cores can attach it to the embed stage.
        for name, module in self.named_modules():
            if not name.startswith("radial_basis"):
                yield module
        yield from blocks.modules()

    def prepare_interactions(self, ctx, blocks):
        if not _tile_indices(ctx) or not _use_md_batched_sums(self, ctx.dist):
            return
        from torch.nn.modules import module as hooks
        if (hooks._global_forward_hooks or hooks._global_forward_pre_hooks
                or hooks._global_backward_hooks or hooks._global_backward_pre_hooks):
            return
        modules = list(self._tile_modules(blocks))
        if tuple(map(type, modules)) != getattr(self, "_md_module_types", ()):
            return
        radial = self.radial_basis
        if type(radial) is not GaussianRBFLayer or "expansion" in vars(radial):
            return
        ctx.cache["gemnet_oc_tiles"] = all(
            not (m.training or m._forward_hooks or m._forward_pre_hooks or m._backward_hooks
                 or m._backward_pre_hooks or "forward" in vars(m) or m._compiled_call_impl is not None)
            for m in (*modules, radial)
        )

    def _atom_radial(self, dist):
        return self.mlp_rbf_aint(self._basis(dist, self.cutoff_aint))

    def forward(self, inputs, ctx):
        check_gemnet_edges(ctx, self.num_rbf)
        if inputs["atom_embedding"].ndim != 2 or inputs["atom_embedding"].shape[-1] != self.dim_embedding:
            raise ValueError(
                "atom_embedding must be "
                f"(N, {self.dim_embedding}), got {tuple(inputs["atom_embedding"].shape)}"
            )
        request = self.graph_request
        indices = request.prepare(ctx)
        tiled = indices.triplets is None and ctx.cache.get("gemnet_oc_tiles", False)
        if indices.triplets is None and not tiled:
            indices = request._indices(ctx, explicit=True)
        geometry = _geometry_view(ctx)
        root_basis = None if tiled else ctx.rbf
        capped = request.neighbor_view(geometry, "main", indices.capped)
        main, swap = _main_graph(capped, indices.canonical, indices.reverse)
        main_i, main_j, main_d = main.receiver, main.sender, main.dist
        if self.atom_edge_interaction or self.edge_atom_interaction:
            ae = request.neighbor_view(geometry, "atom_edge", indices.atom_edge)
        if self.atom_interaction:
            a2a = request.neighbor_view(geometry, "atom_atom", indices.atom_atom)

        if self.precomputed_cutoff == self.cutoff and root_basis is not None:
            # Compose integer selections before touching the wide radial rows.
            rows = indices.capped
            if indices.canonical is not None:
                rows = rows[indices.canonical]
                rows = torch.cat((rows, rows))
            rbf_main = root_basis.index_select(0, rows)
        else:
            rbf_main = self._basis(main_d, self.cutoff)
        rbf_e2e = self.mlp_rbf_tint(rbf_main)
        rbf_h = self.mlp_rbf_h(rbf_main)
        rbf_out = self.mlp_rbf_out(rbf_main)
        down = self._md_down if tiled else self._down
        radial_w3 = down(self.mlp_cbf_tint, rbf_main)
        extra = {}
        if tiled:
            main_edges = IncomingEdges(main)
            empty = main_i.new_empty(0)
            angular3 = rbf_main.new_empty(0)
            edge3 = other3 = empty
            extra["oc_triplets"] = OCTriplets(main_edges, main_edges, self.num_spherical)
            if self.atom_edge_interaction or self.edge_atom_interaction:
                aux_edges = IncomingEdges(ae)
        else:
            trips = mixed_graph_triplets(main, main, indices.triplets)
            angular3 = y_lm0(trips.angle, self.num_spherical)
            edge3, other3 = trips.idx_edge, trips.idx_other

        if self.quad_interaction:
            interaction = request.neighbor_view(geometry, "quadruplet", indices.quad_edges)
            if tiled:
                central = down(self.mlp_cbf_qint, self._basis(interaction.dist, self.cutoff_qint))
                extra.update(rbf_q=self.mlp_rbf_qint(rbf_main),
                             radial_w4=down(self.mlp_sbf_qint, rbf_main[main_edges.edges]),
                             quad_tiles=OCQuadruplets(main_edges, IncomingEdges(interaction), central,
                                                     self.num_spherical))
            else:
                extra.update(self._quadruplet_basis(
                    main, interaction, rbf_main, indices.quadruplets, root_basis, indices.quad_edges,
                ))
        if self.atom_edge_interaction:
            raw_ae = self._view_basis(ae, self.cutoff_aeaint, root_basis, indices.atom_edge)
            if tiled:
                extra.update(a2e_tiles=OCTriplets(main_edges, aux_edges, self.num_spherical),
                             angular_a2e=angular3, a2e_other=empty, a2e_edge=empty)
            else:
                a2e = mixed_graph_triplets(main, ae, indices.atom_to_edge)
                extra["angular_a2e"] = y_lm0(a2e.angle, self.num_spherical)
                extra["a2e_other"] = a2e.idx_other
                extra["a2e_edge"] = a2e.idx_edge
            extra["rbf_a2e"] = self.mlp_rbf_aeint(raw_ae)
            extra["radial_a2e"] = down(self.mlp_cbf_aeint, rbf_main)
            extra["a2e_sender"] = ae.sender
        if self.edge_atom_interaction:
            if not self.atom_edge_interaction:
                raw_ae = self._view_basis(ae, self.cutoff_aeaint, root_basis, indices.atom_edge)
            if tiled:
                extra.update(e2a_tiles=OCTriplets(aux_edges, main_edges, self.num_spherical),
                             angular_e2a=angular3, e2a_other=empty, e2a_edge=empty)
            else:
                e2a = mixed_graph_triplets(ae, main, indices.edge_to_atom)
                extra["angular_e2a"] = y_lm0(e2a.angle, self.num_spherical)
                extra["e2a_other"] = e2a.idx_other
                extra["e2a_edge"] = e2a.idx_edge
            extra["rbf_e2a"] = self.mlp_rbf_eaint(rbf_main)
            extra["radial_e2a"] = down(self.mlp_cbf_eaint, raw_ae)
            extra["e2a_receiver"] = ae.receiver
        if self.atom_interaction:
            if tiled:
                extra["a2a_tiles"] = IncomingEdges(a2a)
                radial = torch.cat([_recompute(self._atom_radial, part) for part in a2a.dist.split(32768)])
            else:
                radial = self.mlp_rbf_aint(self._view_basis(a2a, self.cutoff_aint, root_basis, indices.atom_atom))
            extra["rbf_a2a"] = radial
            extra["a2a_i"] = a2a.receiver
            extra["a2a_j"] = a2a.sender

        h = inputs["atom_embedding"]
        m = self.edge_emb(h, rbf_main, main_i, main_j)
        args = (rbf_e2e, rbf_h, radial_w3, angular3, edge3, other3, swap, main_i, main_j)
        ctx.cache["gemnet_interaction"] = args, extra
        ctx.cache["gemnet_readout"] = rbf_out, main_i
        return BlockState(scalar=h, edge=m)


def build_stack(core, built_layers: List[Module]) -> None:
    core.adopt_radius_stack(built_layers)
    if core.output_mode == "last":
        from ..layers.readout import HierachicalNSEReadout, HierachicalReadout

        hierarchical = any(
            isinstance(layer, (HierachicalReadout, HierachicalNSEReadout)) for layer in built_layers
        )
        if hierarchical:
            raise ValueError(
                "GemNet-OC output_mode='last' returns atom_feature of shape "
                "(N, F) for SimpleReadout. HierachicalReadout reads "
                "(N, F, num_blocks+1). Use output_mode='feature'."
            )
    found_atom = False
    gaussians: List[GaussianRBFLayer] = []
    for layer in built_layers:
        if isinstance(layer, BaseAtomEmbedding):
            if int(layer.dim_embedding) != core.dim_embedding:
                raise ValueError(
                    "Atom embedding width "
                    f"({layer.dim_embedding}) must equal dim_embedding "
                    f"({core.dim_embedding})"
                )
            found_atom = True
        elif isinstance(layer, RangeSeparationLayer):
            if abs(float(layer.cutoff_sr) - core.cutoff_sr) > 1e-4:
                raise ValueError(
                    "RangeSeparation cutoff_sr "
                    f"({layer.cutoff_sr}) must equal GemNet-OC cutoff_sr "
                    f"({core.cutoff_sr})"
                )
        elif isinstance(layer, GaussianRBFLayer) and getattr(layer, "flavor", None) == "gemnet-oc":
            gaussians.append(layer)
    if not found_atom:
        raise ValueError("GemNetOCCore requires an atom embedding before the Core")
    if len(gaussians) != 1:
        raise ValueError(
            "GemNetOCCore requires exactly one GaussianRBF with flavor "
            f"'gemnet-oc', found {len(gaussians)}"
        )
    radial = gaussians[0]
    if int(radial.num_rbf) != core.num_rbf:
        raise ValueError(f"GaussianRBF num_rbf ({radial.num_rbf}) must equal num_rbf " f"({core.num_rbf})")
    if abs(float(radial.cutoff_sr) - core.cutoff_sr) > 1e-4:
        raise ValueError(
            "GaussianRBF cutoff_sr "
            f"({radial.cutoff_sr}) must equal GemNet-OC cutoff_sr "
            f"({core.cutoff_sr}). Shorter interaction cutoffs reuse this "
            "expansion."
        )
    if int(getattr(radial, "envelope_exponent", -1)) != core.envelope_exponent:
        raise ValueError(
            "GaussianRBF envelope_exponent "
            f"({getattr(radial, 'envelope_exponent', None)}) must equal "
            f"the Core envelope_exponent ({core.envelope_exponent})"
        )
    if radial.apply_cutoff_fn:
        raise ValueError("GaussianRBF flavor 'gemnet-oc' must set apply_cutoff_fn: false")
    # The layer already lives in pre_sequence. A second registration would
    # parent it twice.
    object.__setattr__(core.embed, "radial_basis", radial)
    from ..mp.radial_stack import guard_shared_radial_views, producer

    if producer(core.pre_sequence, core._name_mapping["rbf"]) is radial:
        core.embed.precomputed_cutoff = radial.cutoff_sr
        request = core.embed.graph_request
        views = (request.main, request.atom_edge, request.atom_atom, request.quadruplet)
        guard_shared_radial_views(core, (radial for view in views if view and view[0] == radial.cutoff_sr))
