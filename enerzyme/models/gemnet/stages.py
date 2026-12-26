"""GemNet Core — directional message passing with triplets and dihedrals.

Gasteiger, Becker, and Günnemann, NeurIPS 2021. ``triplets_only=True`` is
GemNet-T (angles at the receiver). ``triplets_only=False`` is GemNet-Q
(those triplets plus dihedral quadruplets). The reference repository is
Hippocratic-licensed and is not imported; this module is an original
implementation of the published block structure.

The Core owns edge states, angular functions, and the interaction
stack. Species embeddings and all radial Bessel factors are pre-core layers
(``RandomAtomEmbedding``, ``BesselRBF`` with ``flavor: gemnet``). Each block
emits an atom latent for :class:`~enerzyme.models.layers.readout.HierachicalReadout`;
the bias-free linear map from that latent to energy stays outside the Core.
Forces of the conservative model are ``Fa = -∇E``.
"""

from __future__ import annotations

from ..mp.backend_precision import full_precision_matmul
from ..mp.block import BlockState
from ..mp.core import Embed
from ..mp.message.triplet_graph import check_gemnet_edges

from typing import List

import torch
from torch.nn import Module
from torch.utils.checkpoint import checkpoint

from ..layers import BaseAtomEmbedding, BaseRBF
from .layers import pack_triplet_angles
from .basis import joint_zonal, md_y_lm0, real_spherical_harmonics, y_lm0
from ..mp.nn.md_kernels import md_cuda_enabled
from ..mp.quadruplets import angle_between


def _use_md_batched_sums(module, tensor):
    # The explicit angular-message products accumulate in their input dtype.
    # A bmm under autocast or TF32 would change that precision on newer GPUs.
    return (not module.training and not torch.compiler.is_compiling() and md_cuda_enabled(tensor)
            and (tensor.dtype != torch.float32 or full_precision_matmul()))


def _triplet_angles(vec, edge, other, order, angular_basis):
    return angular_basis(angle_between(vec[edge], vec[other]), order)


class GemNetEmbed(Embed):
    def __init__(
        self,
        triplets_only,
        num_rbf,
        emb_cutoff,
        int_cutoff,
        num_spherical,
        edge_emb,
        triplet_radial,
        mlp_rbf3,
        mlp_cbf3,
        mlp_rbf_h,
        mlp_rbf_out,
        quad_cbf_radial,
        quad_sbf_radial,
        mlp_rbf4,
        mlp_cbf4,
        mlp_sbf4,
        quad_message_width=32,
    ):
        super().__init__()
        self.triplets_only = triplets_only
        self.num_rbf = num_rbf
        self.emb_cutoff = emb_cutoff
        self.int_cutoff = int_cutoff
        self.num_spherical = num_spherical
        self.edge_emb = edge_emb
        # The pre-stack owns the tables. Preserve the public table handles
        # without registering duplicate buffers or optimizer paths.
        object.__setattr__(self, "triplet_radial", triplet_radial)
        self.mlp_rbf3 = mlp_rbf3
        self.mlp_cbf3 = mlp_cbf3
        self.mlp_rbf_h = mlp_rbf_h
        self.mlp_rbf_out = mlp_rbf_out
        object.__setattr__(self, "quad_cbf_radial", quad_cbf_radial)
        object.__setattr__(self, "quad_sbf_radial", quad_sbf_radial)
        self.mlp_rbf4 = mlp_rbf4
        self.mlp_cbf4 = mlp_cbf4
        self.mlp_sbf4 = mlp_sbf4
        self.quad_message_width = quad_message_width

    def _quad_basis(self, embedding, interaction, rbf_emb, central_radial, sbf_radial):
        assert self.quad_cbf_radial is not None
        assert self.quad_sbf_radial is not None
        assert self.mlp_rbf4 is not None
        assert self.mlp_cbf4 is not None
        assert self.mlp_sbf4 is not None
        if (_use_md_batched_sums(self, rbf_emb) and embedding.num_edges and interaction.num_edges
                and interaction.num_edges * (embedding.num_edges / embedding.num_nodes) ** 2 > 1000000):
            from .quad_tiles import QuadrupletTiles
            tiles = QuadrupletTiles(embedding, interaction, central_radial, self.mlp_cbf4, self.num_spherical,
                                    getattr(self, "quad_message_width", 32))
            radial_w = self.mlp_sbf4(sbf_radial)
            return {"rbf4": self.mlp_rbf4(rbf_emb), "radial_w4": radial_w[tiles.edge_order], "quad_tiles": tiles}
        quads = embedding.quadruplets(interaction)
        if quads.edge_ca.numel() == 0:
            cbf = rbf_emb.new_empty(0, self.mlp_cbf4.linear.out_features)
            angular = rbf_emb.new_empty(0, self.quad_sbf_radial.angular_dim)
        else:
            radial_ab = central_radial[quads.int_local]
            joint = joint_zonal(radial_ab, y_lm0(quads.angle_abd, self.num_spherical))
            cbf = self.mlp_cbf4(joint)
            angular = real_spherical_harmonics(quads.angle_cab, quads.dihedral, self.num_spherical)
        return {
            "rbf4": self.mlp_rbf4(rbf_emb),
            "cbf4": cbf,
            "radial_w4": self.mlp_sbf4(sbf_radial),
            "angular4": angular,
            "edge_db": quads.edge_db,
            "edge_ca": quads.edge_ca,
        }

    def forward(self, inputs, ctx):
        check_gemnet_edges(ctx, self.num_rbf)
        embedding = ctx.within(self.emb_cutoff)
        idx_i, idx_j = embedding.receiver, embedding.sender
        rbf_emb = embedding.rbf
        swap = embedding.reverse_edge()
        edge, other = embedding.triplets("receiver", exclude_same_sender=True)
        # CUDA autograd can replay this checkpoint on a different thread.
        # Choose the recurrence here so both passes save the same intermediates.
        use_md_bmm = _use_md_batched_sums(self, embedding.vec)
        angle_inputs = (embedding.vec, edge, other, self.num_spherical, md_y_lm0 if use_md_bmm else y_lm0)
        if use_md_bmm and edge.numel() >= 2**21:
            angular3 = checkpoint(_triplet_angles, *angle_inputs, use_reentrant=False, preserve_rng_state=False)
        else:
            angular3 = _triplet_angles(*angle_inputs)
        radial_w3 = self.mlp_cbf3(inputs["triplet_rbf"])
        rbf3 = self.mlp_rbf3(rbf_emb)
        rbf_h = self.mlp_rbf_h(rbf_emb)
        rbf_out = self.mlp_rbf_out(rbf_emb)

        h = inputs["atom_embedding"]
        m = self.edge_emb(h, rbf_emb, idx_i, idx_j)
        quad = {}
        if not self.triplets_only:
            quad = self._quad_basis(embedding, ctx.within(self.int_cutoff), rbf_emb,
                                    inputs["central_rbf"], inputs["spherical_rbf"])
        if use_md_bmm and edge.numel() >= 32768:
            quad["packed_triplets"] = pack_triplet_angles(angular3, edge, other, idx_i, embedding.csr())
        args = (rbf3, rbf_h, radial_w3, angular3, edge, other, swap, idx_i, idx_j)
        ctx.cache["gemnet_interaction"] = args, quad
        ctx.cache["gemnet_readout"] = rbf_out, idx_i
        return BlockState(scalar=h, edge=m)


def radial_inputs(core):
    from ..layers.rbf import SubgraphRadialLayer
    from ..mp.radial_stack import register_radial_inputs

    providers, legacy = {}, {}
    for field, attr in (("triplet_rbf", "triplet_radial"), ("central_rbf", "quad_cbf_radial"),
                        ("spherical_rbf", "quad_sbf_radial")):
        basis = getattr(core.embed, attr)
        if basis is not None:
            providers[field] = SubgraphRadialLayer(
                basis, field, checkpoint_size=65536 if field == "central_rbf" else None
            )
            legacy.update({f"embed.{attr}.{key}": (field, "basis." + key) for key in basis.state_dict()})
    return register_radial_inputs(core, None, legacy, **providers)


def build_stack(core, built_layers: List[Module]) -> None:
    from ..mp.radial_stack import build_radial_stack

    build_radial_stack(core, built_layers, allow_larger_cutoff=True)
    if core.output_mode == "last":
        from ..layers.readout import HierachicalNSEReadout, HierachicalReadout

        hierarchical = any(
            isinstance(layer, (HierachicalReadout, HierachicalNSEReadout)) for layer in built_layers
        )
        if hierarchical:
            raise ValueError(
                "GemNet output_mode='last' returns atom_feature of shape (N, F) "
                "for SimpleReadout. HierachicalReadout reads "
                "(N, F, num_blocks+1). Use output_mode='feature'."
            )
    for layer in built_layers:
        if isinstance(layer, BaseAtomEmbedding):
            core.atom_embedding = layer
        elif isinstance(layer, BaseRBF):
            flavor = getattr(layer, "flavor", None)
            if flavor != "gemnet":
                raise ValueError("GemNetCore requires BesselRBF with flavor 'gemnet', " f"found {flavor!r}")
            basis_cutoff = float(getattr(layer, "basis_cutoff", layer.cutoff_sr))
            if abs(basis_cutoff - core.emb_cutoff) > 1e-4:
                raise ValueError(
                    "BesselRBF basis_cutoff "
                    f"({basis_cutoff}) must equal GemNet emb_cutoff "
                    f"({core.emb_cutoff}). Set basis_cutoff when the "
                    "neighbor list is longer than the embedding cutoff."
                )
            core.radial_basis_function = layer
