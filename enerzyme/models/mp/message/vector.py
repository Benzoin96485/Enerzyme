"""Common operations for Cartesian-vector message-passing presets."""

from dataclasses import dataclass

import torch
from torch import nn

from ...layers.atom_embedding import RandomAtomEmbedding
from ..basis.angular import angular_dim, polynomial_spherical_harmonics
from ..ops.self_pairs import SelfPairInput, insert_missing_self_pairs, unit_direction
from ..basis.envelope import cosine_transition
from ..nn.guards import can_inline
from ..nn.radial_projection import projection_key
from .vector_tiles import vector_tiles
from ..block import Block, BlockState, FnBlock
from ..core import Embed, initial_angular_features
from ..head import Head


def vector_metadata(width):
    return dict(dim_embedding=width, dim_feature_out=width, feature_irreps=f"{width}x0e",
                vector_feature_layout="cartesian_n3f")


class ScalarNormBlock(Block):
    """Normalize the scalar stream while passing the equivariant features through."""

    def __init__(self, norm):
        super().__init__()
        self.norm = norm

    def forward(self, state, ctx):
        return state.with_scalar(self.norm(state.scalar))


@dataclass(frozen=True)
class _NonselfRows:
    # Dynamo 2.5 cannot infer boolean indexing shapes inside a coordinate VJP.
    defer = True
    force_cache_key = "nonself_rows"
    before_vjp = True

    @staticmethod
    def training_mask(ctx):
        return ctx.receiver != ctx.sender

    def prepare(self, ctx):
        return torch.where(self.training_mask(ctx))[0]


def build_attention_stack(core, built_layers):
    core.adopt_radius_stack(built_layers)
    embed = core.embed
    from ...et.interaction import ETNeighborEmbedding
    rows = (_NonselfRows(),) if type(embed.neighborhood) is ETNeighborEmbedding else ()
    embed._vjp_rows = rows + tuple(r for b in core.blocks for r in getattr(b, "_vjp_rows", ()))
    radial = None
    for layer in built_layers:
        if layer is core:
            break
        fields = getattr(layer, "_output_fields", ())
        if "rbf" in fields and callable(getattr(layer, "get_rbf", None)):
            radial = layer
        if isinstance(layer, RandomAtomEmbedding):
            if int(layer.dim_embedding) != embed.dim_embedding:
                raise ValueError(
                    "RandomAtomEmbedding width "
                    f"({layer.dim_embedding}) != dim_embedding ({embed.dim_embedding})"
                )
            if int(layer.max_Za) != embed.max_Za:
                raise ValueError(
                    f"RandomAtomEmbedding max_Za ({layer.max_Za}) != "
                    f"Core max_Za ({embed.max_Za})"
                )
    if radial is not None:
        radial_cutoff = getattr(radial, "cutoff_sr", None)
        if (
            radial_cutoff is not None
            and abs(float(radial_cutoff) - embed.cutoff_sr) > 1e-5
        ):
            raise ValueError(
                f"radial cutoff_sr ({radial_cutoff}) != Core cutoff_sr ({embed.cutoff_sr})"
            )
        radial_width = getattr(radial, "num_rbf", None)
        if radial_width is not None and int(radial_width) != embed.num_rbf:
            raise ValueError(
                f"radial num_rbf ({radial_width}) != Core num_rbf ({embed.num_rbf})"
            )
    embed._radial_holder = [] if radial is None else [radial]
    if embed.include_self or core.architecture != "visnet_lsrm":
        embed.bind_self_pairs(core.pre_sequence)


class VectorAttentionEmbed(SelfPairInput, Embed):
    """Initialize scalar, angular and optional edge states on a graph with self pairs."""

    input_fields = ("atom_embedding", "Za", "idx_added_self_sr")

    def __init__(self, width, num_rbf, max_Za, cutoff, include_self, lmax,
                 neighborhood=None, edge_embedding=None):
        super().__init__()
        self.dim_embedding = width
        self.num_rbf = num_rbf
        self.max_Za = max_Za
        self.cutoff_sr = cutoff
        self._self_pair_layer = []
        self.include_self = include_self
        self.lmax = lmax
        self.angular_dim = angular_dim(lmax)
        self.neighborhood = neighborhood
        self.edge_embedding = edge_embedding
        self._radial_holder = []

    def radial_projections(self):
        """Share the input basis only when no additional self pairs are needed."""
        from ...et.interaction import ETNeighborEmbedding
        from ...visnet.interaction import EdgeEmbedding

        if type(self) is not VectorAttentionEmbed or (self.include_self and not self._self_pair_layer):
            return ()
        if type(self.neighborhood) is not ETNeighborEmbedding:
            return ()
        layers = (self.neighborhood.distance_proj,)
        owners = (self, self.neighborhood)
        if self.edge_embedding is not None:
            if type(self.edge_embedding) is not EdgeEmbedding:
                return ()
            layers += (self.edge_embedding.edge_proj,)
            owners += (self.edge_embedding,)
        if all(type(m) is nn.Linear for m in layers) and all(can_inline(m) for m in (*owners, *layers)):
            return layers
        return ()

    def _cached_projections(self, ctx, basis):
        if not torch.jit.is_scripting() and not torch.compiler.is_compiling():
            if "_projection_group" in ctx.cache and basis is ctx.rbf:
                layers = self.radial_projections()
                if layers:
                    distance = ctx.cache.get(projection_key(layers[0], "rbf"))
                    edge = ctx.cache.get(projection_key(layers[1], "rbf")) if len(layers) == 2 else None
                    return distance, edge
        return None, None

    def forward(self, inputs, ctx):
        x = inputs["atom_embedding"]
        n = ctx.num_nodes
        if x.ndim != 2 or x.shape[-1] != self.dim_embedding:
            raise ValueError(f"atom_embedding must have shape [N, {self.dim_embedding}], got {tuple(x.shape)}")
        if ctx.rbf.ndim != 2 or ctx.rbf.shape[-1] != self.num_rbf:
            raise ValueError(f"rbf must have shape [E, {self.num_rbf}], got {tuple(ctx.rbf.shape)}")
        if ctx.receiver.ndim != 1 or ctx.receiver.shape != ctx.sender.shape:
            raise ValueError("idx_i_sr and idx_j_sr must be 1D edge indices of the same length")
        if ctx.vec.shape != (ctx.num_edges, 3):
            raise ValueError(f"vij_sr must have shape [{ctx.num_edges}, 3], got {tuple(ctx.vec.shape)}")
        dist = ctx.dist.reshape(-1)
        if ctx.rbf.shape[0] != ctx.num_edges or dist.shape[0] != ctx.num_edges:
            raise ValueError("rbf, Dij_sr and edge indices must have one row per edge")
        window = ctx.cutoff_values
        if window is None:
            window = cosine_transition(dist, self.cutoff_sr)
        elif window.numel() != ctx.num_edges:
            raise ValueError("cutoff_values_sr and Dij_sr must describe the same edges")
        receiver, sender, vec, basis, window = ctx.receiver, ctx.sender, ctx.vec, ctx.rbf, window.reshape(-1)
        if self.include_self and inputs.get("idx_added_self_sr") is None:
            receiver, sender, vec, dist, basis, window = insert_missing_self_pairs(
                n, receiver, sender, vec, dist, basis, window, enabled=True,
                missing=ctx.cache.get("missing_self_pairs"),
                radial_basis=self._radial_holder[0] if self._radial_holder else None, num_rbf=self.num_rbf,
            )
        direction = unit_direction(vec, dist)
        distance, edge = self._cached_projections(ctx, basis)
        if self.edge_embedding is not None:
            direction = polynomial_spherical_harmonics(direction, self.lmax).to(x.dtype)
        if self.neighborhood is not None:
            if inputs.get("Za") is None:
                raise ValueError("neighbor_embedding requires atomic numbers Za")
            args = inputs["Za"].long(), x, receiver, sender
            rows = ctx.cache.get("nonself_rows")
            if rows is not None and distance is None:
                x = self.neighborhood(*args, basis, window, rows=rows)
            elif distance is None:
                x = self.neighborhood(*args, basis, window)
            else:
                x = self.neighborhood(*args, distance, window, projected=True)
        vectors = initial_angular_features(
            inputs.get("atom_vector_embedding"), x, n, self.angular_dim, self.dim_embedding,
        )
        edges = None
        if self.edge_embedding is not None:
            if edge is None:
                edges = self.edge_embedding(receiver, sender, basis, x)
            else:
                edges = self.edge_embedding(receiver, sender, edge, x, projected=True)
        ctx.cache["attention_edges"] = receiver, sender, basis, window, direction
        return BlockState(x, vectors, edges)


class RadialAttentionBlock(FnBlock):
    """Expose the linear key and value filters when they read the original basis."""

    def radial_projections(self):
        from ...et.interaction import EquivariantMultiHeadAttention

        if type(self.module) is not EquivariantMultiHeadAttention or not can_inline(self) or not can_inline(self.module):
            return ()
        return tuple(layer for layer in (self.module.dk_proj, self.module.dv_proj)
                     if type(layer) is nn.Linear and can_inline(layer))

    def forward(self, state, ctx):
        if not torch.compiler.is_compiling() and "_projection_group" in ctx.cache:
            receiver, sender, basis, window, direction = ctx.cache["attention_edges"]
            layers = self.radial_projections()
            if (basis is ctx.rbf and layers and all(projection_key(m, "rbf") in ctx.cache for m in layers)
                    and vector_tiles(ctx, self.module, state.equi, receiver, sender) is None):
                projections = tuple(ctx.cache.get(projection_key(m, "rbf")) if m in layers else None
                                    for m in (self.module.dk_proj, self.module.dv_proj))
                dx, dv = self.module(state.scalar, state.equi, receiver, sender, basis, window, direction,
                                     projections=projections)
                return BlockState(state.scalar + dx, state.equi + dv)
        return super().forward(state, ctx)


def vector_attention_step(layer, state, ctx):
    receiver, sender, basis, window, direction = ctx.cache["attention_edges"]
    tiles = vector_tiles(ctx, layer, state.equi, receiver, sender)
    if tiles is None:
        dx, dv = layer(state.scalar, state.equi, receiver, sender, basis, window, direction)
    else:
        dx, dv = tiles.update(layer, state.scalar, state.equi, basis, window, direction)
    return BlockState(state.scalar + dx, state.equi + dv)


def edge_attention_step(layer, state, ctx):
    receiver, sender, _, window, direction = ctx.cache["attention_edges"]
    tiles = vector_tiles(ctx, layer, state.equi, receiver, sender)
    if tiles is None:
        dx, dv, de = layer(state.scalar, state.equi, state.edge, receiver, sender, window, direction)
    else:
        dx, dv, de = tiles.update(layer, state.scalar, state.equi, state.edge, window, direction)
    edges = state.edge if de is None else state.edge + de
    return BlockState(state.scalar + dx, state.equi + dv, edges)


class AngularFeatureHead(Head):
    """Apply final normalization and separate Cartesian l=1 and optional l=2 features."""

    def __init__(self, width, lmax, vec_out_norm=None):
        super().__init__()
        self.out_norm = nn.LayerNorm(width)
        self.vec_out_norm = vec_out_norm
        self.lmax = lmax
        self.output_fields = ("atom_feature", "atom_vector_feature")
        if lmax == 2:
            self.output_fields += ("atom_l2_feature",)

    def forward(self, state, ctx, taps, inputs):
        scalar = self.out_norm(state.scalar)
        vector = state.equi if self.vec_out_norm is None else self.vec_out_norm(state.equi)
        out = {"atom_feature": scalar, "atom_vector_feature": vector if self.lmax == 1 else vector[:, :3].contiguous()}
        if self.lmax == 2:
            out["atom_l2_feature"] = vector[:, 3:].contiguous()
        return out
