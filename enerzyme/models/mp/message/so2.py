"""Spherical node states, edge rotations and SO(2) block adapters."""

import torch

from ..basis.envelope import polynomial_envelope
from ..block import Block, BlockState
from ..core import Embed
from ..equivariant import CoefficientMapping, SO3_Embedding
from ..equivariant.rotation.so3_rotation import DegreeRotation
from ..graph import RotationRequest
from ..head import Head
from ..nn.guards import can_inline
from ..nn.radial_projection import cached_projection
from ..ops import batch_size_from_counts


def _full_mapping(lmax, mapping):
    if mapping.mmax_list == [lmax]:
        return mapping
    full = CoefficientMapping([lmax], [lmax], torch.device("cpu"))
    # A fresh CPU model may be compiled without calling Module.to first.
    full.coefficient_idx(lmax, mapping.mmax_list[0])
    return full


def _seed(node, projection, lmax):
    scalar = projection(node)
    x = scalar.new_zeros(node.shape[0], (lmax + 1) ** 2, scalar.shape[-1])
    x[:, 0, :] = scalar
    return x


def _degree_options(ctx):
    index = ctx.cache.get("_masked_receiver")
    return {} if index is None else {"masked_receiver": index}


class SphereHead(Head):
    output_fields = ("atom_feature", "atom_sphere_feature")

    def __init__(self, norm=None, *, wrapped=False, focus=False):
        super().__init__()
        self.norm = norm
        self.wrapped = wrapped
        self.focus = focus

    def forward(self, state, ctx, taps, inputs):
        x = state.equi.embedding if self.wrapped else state.equi
        if self.norm is not None:
            x = self.norm(x)
        if self.focus:
            x = x.squeeze(2)
        return {"atom_feature": x[:, 0, :], "atom_sphere_feature": x}


class _DegreeChannelEmbed(Embed):
    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse=recurse)
        # CoefficientMapping is shared by the degree seed and convolutions.
        # Moving its index tensors inside torch.func.grad would let wrapped
        # tensors escape the derivative. Prepare them with the module instead.
        device = next(self.parameters()).device
        self.mapping.to(device)
        self.rotation_mapping.to(device)
        if self.rotation_mapping is not self.mapping and device.type != "meta":
            self.rotation_mapping.coefficient_idx(self.lmax, self.mapping.mmax_list[0])
        return self


class ChannelEmbed(_DegreeChannelEmbed):
    """Scalar-to-sphere projection in the edge frames of eSCN or EquiformerV2."""

    def __init__(self, sphere_proj, lmax, mmax, degree=None, mapping=None):
        super().__init__()
        self.sphere_proj = sphere_proj
        self.lmax = lmax
        self.mmax = mmax
        self.degree = degree
        self.mapping = mapping if mapping is not None else CoefficientMapping([lmax], [mmax], torch.device("cpu"))
        self.rotation_mapping = _full_mapping(lmax, self.mapping)
        self._prepare_inverse()

    def _prepare_inverse(self):
        # Truncated V2 also caches a floating-point scale. Build it outside
        # torch.func.grad at the model precision, just like the index map.
        if self.degree is not None and self.mmax < self.lmax and self.sphere_proj.weight.device.type != "meta":
            self.rotation_mapping.get_rotate_inv_rescale(self.lmax, self.mmax, dtype=self.sphere_proj.weight.dtype)

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse=recurse)
        self._prepare_inverse()
        return self

    def forward(self, inputs, ctx):
        node = inputs["atom_embedding"]
        z = inputs["Za"].long()
        edge = torch.stack((ctx.sender, ctx.receiver))
        matrices = ctx.edge_rotation(self.lmax, "jd", edge_sign=-1, frame_field="edge_rot_mat")
        rotation = [DegreeRotation(matrices, self.lmax, apply_rotate_inv_rescale=self.degree is not None,
                                   mapping=self.rotation_mapping.to(node.device))]
        mapping = self.mapping.to(node.device)
        x = SO3_Embedding(ctx.num_nodes, [self.lmax], self.sphere_proj.out_features, node.device, node.dtype)
        x.embedding[:, 0, :] = self.sphere_proj(node)
        batch = ctx.batch
        if self.degree is not None:
            x.embedding = x.embedding + self.degree(
                z, ctx.rbf, edge, rotation=rotation, **_degree_options(ctx)
            ).embedding
            if batch is None:
                batch = z.new_zeros(ctx.num_nodes)
        return BlockState(equi=x, edge=edge, aux={"rotation": rotation, "mapping": mapping, "Za": z, "batch": batch})


class ChannelBlock(Block):
    def __init__(self, module, residual):
        super().__init__()
        self.module = module
        self.residual = residual

    def radial_projection(self):
        """Only the distance map is independent of the atom embeddings."""
        from ...escn.interaction import EdgeBlock, LayerBlock, MessageBlock

        if type(self) is not ChannelBlock or type(self.module) is not LayerBlock:
            return None
        message = self.module.message_block
        if type(message) is not MessageBlock or "_messages" in vars(message):
            return None
        edge = message.edge_block
        if type(edge) is not EdgeBlock or type(edge.fc1_dist) is not torch.nn.Linear:
            return None
        if all(can_inline(m) for m in (self, self.module, message, edge, edge.fc1_dist)):
            return edge.fc1_dist
        return None

    def forward(self, state, ctx):
        if hasattr(self, "fn"):
            from ..recipe.bind_so2 import channel_step

            result = channel_step(self, state, ctx)
            if result is not None:
                return result
        projected = cached_projection(self, ctx)
        basis = ctx.rbf if projected is None else projected
        args = state.equi, state.aux["Za"], basis, state.edge, state.aux["rotation"], state.aux["mapping"]
        x = self.module(*args) if projected is None else self.module(*args, projected=True)
        if self.residual:
            x.embedding = state.equi.embedding + x.embedding
        return state.with_equi(x)


def channel_attention(layer, state, ctx):
    x = layer(state.equi, state.aux["Za"], ctx.rbf, state.edge, batch=state.aux["batch"],
              rotation=state.aux["rotation"], num_graphs=batch_size_from_counts(ctx.inputs.get("N")))
    return state.with_equi(x)


class FusedChannelEmbed(Embed):
    def __init__(self, projection, lmax, rotation, degree, envelope, *, edge_sign=1):
        super().__init__()
        if type(edge_sign) is not int or edge_sign not in (-1, 1):
            raise ValueError("edge_sign must be 1 or -1")
        self.projection = projection
        self.lmax = lmax
        self.rotation = rotation
        # GraphContext already points from the target to the periodic source image.
        self.frame = RotationRequest(lmax, rotation, rotation.mmax, edge_sign, "edge_rot_mat")
        self.degree = degree
        self.envelope = envelope

    def forward(self, inputs, ctx):
        node = inputs["atom_embedding"]
        z = inputs["Za"].long()
        batch = ctx.batch if ctx.batch is not None else z.new_zeros(ctx.num_nodes)
        edge = torch.stack((ctx.sender, ctx.receiver))
        rotation = self.frame.prepare(ctx)
        window = inputs.get("edge_envelope_weight")
        if window is None and self.envelope is not None:
            window = self.envelope(ctx.edge_length())
        x = _seed(node, self.projection, self.lmax)
        x = x + self.degree(z, ctx.rbf, edge, window, rotation=rotation, **_degree_options(ctx))
        return BlockState(equi=x, edge=edge, aux={"source_z": z[edge[0]], "target_z": z[edge[1]],
                                                  "window": window, "batch": batch, "rotation": rotation})


def fused_attention(layer, state, ctx):
    aux = state.aux
    x = layer(state.equi, aux["source_z"], aux["target_z"], ctx.rbf, state.edge,
              aux["window"], aux["batch"], rotation=aux["rotation"], num_graphs=batch_size_from_counts(ctx.inputs.get("N")))
    return state.with_equi(x)


class SmoothChannelEmbed(_DegreeChannelEmbed):
    def __init__(self, projection, source, target, degree, lmax, mapping):
        super().__init__()
        self.projection = projection
        self.source = source
        self.target = target
        self.degree = degree
        self.lmax = lmax
        self.mapping = mapping
        self.rotation_mapping = _full_mapping(lmax, mapping)

    def forward(self, inputs, ctx):
        node = inputs["atom_embedding"]
        self.mapping.to(node.device)
        z = inputs["Za"].to(device=node.device, dtype=torch.long)
        src, dst = ctx.sender.to(node.device), ctx.receiver.to(node.device)
        edge = torch.stack((src, dst))
        x = _seed(node, self.projection, self.lmax)
        rotation = radial = distance = window = None
        if ctx.num_edges:
            vec = ctx.vec.to(node.device)
            matrices = ctx.edge_rotation(self.lmax, "jd", frame_field="edge_rot_mat")
            rotation = [DegreeRotation(matrices, self.lmax, mapping=self.rotation_mapping.to(node.device))]
            distance = torch.linalg.vector_norm(vec, dim=-1)
            radial = torch.cat((ctx.rbf.to(node.device), self.source(z[src]), self.target(z[dst])), dim=1)
            if self.degree.use_envelope:
                window = polynomial_envelope(distance, self.degree.cutoff, 5).reshape(-1, 1)
            x = x + self.degree(radial, distance, edge, rotation, ctx.num_nodes, window=window,
                                **_degree_options(ctx))
        return BlockState(equi=x, edge=edge, aux=dict(radial=radial, distance=distance, rotation=rotation,
                                                       window=window, cutoff=self.degree.cutoff))


def smooth_window(layer, aux):
    # Custom stacks may use a different cutoff from the embedding.
    if not layer.use_envelope or aux["distance"] is None:
        return None
    if aux["window"] is not None and layer.cutoff == aux["cutoff"]:
        return aux["window"]
    return polynomial_envelope(aux["distance"], layer.cutoff, 5).reshape(-1, 1)


def smooth_convolution(layer, state, ctx):
    aux = state.aux
    x = layer(state.equi, aux["radial"], aux["distance"], state.edge, aux["rotation"],
              window=smooth_window(layer.edge_wise, aux))
    return state.with_equi(x)
