"""Compose XequiNet's optional xPaiNN embedding, message/update pairs and property head."""

import math
from typing import Union

import torch
from torch import nn
from torch_geometric.data import Data

from ..mp.backend_precision import full_precision_matmul
from ..layers.gradient import ForceLayer
from ..layers.xpainn_embedding import XPaiNNEmbeddingLayer, _md_basis
from ..mp.radial_stack import build_radial_stack, producer, register_radial_inputs
from ..mp.block import BlockState
from ..mp.core import ComposableCore, Embed
from ..mp.graph import GraphRequires
from ..mp.head import Head
from ..mp.nn.guards import can_inline
from ..mp.nn.radial_projection import cached_projection
from ..mp.ops import batch_size_from_counts, scatter_sum


def _md_harmonics(embedding):
    irreps = embedding.edge_irreps
    return irreps.lmax, tuple((mul, ir.l) for mul, ir in irreps)


class _SmoothLayerNorm(nn.Module):
    """Reuse the upstream contractions and all checkpoint paths."""

    def __init__(self, layer):
        super().__init__()
        from ..mp.equivariant.e3nn.moments import SmoothLength

        self.register_buffer("scalar_index", layer.scalar_index)
        self.affine_weight, self.affine_bias = layer.affine_weight, layer.affine_bias
        self.scalar_mul = layer.scalar_mul
        # The RMS floor is in squared units, independent of the gate radius.
        self.invariant = SmoothLength(layer.invariant.invariant, math.sqrt(layer.eps))

    def forward(self, x):
        from ..mp.equivariant.e3nn.moments import normalize_copies

        norm = self.invariant
        return normalize_copies(x, self.scalar_index, norm.invariant, self.scalar_mul, self.affine_weight,
                                self.affine_bias, norm.smoothing, offset=norm.offset)


def _smooth_lengths(external, radius):
    from xequinet.nn.o3layer import EquivariantLayerNorm, Invariant
    from ..mp.equivariant.e3nn.moments import SmoothLength, valid_smoothing

    if not valid_smoothing(radius):
        raise ValueError("norm_smoothing needs a positive radius with a finite normal float32 square.")
    for message, update in zip(external.message, external.update, strict=True):
        norm = update.invariant
        if type(norm) is not Invariant or norm.squared:
            raise ValueError("Expected XequiNet's per-copy Invariant length.")
        update.invariant = SmoothLength(norm.invariant, radius, -radius)
        for layer in (message, update):
            if type(layer.norm) is nn.LayerNorm:
                if type(layer.o3norm) is not EquivariantLayerNorm or layer.o3norm.invariant.squared:
                    raise ValueError("Expected XequiNet's per-copy EquivariantLayerNorm.")
                layer.o3norm = _SmoothLayerNorm(layer.o3norm)


class XPaiNNEmbed(Embed):
    input_fields = ("atom_embedding", "edge_envelope_weight", "edge_harmonics", "offsets")

    def __init__(self, provider):
        super().__init__()
        # Compatibility for callers of core.embed.embedding. The registered
        # owner is the pre-Core layer, including after deepcopy or casting.
        object.__setattr__(self, "_provider", provider)

    @property
    def embedding(self):
        return self._provider.embedding

    def forward(self, inputs, ctx):
        scalar, harmonics = inputs["atom_embedding"], inputs["edge_harmonics"]
        equi = scalar.new_zeros((ctx.num_nodes, harmonics.shape[-1]))
        # Tiled programs check identity against the graph that was partitioned.
        edge_index = ctx.cache.get("tile_edges")
        if edge_index is None:
            edge_index = torch.stack((ctx.receiver, ctx.sender))
        edge = (inputs["rbf"], inputs["edge_envelope_weight"], harmonics, edge_index)
        return BlockState(scalar=scalar, equi=equi, edge=edge)


class XPaiNNBlock(nn.Module):
    def __init__(self, message, update):
        super().__init__()
        self.message = message
        self.update = update

    def radial_projection(self):
        from xequinet.nn.xpainn import XPainnMessage

        if (type(self.message) is XPainnMessage and type(self.message.rbf_lin) is nn.Linear
                and all(can_inline(m) for m in (self, self.message, self.message.rbf_lin))):
            return self.message.rbf_lin

    def forward(self, state, ctx):
        # Keep the native block type for the tiled and dense MD entry points.
        if hasattr(self, "fn"):
            from ..mp.recipe.bind_xpainn import execute

            result = execute(self, state, ctx)
            if result is not None:
                return result
        projected = cached_projection(self, ctx) if state.edge[0] is ctx.rbf else None
        if projected is None:
            scalar, equi = self.message(state.scalar, state.equi, *state.edge)
        else:
            message = self.message
            _, cutoff, harmonics, index = state.edge
            features = message.norm(state.scalar)
            spherical = message.o3norm(state.equi)
            ds, de = _edge_messages(message, message.scalar_mlp(features), spherical,
                                    projected * cutoff, harmonics, index[1])
            scalar = state.scalar.index_add(0, index[0], ds)
            equi = state.equi.index_add(0, index[0], de)
        scalar, equi = self.update(scalar, equi)
        return BlockState(scalar=scalar, equi=equi, edge=state.edge)


class XPaiNNHead(Head):
    input_fields = ("Ra", "Za", "batch_seg", "N")
    output_fields = ("E", "Fa")

    def __init__(self, output):
        super().__init__()
        self.output = output

    def forward(self, state, ctx, taps, inputs):
        if inputs.get("_atomic_readout", False):
            return {"Ea": self.output.out_mlp(state.scalar).squeeze(-1)}
        data = Data(pos=inputs["Ra"], at_no=inputs["Za"], batch=ctx.batch, edge_index=state.edge[-1])
        energy, forces = self.output(data, state.scalar, state.equi)
        return {"E": energy.squeeze(-1), "Fa": forces}


def _edge_messages(message, projected, spherical, filters, harmonics, sender):
    gates = projected[sender] * filters
    state_gate, edge_gate, scalar = gates.split(
        (message.edge_num_irreps, message.edge_num_irreps, message.node_dim), dim=-1
    )
    equi = message.rsh_conv(spherical[sender], state_gate) + message.rsh_conv(harmonics, edge_gate)
    return scalar, equi


def _md_tile(message, embedding, basis, projected, spherical, positions, receiver, sender, shifts):
    rbf, cutoff, harmonics = _md_basis(embedding, basis, positions, receiver, sender, shifts)
    scalar, equi = _edge_messages(message, projected, spherical, message.rbf_lin(rbf) * cutoff, harmonics, sender)
    count = len(projected)
    return scatter_sum(scalar, receiver, count), scatter_sum(equi, receiver, count)


def _md_atomic_energies(core, inputs, tile_size):
    from torch.utils.checkpoint import checkpoint

    embedding = core.embed.embedding
    basis = _md_harmonics(embedding)
    ctx = core.context(inputs)
    positions, receiver, sender = inputs["Ra"], ctx.receiver, ctx.sender
    offsets = inputs.get("offsets")
    scalar = embedding.node_lin(embedding.int2c1e(inputs["Za"]))
    equi = scalar.new_zeros((len(scalar), embedding.edge_irreps.dim))
    for index in core.schedule:
        block = core.blocks[index]
        message = block.message
        projected = message.scalar_mlp(message.norm(scalar))
        spherical = message.o3norm(equi)
        new_scalar, new_equi = scalar, equi
        for start in range(0, receiver.numel(), tile_size):
            sl = slice(start, start + tile_size)
            i, j = receiver[sl], sender[sl]
            ds, de = checkpoint(_md_tile, message, embedding, basis, projected, spherical,
                                positions, i, j, offsets[sl] if offsets is not None else None,
                                use_reentrant=False, preserve_rng_state=False)
            new_scalar = new_scalar + ds
            new_equi = new_equi + de
        scalar, equi = block.update(new_scalar, new_equi)
    return core.head.output.out_mlp(scalar).squeeze(-1)


def _md_explicit_graph(core, inputs):
    pos = inputs["Ra"]
    width = max(core.embed.embedding.edge_irreps.dim,
                *(block.message.hidden_dim for block in core.blocks), 1)
    # Use bounded tiles for graphs that exceed the activation budget.
    # Backward recomputes each tile without retaining its edge features.
    tile_size = max(1, (32 << 20) // (pos.element_size() * width))
    edges = inputs["idx_i"].numel()
    stream = edges > 4 * tile_size
    if stream and pos.is_cuda:
        # Keep the faster single pass when the message activations across all
        # layers fit. Leave workspace for the readout and coordinate backward.
        activation_bytes = edges * width * pos.element_size() * (4 * len(core.schedule) + 3)
        free, _ = torch.cuda.mem_get_info(pos.device)
        reusable = torch.cuda.memory_reserved(pos.device) - torch.cuda.memory_allocated(pos.device)
        available = free + reusable
        stream = activation_bytes > available // 2
        tile_bytes = max(8 << 20, min(192 << 20, available // 96))
        tile_size = max(1, tile_bytes // (pos.element_size() * width))
    if stream:
        return _md_atomic_energies(core, inputs, tile_size)
    basis = _md_harmonics(core.embed.embedding)
    return core.get_output(**inputs, _atomic_readout=True, _md_xpainn_harmonics=basis)["Ea"]


def _build_stack(core, layers):
    # The coordinate VJP must include the embedding. Old stacks only
    # declared a Core because the upstream output combined E and Fa.
    layers = list(layers)
    if core.gradient_output and not any(isinstance(m, ForceLayer) for m in layers):
        layers.insert(layers.index(core) + 1, ForceLayer())
    build_radial_stack(core, layers)


class XPaiNNCore(ComposableCore):
    def _forward(self, net_input, extra_inputs=None):
        if self.gradient_output and len(self.post_sequence):
            extra_inputs = {**(extra_inputs or {}), "_pipeline_energy": True}
        return super()._forward(net_input, extra_inputs)

    def ase_energy_forces(self, inputs):
        """Evaluate a canonical XequiNet force model using a single coordinate derivative."""
        from torch.nn.modules import module as nn_module
        from ..mp.nn.md_kernels import md_cuda_enabled
        from ..layers import DistanceLayer, RangeSeparationLayer
        try:
            from e3nn.o3 import ElementwiseTensorProduct, SphericalHarmonics
            from xequinet.nn.output import NegGradOut
            from xequinet.nn.xpainn import XEmbedding, XPainnMessage
        except ImportError:
            return None

        if (inputs.get("batch_seg") is None or inputs.get("N") is None
                or self.training or self._compiled_call_impl is not None or not self.gradient_output
                or tuple(map(type, self.post_sequence)) != (ForceLayer,) or type(self.head) is not XPaiNNHead
                or any(k != v for k, v in self.post_sequence[0]._name_mapping.items())
                or type(self.head.output) is not NegGradOut or type(self.embed) is not XPaiNNEmbed
                or type(self.embed.embedding) is not XEmbedding
                or type(self.embed.embedding.sph_harm) is not SphericalHarmonics
                or not self.embed.embedding.sph_harm.normalize
                or self.embed.embedding.sph_harm.normalization != "component"
                or not hasattr(self.embed.embedding.sph_harm, "sph_func")
                or any(type(block) is not XPaiNNBlock or type(block.message) is not XPainnMessage
                       for block in self.blocks)
                or any(k != v for k, v in self._name_mapping.items())
                or nn_module._global_forward_hooks or nn_module._global_forward_pre_hooks
                or nn_module._global_backward_hooks or nn_module._global_backward_pre_hooks):
            return None
        # The default distance/range stages only add auxiliary geometry. A custom
        # stack may transform the supplied edges or coordinates before XequiNet.
        for layer in self.pre_sequence:
            if type(layer) is XPaiNNEmbeddingLayer and layer is self.embed._provider:
                if any(k != v for k, v in layer._name_mapping.items()):
                    return None
                continue
            if (type(layer) not in (DistanceLayer, RangeSeparationLayer)
                    or any(layer._name_mapping[k] in self._input_fields for k in layer._output_fields)):
                return None
        if any(module.training or module._forward_hooks or module._forward_pre_hooks
               or module._backward_hooks or module._backward_pre_hooks or module._compiled_call_impl is not None
               or any(k in vars(module) for k in ("forward", "_forward", "get_output", "_run_layers"))
               for module in self.modules()):
            return None
        pos = inputs["Ra"]
        dense = (inputs.get("_md_complete_molecule", False) and len(pos) >= 128
                 and len(self.blocks) > 0 and inputs.get("offsets") is None and md_cuda_enabled(pos)
                 and inputs["idx_i"].numel() == len(pos) * (len(pos) - 1)
                 and (pos.dtype != torch.float32 or full_precision_matmul())
                 and all(type(b.message.rsh_conv) is ElementwiseTensorProduct
                         and type(b.message.rbf_lin) is nn.Linear and b.message.rbf_lin.bias is not None
                         for b in self.blocks))
        if dense:
            from ..xpainn.md import full_graph_atomic_energies

            embedding = self.embed.embedding
            frequencies = self.blocks[0].message.rbf_lin.in_features + 1
            # Bound the largest temporary radial-by-harmonic tile.
            row_bytes = len(pos) * frequencies * (2 * embedding.edge_irreps.lmax + 1) * pos.element_size()
            rows = max(1, min(len(pos), (96 << 20) // row_bytes))
            radial_bytes = len(pos)**2 * (frequencies + (embedding.edge_irreps.lmax + 1)**2) * pos.element_size()
            free, _ = torch.cuda.mem_get_info(pos.device)
            available = free + torch.cuda.memory_reserved(pos.device) - torch.cuda.memory_allocated(pos.device)
            # Sharing all radial and harmonic values also retains their gradients.
            energy = full_graph_atomic_energies(self, inputs, rows, share_geometry=radial_bytes < available // 6)
        else:
            energy = _md_explicit_graph(self, inputs)
        forces = -torch.autograd.grad(energy.sum(), pos)[0]
        return {**inputs, "E": scatter_sum(energy, inputs["batch_seg"], batch_size_from_counts(inputs["N"])),
                "Fa": forces}

    def get_output(self, Ra, Za, batch_seg, idx_i, idx_j, offsets=None, N=None, **fields):
        evaluate = super().get_output
        inputs = dict(Za=Za, batch_seg=batch_seg, idx_i=idx_i, idx_j=idx_j, offsets=offsets, N=N, **fields)
        if inputs.pop("_pipeline_energy", False):
            energies = evaluate(Ra=Ra, _atomic_readout=True, **inputs)["Ea"]
            if batch_seg is None:
                return {"E": energies.sum().reshape(1)}
            return {"E": scatter_sum(energies, batch_seg, batch_size_from_counts(N))}
        if not torch.compiler.is_compiling() or not self.gradient_output or inputs.get("_atomic_readout", False):
            return evaluate(Ra=Ra, **inputs)

        # XequiNet differentiates the sum of atomic energies, before batched
        # reduction. A functional VJP keeps this force loss differentiable in AOT.
        def atomic_energy(positions):
            return evaluate(Ra=positions, _atomic_readout=True, **inputs)["Ea"]

        energies, pullback = torch.func.vjp(atomic_energy, Ra)
        forces = -pullback(torch.ones_like(energies))[0]
        if batch_seg is None:
            return {"E": energies.sum().reshape(1), "Fa": forces}
        return {"E": scatter_sum(energies, batch_seg, batch_size_from_counts(N)), "Fa": forces}


def xpainn(
    cutoff_sr: float, embed_basis: str, aux_basis: str, node_dim: int, edge_irreps: str,
    hidden_dim: int, hidden_irreps: str, rbf_kernel: str, num_basis: int, cutoff_fn: str,
    max_edges: int, action_blocks: int, activation: str, norm_type: str, output_mode: str,
    output_dim: int, node_average: Union[bool, float], default_dtype: str, built_layers=None,
    norm_smoothing: float | None = None,
) -> ComposableCore:
    try:
        from ..mp.equivariant.e3nn.tools import prune_e3nn_fx, traceable_e3nn_kernels
        from xequinet.nn.model import XPaiNN
        from xequinet.utils.config import NetConfig
    except ImportError as exc:
        raise ImportError("xPaiNN requires XequiNet and its optional dependencies") from exc

    config = NetConfig(
        cutoff=cutoff_sr, embed_basis=embed_basis, aux_basis=aux_basis, node_dim=node_dim,
        edge_irreps=edge_irreps, hidden_dim=hidden_dim, hidden_irreps=hidden_irreps,
        rbf_kernel=rbf_kernel, num_basis=num_basis, cutoff_fn=cutoff_fn, max_edges=max_edges,
        action_blocks=action_blocks, activation=activation, norm_type=norm_type, output_mode=output_mode,
        output_dim=output_dim, node_average=node_average, default_dtype=default_dtype,
    )
    with traceable_e3nn_kernels():
        external = XPaiNN(config)
    if norm_smoothing is not None:
        _smooth_lengths(external, norm_smoothing)
    prune_e3nn_fx(external)
    provider = producer(built_layers, "rbf")
    if provider is None:
        provider = XPaiNNEmbeddingLayer()
    if not isinstance(provider, XPaiNNEmbeddingLayer):
        raise ValueError("xPaiNN needs an XPaiNNEmbedding on the original edge list")
    provider.embedding = external.embed
    provider.num_rbf = num_basis
    core = XPaiNNCore(
        XPaiNNEmbed(provider),
        [XPaiNNBlock(message, update) for message, update in zip(external.message, external.update)],
        XPaiNNHead(external.out),
        GraphRequires(edge_set="lr", vectors=False, distances=False, optional_cutoff_values=False),
        node_field="Za", positional_fields=("Ra", "Za", "batch_seg", "idx_i", "idx_j"), architecture="xpainn",
        gradient_output=output_mode == "grad", builder=_build_stack, cutoff_sr=cutoff_sr, num_rbf=num_basis,
        _calibrate_fp32_projections=True,
    )
    if norm_type.lower() == "batch":
        # torch.func.vjp cannot mutate captured running statistics. The
        # native derivative executes both BatchNorm updates exactly once.
        core._native_force_training_dtypes = (torch.float32, torch.float64)
    legacy = {f"embed.embedding.{key}": f"embedding.{key}" for key in provider.embedding.state_dict()}
    return register_radial_inputs(
        core, provider, legacy, window=provider, atom_embedding=provider, edge_harmonics=provider,
    )
