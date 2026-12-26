"""Evaluate complete receiver neighborhoods in bounded workspaces during MD."""
import torch
from torch import nn
from torch.nn.modules import module as nn_module

from ..backend_precision import full_precision_matmul
from ..graph import receiver_csr, receiver_tile_ranges
from ..nn.md_kernels import md_cuda_enabled, md_inference_kernels


_MIN_MESSAGE_BYTES = 512 << 20


def use_vector_tiles(layer, vector, receiver):
    if (not md_cuda_enabled(vector)
            or (vector.dtype == torch.float32 and not full_precision_matmul())):
        return False
    # Several edge-sized tensors are live during each interaction's force
    # backward. Select the bounded path sooner on devices with less memory.
    capacity = torch.cuda.get_device_properties(vector.device).total_memory
    edge_bytes = receiver.numel() * vector.shape[1] * vector.shape[2] * vector.element_size()
    if edge_bytes < min(_MIN_MESSAGE_BYTES, capacity // 64):
        return False
    from ...et.interaction import EquivariantMultiHeadAttention
    from ...visnet.interaction import ViSInteraction
    from ..nn.field_norm import VecLayerNorm
    children = (nn.Linear, nn.LayerNorm, VecLayerNorm)
    if type(layer) not in (EquivariantMultiHeadAttention, ViSInteraction):
        if not isinstance(layer, ViSInteraction) or not hasattr(layer, "group_cg"):
            return False
        # e3nn is optional for the two other presets.
        from ...freecg.cg import GroupSparseCG, _GroupedTensorProduct
        from ...freecg.interaction import FreeCGInteraction
        if (type(layer) is not FreeCGInteraction or type(layer.group_cg) is not GroupSparseCG
                or type(layer.group_cg.tp) is not _GroupedTensorProduct):
            return False
        children += (GroupSparseCG,)
    if (nn_module._global_forward_hooks or nn_module._global_forward_pre_hooks
            or nn_module._global_backward_hooks or nn_module._global_backward_pre_hooks):
        return False
    # Tiling replays pointwise maps during the coordinate backward. Preserve
    # observable calls and the ordinary graph for custom or trainable modules.
    if any(type(child) not in children for child in layer.children()):
        return False
    return not any(p.requires_grad for p in layer.parameters()) and all(
        not (m.training or m._compiled_call_impl is not None or "forward" in vars(m)
             or m._forward_hooks or m._forward_pre_hooks or m._backward_hooks or m._backward_pre_hooks)
        for m in layer.modules()
    )


class VectorReceiverTiles:
    """Keep all edges to one receiver together, including self and periodic images.

    A tile's node table starts with its output rows, followed by any senders
    outside that interval. Only the output rows require the node residual or
    (in FreeCG) the grouped node tensor product. Edge residuals are restored
    to the exact input order between interactions.
    """

    def __init__(self, receiver, sender, vector, *, workspace_bytes=64 << 20):
        n_atoms, components, width = vector.shape
        edge_limit = max(1, workspace_bytes // (components * width * vector.element_size()))
        csr = receiver_csr(receiver, n_atoms)
        self.order = csr.perm
        self.restore = torch.argsort(csr.perm)
        dst = receiver[self.order]
        src = sender[self.order]
        offsets = csr.offsets.tolist()
        self.tiles = []
        self.edge_sizes = []
        # Limit sparse receiver tiles as well, since FreeCG also contracts
        # node features after aggregating their messages.
        for first, stop in receiver_tile_ranges(offsets, edge_limit, max_nodes=256):
            start_edge, end_edge = offsets[first], offsets[stop]
            neighbors = src[start_edge:end_edge]
            ghosts = torch.unique(neighbors[(neighbors < first) | (neighbors >= stop)])
            atoms = torch.arange(first, stop, device=src.device)
            atoms = torch.cat((atoms, ghosts))
            local = torch.empty(n_atoms, dtype=torch.long, device=src.device)
            local[atoms] = torch.arange(atoms.numel(), device=src.device)
            self.tiles.append((stop - first, atoms, dst[start_edge:end_edge] - first, local[neighbors]))
            self.edge_sizes.append(end_edge - start_edge)

    def update(self, layer, scalar, vector, *edges):
        from torch.utils.checkpoint import checkpoint

        scalar = layer.layernorm(scalar)
        if hasattr(layer, "vec_layernorm"):
            # Some normalizations handle an entirely zero angular field as a
            # special case. Evaluate it once over the original node tensor.
            vector = layer.vec_layernorm(vector)
        pieces = [x.index_select(0, self.order).split(self.edge_sizes) for x in edges]

        def compute(size, atoms, receiver, sender, scalar, vector, *fields):
            # Checkpoint replay may run on a CUDA autograd worker with a
            # different context. Use the same native rejection formula on both
            # passes, including when an optional kernel is unavailable.
            with md_inference_kernels(False):
                return layer._receiver_update(scalar.index_select(0, atoms), vector.index_select(0, atoms),
                                              size, receiver, sender, *fields)

        values = [checkpoint(compute, *tile, scalar, vector, *fields, use_reentrant=False,
                             preserve_rng_state=False)
                  for tile, fields in zip(self.tiles, zip(*pieces))]
        dx = torch.cat([row[0] for row in values])
        dv = torch.cat([row[1] for row in values])
        if len(values[0]) == 2:
            return dx, dv
        de = None if values[0][2] is None else torch.cat([row[2] for row in values])[self.restore]
        return dx, dv, de


def vector_tiles(ctx, layer, vector, receiver, sender):
    if torch.compiler.is_compiling() or not use_vector_tiles(layer, vector, receiver):
        return None
    key = ("vector_receiver_tiles", id(receiver), id(sender), vector.shape[1], vector.shape[2], vector.dtype)
    if key not in ctx.cache:
        ctx.cache[key] = VectorReceiverTiles(receiver, sender, vector)
    return ctx.cache[key]
