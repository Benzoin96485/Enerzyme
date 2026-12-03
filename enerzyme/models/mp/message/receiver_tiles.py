"""Receiver-local evaluation of wide spherical edge messages in molecular dynamics."""
import torch
from torch import nn
from torch.nn.modules import module as nn_module
from torch.utils.checkpoint import checkpoint

from ..graph import receiver_csr, receiver_tile_ranges
from ..nn.md_kernels import md_cuda_enabled
from ..equivariant.rotation.so3_rotation import DegreeRotation
from ..equivariant.sph.embedding import SO3_Embedding


_EDGE_MODULES = {
    "enerzyme.models.escn.interaction", "enerzyme.models.equiformer_v2.interaction",
    "enerzyme.models.equiformer_v3.interaction", "enerzyme.models.tece.interaction",
    "enerzyme.models.mp.equivariant.layout", "enerzyme.models.mp.equivariant.s2.activation",
    "enerzyme.models.mp.equivariant.s2.activation_v3", "enerzyme.models.mp.equivariant.s2.grid",
    "enerzyme.models.mp.equivariant.so2.conv", "enerzyme.models.mp.equivariant.so2.gate",
    "enerzyme.models.mp.equivariant.so2.ops", "enerzyme.models.mp.equivariant.so2.product",
    "enerzyme.models.mp.equivariant.sph.linear", "enerzyme.models.mp.equivariant.sph.layer_norm",
    "enerzyme.models.mp.nn.activation", "enerzyme.models.mp.nn.radial_mlp", "enerzyme.models.mp.ops.softmax",
}
_POINTWISE = (nn.Linear, nn.Embedding, nn.Sequential, nn.ModuleList, nn.LayerNorm,
              nn.Dropout, nn.Identity, nn.SiLU, nn.Sigmoid, nn.ParameterList)


def use_receiver_tiles(module, radial):
    if (not md_cuda_enabled(radial) or radial.shape[0] < 32768 or module.training
            or nn_module._global_forward_hooks or nn_module._global_forward_pre_hooks
            or nn_module._global_backward_hooks or nn_module._global_backward_pre_hooks):
        return False
    # Pointwise eval operations and receiver-wise attention can be partitioned;
    # keep observable hooks, custom modules and trainable weights on their native path.
    return (not any(p.requires_grad for p in module.parameters()) and
            all(not m.training and m._compiled_call_impl is None and "forward" not in vars(m)
                and not (m._forward_hooks or m._forward_pre_hooks or m._backward_hooks or m._backward_pre_hooks)
                and (type(m).__module__ in _EDGE_MODULES or type(m) in _POINTWISE)
                for m in module.modules()))


def receiver_tiles(function, edge_index, node_fields, edge_fields, *, edge_limit=8192):
    """Evaluate whole receiver neighborhoods, retaining their complete softmax.

    The tile nodes include every sender in those neighborhoods. Only the output
    for the tile's receivers participates in the result. Recompute edge
    features during the coordinate VJP instead of retaining all tiles' grids.
    """
    nodes = node_fields[0].shape[0]
    csr = receiver_csr(edge_index[1], nodes)
    if not edge_index.shape[1]:
        return function(edge_index, *node_fields, *edge_fields)
    offsets = csr.offsets.tolist()
    # Include isolated atoms alongside an active tile, even if a single
    # neighborhood exceeds the edge budget.
    stops = [stop for start, stop in receiver_tile_ranges(offsets, edge_limit)
             if offsets[stop] != offsets[start]]
    stops[-1] = nodes
    ranges = list(zip([0, *stops[:-1]], stops))
    sizes = [offsets[stop] - offsets[start] for start, stop in ranges]
    # Split once per field so its backward concatenates tile gradients once.
    senders = edge_index[0].index_select(0, csr.perm).split(sizes)
    receivers = edge_index[1].index_select(0, csr.perm).split(sizes)
    fields = [t.index_select(0, csr.perm).split(sizes) if t is not None
              else [None] * len(sizes) for t in edge_fields]

    def run(ids, keep, edges, *tile_fields):
        features = [t.index_select(0, ids) for t in node_fields]
        return function(edges, *features, *tile_fields).index_select(0, keep)

    pieces = []
    for i, (start, stop) in enumerate(ranges):
        targets = torch.arange(start, stop, device=edge_index.device)
        ids, inverse = torch.unique(torch.cat((targets, senders[i])), return_inverse=True)
        keep, source = inverse.split((stop - start, senders[i].numel()))
        edges = torch.stack((source, keep[receivers[i] - start]))
        args = (ids, keep, edges, *(field[i] for field in fields))
        if torch.is_grad_enabled():
            pieces.append(checkpoint(run, *args, use_reentrant=False, preserve_rng_state=False))
        else:
            pieces.append(run(*args))
    return torch.cat(pieces)


def can_tile_degree_rotation(rotation):
    return (isinstance(rotation, (list, tuple)) and len(rotation) == 1
            and type(rotation[0]) is DegreeRotation)


def degree_messages(function, x, atomic_numbers, radial, edge, rotation):
    """Call an eSCN-style spherical message with its native per-edge rotations."""
    r = rotation[0]

    def wrap(value):
        sphere = SO3_Embedding(0, x.lmax_list.copy(), value.shape[-1], value.device, value.dtype)
        sphere.set_embedding(value)
        return sphere

    def messages(edges, node, numbers, basis, forward, inverse):
        rotations = [DegreeRotation((forward, inverse), r.lmax, r.apply_rotate_inv_rescale, r.mapping)]
        return function(wrap(node), numbers, basis, edges, rotations).embedding

    result = receiver_tiles(messages, edge, (x.embedding, atomic_numbers), (radial, r.wigner, r.wigner_inv))
    return wrap(result)
