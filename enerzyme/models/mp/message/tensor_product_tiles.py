"""Edge-bounded equivariant tensor products for frozen molecular force inference."""

import torch
from torch.nn.modules import module as nn_module

from ...layers.compiled_grad import has_module_hooks
from ..graph import receiver_csr, receiver_tile_ranges


def frozen_tensor_product_modules(*roots):
    """Replaying an edge-local operation must preserve hooks and parameter gradients."""
    if (nn_module._global_forward_hooks or nn_module._global_forward_pre_hooks
            or nn_module._global_backward_hooks or nn_module._global_backward_pre_hooks):
        return False
    for root in roots:
        if has_module_hooks(root) or any(p.requires_grad for p in root.parameters()):
            return False
        for module in root.modules():
            if module.training or module._compiled_call_impl is not None:
                return False
            forward = vars(module).get("forward")
            if forward is not None and not (
                isinstance(module, torch.jit.ScriptModule)
                and isinstance(forward, torch.ScriptMethod) and forward.name == "forward"
                and forward.owner == module._c
            ):
                return False
    return True


def _weighted_tp(tp, radial, x, directions, basis, cutoff):
    weights = radial(basis) if radial is not None else basis
    if cutoff is not None:
        weights = weights * cutoff
    return tp(x, directions, weights)


class _StreamedTensorProduct(torch.autograd.Function):
    @staticmethod
    def forward(ctx, nodes, sph, basis, cutoff, sender, receiver, tp, radial, budget):
        csr = receiver_csr(receiver, nodes.shape[0])
        offsets = csr.offsets.tolist()
        out = nodes.new_zeros(nodes.shape[0], tp.irreps_out.dim)
        tiles = []
        for first, stop in receiver_tile_ranges(offsets, budget):
            # Split a single neighborhood too when it exceeds the edge limit.
            for start in range(offsets[first], offsets[stop], budget):
                end = min(start + budget, offsets[stop])
                ids = csr.perm[start:end]
                window = None if cutoff is None else cutoff[ids]
                messages = _weighted_tp(tp, radial, nodes[sender[ids]], sph[ids], basis[ids], window)
                out[first:stop].index_add_(0, receiver[ids] - first, messages)
                tiles.append((start, end))
        ctx.save_for_backward(nodes, sph, basis, cutoff, sender, receiver, csr.perm)
        ctx.tp, ctx.radial, ctx.tiles = tp, radial, tiles
        return out

    @staticmethod
    def backward(ctx, grad_out):
        nodes, sph, basis, cutoff, sender, receiver, perm = ctx.saved_tensors
        higher = torch.is_grad_enabled()
        needs = ctx.needs_input_grad[:4]
        gradients = [torch.zeros_like(t) if need else None
                     for t, need in zip((nodes, sph, basis, cutoff), needs)]
        for start, end in ctx.tiles:
            ids = perm[start:end]
            send = sender[ids]
            inputs = (nodes[send], sph[ids], basis[ids], None if cutoff is None else cutoff[ids])
            with torch.enable_grad():
                # Rebuild the graph for each VJP. A scripted e3nn kernel may
                # specialize its saved tensor layout after its first forward.
                if not higher:
                    inputs = tuple(t.detach().requires_grad_(need) if t is not None else None
                                   for t, need in zip(inputs, needs))
                active = [t for t, need in zip(inputs, needs) if need]
                messages = _weighted_tp(ctx.tp, ctx.radial, *inputs)
                partials = iter(torch.autograd.grad(messages, active, grad_out[receiver[ids]],
                                                     create_graph=higher, allow_unused=True))
            for index, need in enumerate(needs):
                if need:
                    partial = next(partials)
                    if partial is not None:
                        if index == 0:
                            gradients[index].index_add_(0, send, partial)
                        else:
                            gradients[index].index_copy_(0, ids, partial)
        return *gradients, None, None, None, None, None


def streamed_tensor_product(tp, nodes, harmonics, basis, sender, receiver, edge_budget,
                            radial=None, cutoff=None):
    """Sum one exact e3nn tensor product per edge and rematerialize coordinate VJPs.

    The caller supplies frozen, edge-local tp and radial modules. With no radial
    module, basis already contains the per-edge weights. Optional cutoff has the
    model's original broadcast shape.
    """
    return _StreamedTensorProduct.apply(nodes, harmonics, basis, cutoff, sender, receiver,
                                       tp, radial, edge_budget)
