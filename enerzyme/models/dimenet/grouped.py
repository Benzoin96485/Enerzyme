"""Evaluate DimeNet's triplet contractions as small dense matrices per center."""

import math
from typing import NamedTuple

import torch
from torch.nn.functional import linear
from torch.nn.modules import module as nn_module
from torch.utils.checkpoint import checkpoint

from ..mp.basis.fourier_bessel import normalized_spherical_bessel
from ..mp.graph import receiver_csr
from ..mp.nn.md_kernels import md_cuda_enabled


def plain_module(module):
    return not (module._forward_hooks or module._forward_pre_hooks or module._backward_hooks
                or module._backward_pre_hooks or "forward" in vars(module))


def grouped_md_enabled(ctx):
    return (not torch.compiler.is_compiling() and ctx.num_edges >= 2048
            and ctx.vec is not None and md_cuda_enabled(ctx.vec)
            and not (nn_module._global_forward_hooks or nn_module._global_forward_pre_hooks
                     or nn_module._global_backward_hooks or nn_module._global_backward_pre_hooks)
            and (ctx.vec.dtype != torch.float32 or torch.get_float32_matmul_precision() == "highest")
            # A zero-length incident edge has no unit vector. Preserve the
            # explicit atan2 convention (and its singular derivative) there.
            and not (ctx.vec == 0).all(dim=-1).any())


class CenterGroup(NamedTuple):
    incoming: torch.Tensor
    radial: torch.Tensor
    angular: torch.Tensor


def _angular(unit_in, unit_out, valid, degrees):
    # cos(atan2(||u x v||, u.v)) is the dot product of the unit vectors.
    cosine = -(unit_out.unsqueeze(2) * unit_in.unsqueeze(1)).sum(-1)
    prev = torch.ones_like(cosine)
    values = [prev * math.sqrt(1 / (4 * math.pi))]
    current = cosine
    for ell in range(1, degrees):
        values.append(current * math.sqrt((2 * ell + 1) / (4 * math.pi)))
        if ell + 1 < degrees:
            prev, current = current, ((2 * ell + 1) * cosine * current - ell * prev) / (ell + 1)
    return torch.stack(values, dim=-1) * valid.unsqueeze(-1)


def _padded_edges(csr, centers, slot):
    valid = slot < csr.counts[centers, None]
    index = csr.offsets[centers, None] + slot
    return csr.perm[index.masked_fill(~valid, 0)], valid


def grouped_geometry(ctx, basis):
    """Pack incidence lists in degree buckets. Periodic images retain their own vectors."""
    incoming = ctx.csr()
    outgoing = receiver_csr(ctx.sender, ctx.num_nodes)
    # Broader buckets on modest graphs reduce the number of small GEMM calls.
    # Large graphs benefit from tighter padding and checkpointed angular factors.
    small = ctx.num_edges < 32768
    grain = 16 if small else 8
    in_bins = (incoming.counts + grain - 1) // grain
    out_bins = (outgoing.counts + grain - 1) // grain
    stride = 1 + (ctx.num_edges + grain - 1) // grain
    buckets = in_bins * stride + out_bins
    order = buckets.argsort()
    labels, counts = torch.unique_consecutive(buckets[order], return_counts=True)
    layout = torch.stack((labels, counts), dim=-1).tolist()
    scaled = ctx.dist / basis.cutoff
    radial = normalized_spherical_bessel(scaled, basis.zeros, basis.normalizer, basis.envelope(scaled))
    unit = ctx.vec / torch.linalg.vector_norm(ctx.vec, dim=-1, keepdim=True).clamp_min(torch.finfo(ctx.vec.dtype).tiny)
    groups = []
    flat_edges = []
    begin = 0
    for label, count in layout:
        centers = order[begin:begin + count]
        begin += count
        in_bin, out_bin = divmod(label, stride)
        if out_bin == 0:
            continue
        in_width, out_width = max(1, in_bin * grain), out_bin * grain
        in_slot = torch.arange(in_width, device=order.device)
        out_slot = torch.arange(out_width, device=order.device)
        # Bound each temporary matrix even for a large batch of identical centers.
        for batch in centers.split(max(1, 1048576 // (in_width * out_width))):
            inc, valid_in = _padded_edges(incoming, batch, in_slot)
            out, valid_out = _padded_edges(outgoing, batch, out_slot)
            valid = valid_out.unsqueeze(2) & valid_in.unsqueeze(1)
            valid = valid & (ctx.receiver[out].unsqueeze(2) != ctx.sender[inc].unsqueeze(1))
            if small:
                angular = _angular(unit[inc], unit[out], valid, basis.num_spherical)
            else:
                angular = checkpoint(_angular, unit[inc], unit[out], valid, basis.num_spherical,
                                     use_reentrant=False, preserve_rng_state=False)
            groups.append(CenterGroup(inc, radial[inc], angular))
            flat_edges.append(out.masked_fill(~valid_out, ctx.num_edges).flatten())
    # Padding sorts last. The first E entries recover the model's original edge order.
    restore = torch.cat(flat_edges).argsort()[:ctx.num_edges]
    return groups, restore


def _contract(x, radial, angular, spherical_weight, output_weight):
    # Project the radial factors before introducing a triplet dimension.
    degrees, frequencies = radial.shape[-2:]
    projected = torch.einsum("nklr,blr->nklb", radial, spherical_weight.reshape(-1, degrees, frequencies))
    # Sum over spherical degree at (outgoing, incoming), then reduce incoming
    # edges by matrix multiplication instead of gathering x for every triplet.
    weights = torch.einsum("nikl,nklb->nibk", angular, projected)
    weighted = torch.bmm(weights.flatten(1, 2), x).unflatten(1, weights.shape[1:3])
    if output_weight.ndim == 3:
        return linear(weighted.flatten(-2), output_weight.flatten(1))
    return (weighted * output_weight.T).sum(-2)


def grouped_message(x, geometry, spherical_weight, output_weight):
    groups, restore = geometry
    parts = []
    for group in groups:
        part = _contract(x[group.incoming], group.radial, group.angular, spherical_weight, output_weight)
        parts.append(part.flatten(0, 1))
    return torch.cat(parts)[restore]
