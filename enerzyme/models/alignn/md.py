"""Stream ALIGNN line-graph messages and their coordinate derivatives in MD."""
from functools import partial
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.modules import module as nn_module
from torch.utils.checkpoint import checkpoint

from ..mp.basis.radial import gaussian_expansion
from ..mp.block import FnBlock
from ..mp.graph import _OPPOSITE_TOL, receiver_csr
from ..mp.head import FeatureHead
from ..mp.nn.md_kernels import md_cuda_enabled
from .interaction import ALIGNNConv, EdgeGatedGraphConv, FeatureMLP, _apply_norm


def use_line_tiles(core, ctx):
    if (ctx.num_edges < 2048 or not md_cuda_enabled(ctx.vec) or core.training
            or not core.alignn_layers
            or type(core.head) is not FeatureHead or core.head.source != "scalar" or core.head.equi_field
            or nn_module._global_forward_hooks or nn_module._global_forward_pre_hooks
            or nn_module._global_backward_hooks or nn_module._global_backward_pre_hooks):
        return False
    # Streaming skips the unused final angles and calls the edge projections
    # separately. Keep module observation and non-pointwise custom layers on
    # the original explicit path.
    from .stages import ALIGNNEmbed, alignn_step, gcn_step
    plain = (ALIGNNEmbed, FeatureHead, FnBlock, ALIGNNConv, EdgeGatedGraphConv, FeatureMLP,
             nn.Sequential, nn.Linear, nn.LayerNorm, nn.BatchNorm1d)
    if any(block._fn not in (alignn_step, gcn_step) for block in core.blocks if type(block) is FnBlock):
        return False
    # Bound FX programs are parameter-free and skipped in the tiled path.
    programs = {getattr(core.embed, "fn", None)}
    programs.update(getattr(b.module, "fn", None) for b in core.blocks if type(b) is FnBlock)
    return all((type(m) in plain or (m in programs and isinstance(m, torch.fx.GraphModule)))
               and not m.training and m._compiled_call_impl is None
               and "forward" not in vars(m) and not (m._forward_hooks or m._forward_pre_hooks
               or m._backward_hooks or m._backward_pre_hooks)
               and (type(m) is not nn.BatchNorm1d or m.running_mean is not None)
               for root in (core.embed, *core.blocks, core.head) for m in root.modules())


class _Tile(NamedTuple):
    incoming: slice
    outgoing: slice
    pairs: int


def _tile_ranges(degrees, limit):
    """Pack contiguous central atoms. Split high-degree stars along outgoing bonds."""
    tiles = []
    in_pos = out_pos = in_start = out_start = count = 0

    def flush():
        if out_pos > out_start:
            tiles.append(_Tile(slice(in_start, in_pos), slice(out_start, out_pos), count))

    for n_in, n_out in degrees:
        pairs = n_in * n_out
        if count and count + pairs > limit:
            flush()
            in_start, out_start, count = in_pos, out_pos, 0
        if pairs > limit:
            # No other central atom shares the edges entering this star.
            if out_pos > out_start:
                flush()
            step = max(1, limit // n_in)
            for offset in range(0, n_out, step):
                stop = min(n_out, offset + step)
                tiles.append(_Tile(slice(in_pos, in_pos + n_in), slice(out_pos + offset, out_pos + stop),
                                   n_in * (stop - offset)))
            in_start, out_start = in_pos + n_in, out_pos + n_out
            count = 0
        else:
            count += pairs
        in_pos += n_in
        out_pos += n_out
    flush()
    return tiles


class _SegmentSum(torch.autograd.Function):
    @staticmethod
    def forward(ctx, values, rows, counts):
        # Only the row map is needed by a sum's adjoint. The generic segment
        # reduction retains the full pair-by-channel input for other reducers.
        ctx.save_for_backward(rows)
        return torch.segment_reduce(values, "sum", lengths=counts)

    @staticmethod
    def backward(ctx, derivative):
        rows, = ctx.saved_tensors
        return derivative.index_select(0, rows), None, None


def _aggregate(embed, layers, size, offsets, counts, endpoints, v_in, v_out, len_in, len_out, neighbor, *projections):
    """Reduce complete, destination-sorted sets of paths without storing the angles."""
    if not size:
        return v_out.new_zeros((v_out.shape[0], neighbor.shape[1]))
    rows = torch.arange(counts.numel(), device=counts.device)
    dst = torch.repeat_interleave(rows, counts, output_size=size)
    within_row = torch.arange(size, device=counts.device) - (counts.cumsum(0) - counts)[dst]
    src = offsets[dst] + within_row
    if endpoints is not None:
        # A return to a different periodic image remains an admissible path.
        atom_in, atom_out = endpoints
        gap = (v_in[src].detach() + v_out[dst].detach()).abs().amax(-1)
        keep = (atom_in[src] != atom_out[dst]) | (gap > _OPPOSITE_TOL)
        src, dst = src[keep], dst[keep]
        counts = torch.bincount(dst, minlength=counts.numel())
        if not src.numel():
            return v_out.new_zeros((v_out.shape[0], neighbor.shape[1]))
    left, right = v_in[src], v_out[dst]
    denom = len_in[src] * len_out[dst]
    cosine = (-(left * right).sum(-1) / denom).clamp(-1.0, 1.0)
    expanded = gaussian_expansion(cosine, embed.angle_centers, embed.angle_coeff)
    angle = embed.angle_mlp(expanded)
    for i, layer in enumerate(layers):
        message = projections[2 * i][src] + projections[2 * i + 1][dst] + layer.edge_gate(angle)
        if i + 1 < len(layers):
            update = F.silu(_apply_norm(layer.norm_edges, message))
            angle = angle + update if layer.residual else update
    gate = message.sigmoid()
    gate_sum = _SegmentSum.apply(gate, dst, counts)
    total = _SegmentSum.apply(neighbor[src] * gate, dst, counts)
    return total / (gate_sum + layers[-1].gate_eps)


class LineGraphTiles:
    """A directed bond participates in two stars, once incoming and once outgoing.

    Each line-graph edge belongs to just one star. Earlier angle states can
    therefore be reconstructed from the initial geometry and the earlier
    bond projections in that star, including during the coordinate backward.
    """

    def __init__(self, ctx, embed, pair_limit=None):
        self.embed = embed
        incoming = ctx.csr()
        outgoing = receiver_csr(ctx.sender, ctx.num_nodes)
        degrees = torch.stack((incoming.counts, outgoing.counts), 1).tolist()
        if pair_limit is None:
            # Bound the largest temporary pair-by-channel tensor to 64 MiB.
            width = max(embed.angle_centers.numel(), *(m.linear.out_features for m in embed.angle_mlp))
            pair_limit = max(1, (64 << 20) // (width * ctx.vec.element_size()))
        tiles = _tile_ranges(degrees, pair_limit)
        self.in_perm = torch.cat([incoming.perm[t.incoming] for t in tiles])
        self.out_perm = outgoing.perm
        self.restore = torch.empty_like(outgoing.perm)
        self.restore[outgoing.perm] = torch.arange(ctx.num_edges, device=ctx.sender.device)
        self.in_sizes = [t.incoming.stop - t.incoming.start for t in tiles]
        self.out_sizes = [t.outgoing.stop - t.outgoing.start for t in tiles]
        owner = ctx.sender[outgoing.perm]
        offsets = incoming.offsets[owner]
        counts = incoming.counts[owner]
        v_in = ctx.vec[self.in_perm].split(self.in_sizes)
        v_out = ctx.vec[self.out_perm].split(self.out_sizes)
        length = ctx.vec.norm(dim=-1).clamp_min(1e-12)
        len_in = length[self.in_perm].split(self.in_sizes)
        len_out = length[self.out_perm].split(self.out_sizes)
        endpoints = [None] * len(tiles)
        if not embed.backtracking:
            endpoints = zip(ctx.sender[self.in_perm].split(self.in_sizes),
                            ctx.receiver[self.out_perm].split(self.out_sizes))
        self.geometry = [(t.pairs, offsets[t.outgoing] - t.incoming.start, counts[t.outgoing],
                          atoms, left, right, l_in, l_out)
                         for t, atoms, left, right, l_in, l_out in zip(tiles, endpoints, v_in, v_out, len_in, len_out)]
        self.layers = []
        self.gates = []

    def update(self, layer, bond):
        self.layers.append(layer)
        self.gates.append(layer.src_gate(bond)[self.in_perm].split(self.in_sizes))
        self.gates.append(layer.dst_gate(bond)[self.out_perm].split(self.out_sizes))
        neighbor = layer.dst_update(bond)[self.in_perm].split(self.in_sizes)
        # Each sorted bond array is split once for all the tiles. Its backward
        # concatenates tile gradients once, without allocating an edge-wide
        # zero gradient per tile.
        aggregate = partial(_aggregate, self.embed, tuple(self.layers))
        chunks = [checkpoint(aggregate, *geometry, other, *gates, use_reentrant=False,
                             preserve_rng_state=False)
                  for geometry, other, gates in zip(self.geometry, neighbor, zip(*self.gates))]
        update = layer.src_update(bond) + torch.cat(chunks)[self.restore]
        update = F.silu(_apply_norm(layer.norm_nodes, update))
        return bond + update if layer.residual else update
