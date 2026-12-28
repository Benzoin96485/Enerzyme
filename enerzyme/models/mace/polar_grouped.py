"""Exact receiver/species reduction for the frozen scalar MACE-POLAR-1-S interaction."""

import torch
from torch.nn import functional as F
from torch.autograd.function import once_differentiable

from ..mp.ops import one_hot
from ..mp.ops.triton_support import resolve_neg
from .polar_product import ScalarProduct, product_tables

import triton
import triton.language as tl


@triton.jit
def _pool(H, Y, OFF, OUT, SPECIES: tl.constexpr, ROWS: tl.constexpr):
    group, m = tl.program_id(0), tl.program_id(1)
    c = tl.arange(0, 64)
    start, end = tl.load(OFF + group), tl.load(OFF + group + 1)
    total = tl.full((ROWS, 64), 0, tl.float64)
    bias = tl.full((ROWS,), 0, tl.float64)
    for base in range(start, end, ROWS):
        edge = base + tl.arange(0, ROWS)
        live = edge < end
        y = tl.load(Y + edge * 16 + m, live, 0.)
        h = tl.load(H + edge[:, None] * 64 + c[None, :], live[:, None], 0.)
        total += y[:, None] * h
        bias += y
    row = (group // SPECIES * 16 + m) * SPECIES + group % SPECIES
    tl.store(OUT + row * 65 + c, tl.sum(total, 0))
    tl.store(OUT + row * 65 + 64, tl.sum(bias, 0))


@triton.jit
def _pool_vjp(H, Y, GROUP, G, DH, DY, N, SPECIES: tl.constexpr, ROWS: tl.constexpr):
    edge = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    live = edge < N
    m, c = tl.arange(0, 16), tl.arange(0, 64)
    group = tl.load(GROUP + edge, live, 0)
    row = (group // SPECIES * 16 * SPECIES + group % SPECIES)[:, None] + m[None, :] * SPECIES
    g = tl.load(G + row[:, :, None] * 65 + c[None, None, :], live[:, None, None], 0.)
    h = tl.load(H + edge[:, None] * 64 + c[None, :], live[:, None], 0.)
    y = tl.load(Y + edge[:, None] * 16 + m[None, :], live[:, None], 0.)
    dh = tl.sum(g * y[:, :, None], 1)
    dy = tl.load(G + row * 65 + 64, live[:, None], 0.) + tl.sum(g * h[:, None, :], 2)
    tl.store(DH + edge[:, None] * 64 + c[None, :], dh, live[:, None])
    tl.store(DY + edge[:, None] * 16 + m[None, :], dy, live[:, None])


class SpeciesMoments(torch.autograd.Function):
    """Sum cutoff harmonics times the 64 hidden channels and their affine bias."""
    @staticmethod
    def forward(ctx, hidden, harmonics, groups, offsets, species):
        """Accumulate species-resolved moments for the grouped polar interaction."""
        hidden, harmonics, groups, offsets = resolve_neg(hidden, harmonics, groups, offsets, contiguous=True)
        n_groups = offsets.numel() - 1
        moments = hidden.new_empty(n_groups // species, 16, species * 65)
        if n_groups:
            with torch.cuda.device_of(hidden):
                _pool[(n_groups, 16)](hidden, harmonics, offsets, moments, species, 16)
        ctx.save_for_backward(hidden, harmonics, groups)
        ctx.species = species
        return moments

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        hidden, harmonics, groups = resolve_neg(*ctx.saved_tensors, contiguous=True)
        dh, dy = torch.empty_like(hidden), torch.empty_like(harmonics)
        if len(groups):
            with torch.cuda.device_of(hidden):
                _pool_vjp[(triton.cdiv(len(groups), 4),)](
                    hidden, harmonics, groups, grad.resolve_neg().contiguous(), dh, dy, len(groups), ctx.species, 4)
        return dh, dy, None, None, None


def _species_bias(linear, sources, targets):
    radial, source, target = linear.weight.split((8, 512, 512), dim=1)
    pairs = F.linear(sources, source)[:, None] + F.linear(targets, target, linear.bias)[None, :]
    return radial.contiguous(), pairs.flatten(0, 1)


def _product_readout(model):
    contraction = model.product.symmetric_contractions.contractions[0]
    tensors = (contraction.weights_max, *contraction.weights,
               *(contraction.U_tensors(i) for i in range(1, 4)))
    key = tuple((id(t), t._version, t.dtype, t.device) for t in tensors)
    if key != model._cubic_key:
        model._cubic_pairs, model._cubic_weights = product_tables(contraction)
        model._cubic_key = key
    pairs, weights = model._cubic_pairs, model._cubic_weights

    def readout(features, skip):
        return model.product.linear(ScalarProduct.apply(features, pairs, weights)) + skip

    return readout


def grouped_features(model, ids, send, recv, sh, radial, cutoff):
    """The sole local interaction takes element embeddings as its node input."""
    from .polar_1s import recompute

    species, types = torch.unique(ids, sorted=True, return_inverse=True)
    count = species.numel()
    attrs = one_hot(species, model.atomic_numbers.numel(), radial.dtype)
    x = model.embed(attrs)
    block = model.interaction
    readout = _product_readout(model)
    nodes, skip = block.linear_up(x), block.skip_tp(x)
    res = block.linear_res(nodes)
    sources, targets = block.source_embedding(attrs), block.target_embedding(attrs)
    net, density = block.conv_tp_weights.net, block.density_fn.net
    rw, pair_bias = _species_bias(net[0], sources, targets)
    dw, density_bias = _species_bias(density[0], sources, targets)
    hidden_layers, density_layers = list(net)[1:-1], list(density)[1:]
    last = net[-1]
    # One 512-channel scalar input per species. Each degree contributes its
    # own 512 filters to the scalar × harmonic tensor product.
    weights = torch.cat((last.weight, last.bias[:, None]), dim=1).reshape(4, 512, 65)
    projection = (weights[:, :, None, :] * nodes.T[None, :, :, None]).flatten(2)
    group, order = (recv * count + types[send]).sort()
    offsets = torch.searchsorted(group, torch.arange(len(ids) * count + 1, device=ids.device)).int()
    pair = (group % count) * count + types[recv[order]]
    sh, radial, cutoff = sh[order], radial[order], cutoff[order]
    tile = model.grouped_rows
    boundaries = offsets[::tile * count].tolist() + [len(send)]

    def local(rad, cut, harmonic, key, ends, pairs, atom_types):
        hidden = F.linear(rad, rw) + pair_bias[pairs]
        for layer in hidden_layers:
            hidden = layer(hidden)
        rho = F.linear(rad, dw) + density_bias[pairs]
        for layer in density_layers:
            rho = layer(rho)
        rho = cut * torch.tanh(rho.square())
        summed = rho.new_zeros(len(atom_types), 1).index_add_(0, key.long() // count, rho)
        moments = SpeciesMoments.apply(hidden, harmonic * cut, key, ends, count)
        parts = []
        for ell in range(4):
            projected = F.linear(moments[:, ell**2:(ell + 1)**2], projection[ell])
            parts.append(projected.transpose(1, 2).flatten(1))
        h = block.linear_1(torch.cat(parts, dim=1)) / (block.alpha + block.beta * summed) + res[atom_types]
        feat = block.reshape(block.linear_2(block.gate(h)))
        return readout(feat, skip[atom_types])

    result = []
    for i, start in enumerate(range(0, len(ids), tile)):
        stop = min(start + tile, len(ids))
        left, right = boundaries[i:i + 2]
        edges = slice(left, right)
        key = (group[edges] - start * count).int()
        ends = offsets[start * count:stop * count + 1] - left
        result.append(recompute(local, radial[edges], cutoff[edges], sh[edges], key, ends,
                                pair[edges], types[start:stop]))
    return torch.cat(result)
