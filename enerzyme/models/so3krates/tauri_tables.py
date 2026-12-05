"""Hermite tables for the frozen Tauri radial filters and first-layer element-pair attention."""
import math
from typing import NamedTuple

import torch
from torch.nn import functional as F

from ..mp.ops import scatter_sum


class TauriAttentionTables(NamedTuple):
    coefficients: torch.Tensor
    types: torch.Tensor
    values: torch.Tensor
    spacing: float
    radial: tuple[torch.Tensor, ...]

    def messages(self, radius, send, recv, harmonics, cutoff, layout=None):
        coordinate = radius / self.spacing
        intervals = self.coefficients.shape[1]
        index = coordinate.long().clamp(0, intervals - 1)
        t = (coordinate - index)[:, None]
        pair = self.types[recv] * len(self.values) + self.types[send]
        c0, c1, c2, c3 = self.coefficients[pair, index].unbind(1)
        heads = cutoff[:, None] * (c0 + t * (c1 + t * (c2 + t * c3)))
        inv, ev = heads.chunk(2, dim=-1)
        if layout is not None:
            from .tauri_messages import WeightedMessages
            return WeightedMessages.apply(inv, ev, self.values, self.types[send], recv, harmonics, layout)
        inv = (inv[:, :, None] * self.values[self.types[send]]).flatten(1)
        angular = torch.cat([ev[:, k:k + 1].expand(-1, 2 * degree + 1)
                             for k, degree in enumerate((1, 2, 3, 4))], dim=-1)
        size = len(self.types)
        return scatter_sum(inv, recv, dim=0, dim_size=size), scatter_sum(angular * harmonics, recv, dim=0, dim_size=size)


def _radial_samples(filters, basis, derivative):
    first, _, last = filters.mlp_rbf
    first_bias = None if first.bias is None else first.bias.double()
    last_bias = None if last.bias is None else last.bias.double()
    pre = F.linear(basis, first.weight.double(), first_bias)
    radial = F.linear(F.silu(pre), last.weight.double(), last_bias)
    sigmoid = pre.sigmoid()
    dsilu = sigmoid * (1 + pre * (1 - sigmoid))
    slope = F.linear(F.linear(derivative, first.weight.double()) * dsilu, last.weight.double())
    return radial, slope


def _coefficients(samples, slopes, spacing, dtype):
    # Input dimensions are [..., grid, channel].
    dy = samples[..., 1:, :] - samples[..., :-1, :]
    left = slopes[..., :-1, :] * spacing
    right = slopes[..., 1:, :] * spacing
    return torch.stack((samples[..., :-1, :], left, 3 * dy - 2 * left - right,
                        left + right - 2 * dy), dim=-2).to(dtype).contiguous()


def radial_values(radius, coefficients, spacing):
    if radius.is_cuda and radius.dtype == torch.float32:
        from .tauri_radial import RadialFilters
        return RadialFilters.apply(radius, coefficients, spacing)
    coordinate = radius / spacing
    index = coordinate.long().clamp(0, len(coefficients) - 1)
    t = (coordinate - index)[:, None]
    c0, c1, c2, c3 = coefficients[index].unbind(1)
    return c0 + t * (c1 + t * (c2 + t * c3))


@torch.no_grad()
def build_attention_tables(model, z, charge, spin, representatives, types):
    # All atoms of a species share the initial features in this fixed molecule.
    # Compute the electronic embedding on the complete system for its normalization.
    x0 = model.initial_features(z, charge, spin)[representatives]
    x = model.resid_lambdas[0] * x0 + model.x0_lambdas[0] * x0
    block = model.layers[0].attention
    ids = torch.arange(len(x), device=z.device)
    heads = x.view(len(x), block.inv_heads, block.inv_head_dim)
    qi, ki, values, qe, ke = block._get_qkv(heads, heads, ids, ids)

    # The release has r_min < 1.3 Å and a 4.5 Å cutoff; all softened radii
    # lie inside this interval. Use FP64 for the polynomial coefficients so
    # that subtracting nearby knot values preserves the radial force.
    intervals = 1024
    spacing = model.cutoff / intervals
    grid = torch.arange(intervals + 1, dtype=torch.float64, device=z.device) * spacing
    k = model.k.double()
    t = torch.exp(-0.944863062918464 * grid[:, None])
    basis = model.log_binomial.double().exp() * t**k * (1 - t)**(31 - k)
    k30 = k[:-1]
    choose30 = grid.new_tensor([math.comb(30, j) for j in range(31)])
    b30 = choose30 * t**k30 * (1 - t)**(30 - k30)
    derivative = -0.944863062918464 * t * 31 * (F.pad(b30, (1, 0)) - F.pad(b30, (0, 1)))

    samples, slopes = [], []
    for filters, query, key, norm in ((block.filter_net_inv, qi, ki, block.att_norm_inv),
                                      (block.filter_net_ev, qe, ke, block.att_norm_ev)):
        radial, dr = _radial_samples(filters, basis, derivative)
        # ev starts at exactly zero, including its contractions on every edge.
        radial = radial + filters.mlp_ev(x.new_zeros(1, 4)).double()
        factor = (query[:, None].double() * key[None, :].double()).flatten(0, 1) / norm
        samples.append(torch.einsum("phd,ghd->pgh", factor, radial.reshape(len(grid), 4, -1)))
        slopes.append(torch.einsum("phd,ghd->pgh", factor, dr.reshape(len(grid), 4, -1)))
    pair_table = _coefficients(torch.cat(samples, -1), torch.cat(slopes, -1), spacing, x.dtype)
    radial_tables = []
    for layer in model.layers[1:]:
        filters = layer.attention
        inv, di = _radial_samples(filters.filter_net_inv, basis, derivative)
        ev, de = _radial_samples(filters.filter_net_ev, basis, derivative)
        radial_tables.append(_coefficients(torch.cat((inv, ev), -1), torch.cat((di, de), -1),
                                           spacing, x.dtype))
    return TauriAttentionTables(pair_table, types, values, spacing, tuple(radial_tables))
