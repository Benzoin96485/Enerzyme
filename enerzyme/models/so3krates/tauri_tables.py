"""Hermite tables for the frozen Tauri radial filters and first-layer element-pair attention."""
from typing import NamedTuple

import torch
from torch.nn import functional as F

from ..mp.basis.hermite import hermite_coefficients, hermite_values
from ..mp.ops import scatter_sum


class TauriAttentionTables(NamedTuple):
    coefficients: torch.Tensor
    types: torch.Tensor
    values: torch.Tensor
    spacing: float
    radial: tuple[torch.Tensor, ...]
    degrees: tuple[int, ...]

    def messages(self, radius, send, recv, harmonics, cutoff, layout=None):
        send, recv = send.resolve_neg(), recv.resolve_neg()
        pair = self.types[recv] * len(self.values) + self.types[send]
        heads = cutoff[:, None] * hermite_values(radius, self.coefficients, self.spacing, pair)
        inv, ev = heads.chunk(2, dim=-1)
        if layout is not None:
            from .tauri_messages import WeightedMessages
            return WeightedMessages.apply(inv, ev, self.values, self.types[send], recv, harmonics, layout)
        inv = (inv[:, :, None] * self.values[self.types[send]]).flatten(1)
        angular = torch.cat([ev[:, k:k + 1].expand(-1, 2 * degree + 1)
                             for k, degree in enumerate(self.degrees)], dim=-1)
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


def radial_values(radius, coefficients, spacing):
    if radius.is_cuda and radius.dtype == torch.float32:
        from .tauri_radial import RadialFilters
        return RadialFilters.apply(radius, coefficients, spacing)
    return hermite_values(radius, coefficients, spacing)


@torch.no_grad()
def build_attention_tables(model, z, charge, spin, representatives, types):
    # All atoms of a species share the initial features in this fixed molecule.
    # Compute the electronic embedding on the complete system for its normalization.
    x0 = model.initial_features(z, charge, spin)[representatives.resolve_neg()]
    x = model.resid_lambdas[0] * x0 + model.x0_lambdas[0] * x0
    block = model.layers[0].attention
    ids = torch.arange(len(x), device=z.device)
    heads = x.view(len(x), block.inv_heads, block.inv_head_dim)
    qi, ki, values, qe, ke = block._get_qkv(heads, heads, ids, ids)

    # The caller checks that all softened radii lie inside the grid.
    # FP64 preserves the radial force when subtracting nearby knot values.
    intervals = 1024
    spacing = model.cutoff / intervals
    grid = torch.arange(intervals + 1, dtype=torch.float64, device=z.device) * spacing
    k = model.k.double()
    t = torch.exp(-0.944863062918464 * grid[:, None])
    degree = len(k) - 1
    coefficients = model.log_binomial.double().exp()
    basis = coefficients * t**k * (1 - t)**(degree - k)
    # Differentiate the stored coefficients, including their rounding.
    # Use degree - 1 powers instead of dividing by 1-t at the first knot.
    lower = t**k[:-1] * (1 - t)**(degree - 1 - k[:-1])
    derivative = -0.944863062918464 * t * coefficients * (
        k * F.pad(lower, (1, 0)) - (degree - k) * F.pad(lower, (0, 1))
    )

    samples, slopes = [], []
    for filters, query, key, norm in ((block.filter_net_inv, qi, ki, block.att_norm_inv),
                                      (block.filter_net_ev, qe, ke, block.att_norm_ev)):
        radial, dr = _radial_samples(filters, basis, derivative)
        # ev starts at exactly zero, including its contractions on every edge.
        radial = radial + filters.mlp_ev(x.new_zeros(1, block.ev_heads)).double()
        factor = (query[:, None].double() * key[None, :].double()).flatten(0, 1) / norm
        samples.append(torch.einsum("phd,ghd->pgh", factor, radial.reshape(len(grid), query.shape[1], -1)))
        slopes.append(torch.einsum("phd,ghd->pgh", factor, dr.reshape(len(grid), query.shape[1], -1)))
    pair_table = hermite_coefficients(torch.cat(samples, -1), torch.cat(slopes, -1), spacing, x.dtype)
    radial_tables = []
    for layer in model.layers[1:]:
        filters = layer.attention
        inv, di = _radial_samples(filters.filter_net_inv, basis, derivative)
        ev, de = _radial_samples(filters.filter_net_ev, basis, derivative)
        radial_tables.append(hermite_coefficients(
            torch.cat((inv, ev), -1), torch.cat((di, de), -1), spacing, x.dtype
        ))
    return TauriAttentionTables(pair_table, types, values, spacing, tuple(radial_tables), tuple(block.degrees))
