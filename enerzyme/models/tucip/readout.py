"""Per-step invariant deltas, molecular cloud pairs and nuclear repulsion."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from ..mp.head import Head
from ..mp.ops import batch_size_from_counts, scatter_sum
from ..mp.ops.gaussian import adjugate, gaussian_coulomb as erf_kernel
from ..mp.basis.envelope import c3_cutoff_envelope
from ..mp.nn.field_norm import BiasFreeRMSNorm, PerIrrepO3RMSNorm
from .geometry import BlockInvariantRMSNorm, cat, dot


CORDERO_R_COV: dict[int, float] = {
    1: 0.31,
    6: 0.76,
    7: 0.71,
    8: 0.66,
    9: 0.57,
    15: 1.07,
    16: 1.05,
    17: 1.02,
    35: 1.2,
    53: 1.39,
}


def geometry(mu, mu0, shape):
    trace = shape.diagonal(dim1=1, dim2=2).sum(-1)
    _, det = adjugate(shape)
    return torch.stack((trace, det.log(), (mu - mu0).square().sum(-1)), -1)


def norms(v, q):
    return (dot(v, v, 1) + 1e-8).sqrt(), (dot(q, q, (1, 2)) + 1e-8).sqrt()


def dense_cloud_energy(mu, variance, q, c, group, roles):
    """Share symmetric Gaussian pair energies via tiled channel Gram matrices."""
    ids = torch.arange(len(group), device=group.device) // roles
    rows = []
    for start in range(0, len(mu), 512):
        part = slice(start, start + 512)
        same = group[part, None] == group[None, :]
        distinct = ids[part, None] != ids[None, :]
        d2 = (mu[part, None] - mu[None, :]).square().sum(-1)
        var = variance[part, None] + variance[None, :]
        coul = erf_kernel(d2, torch.rsqrt(2 * var))
        disp = (d2**3 + (3 + var.sqrt()) ** 6).reciprocal()
        energy = (q[part] @ q.T) * coul - (c[part] @ c.T) * disp
        rows.append(energy.masked_fill(~(same & distinct), 0).sum(-1))
    return 0.5 * torch.cat(rows)


def molecular_pairs(group, roles=1):
    """Stream the upper triangle, excluding identical owners when roles > 1."""
    ids = torch.arange(len(group), device=group.device)
    for start in range(0, len(group), 512):
        rows = ids[start : start + 512, None]
        valid = rows // roles < ids[None, :] // roles
        valid = valid & (group[start : start + 512, None] == group[None, :])
        i, j = torch.where(valid)
        yield i + start, j


def share_pair(energy, i, j, pair):
    half = 0.5 * pair
    return energy.index_add(0, i, half).index_add(0, j, half)


class DirectForceHead(nn.Module):
    def __init__(
        self,
        state_dim: int,
        hidden_dim: int,
        num_vec_channels: int,
        num_quad_channels: int,
    ):
        super().__init__()
        total_vec = num_vec_channels + num_quad_channels + 1
        self.scalar_gate = nn.Sequential(
            nn.Linear(state_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, total_vec),
        )
        self.vec_proj = nn.Linear(total_vec, 1, bias=False)

    def forward(
        self,
        splat_state: torch.Tensor,
        V: torch.Tensor,
        Q: torch.Tensor,
        disp_vec: torch.Tensor,
        n_atoms: int,
        k_splats_per_atom: int,
    ) -> torch.Tensor:
        gates = self.scalar_gate(splat_state).unsqueeze(-2)
        q_disp = torch.sum(Q * disp_vec[:, None, :, None], dim=-2)
        vec_features = cat([V, q_disp, disp_vec.unsqueeze(-1)])
        splat_forces = self.vec_proj(vec_features * gates).squeeze(-1)
        return splat_forces.view(n_atoms, k_splats_per_atom, 3).sum(dim=1)


class CloudReadout(Head):
    input_fields = ("N",)
    output_fields = ("Ea",)
    needs_taps = True

    def __init__(
        self,
        hidden_dim,
        num_vec_channels,
        num_quad_channels,
        num_layers,
        k_bond_splats,
        long_range,
        exclude_intra_atom_lr,
        num_lr_channels,
        readout_linear_mix,
        covalent_core,
        core_alpha_sr,
        core_scale,
        r0,
        energy_mean,
        energy_std,
        per_element_ref,
        max_z,
        direct_forces,
    ):
        super().__init__()
        self.roles = 1 + k_bond_splats
        self.r0 = r0
        self.long_range = bool(long_range)
        self.exclude_intra_atom_lr = bool(exclude_intra_atom_lr)
        self.readout_linear_mix = float(readout_linear_mix)
        self.covalent_core = bool(covalent_core)
        self.core_alpha_sr = float(core_alpha_sr)
        self.core_scale = float(core_scale)
        self.num_lr_channels = num_lr_channels
        self.direct_forces = bool(direct_forces)
        layer_inv_dim = hidden_dim + 3 + num_vec_channels + num_quad_channels
        self.inter_norms = nn.ModuleList(
            [
                BlockInvariantRMSNorm(
                    hidden_dim,
                    num_vec_channels,
                    num_quad_channels,
                    linear_mix=readout_linear_mix,
                )
                for _ in range(num_layers)
            ]
        )
        self.inter_readouts = nn.ModuleList(
            [nn.Linear(layer_inv_dim, 1, bias=False) for _ in range(num_layers)]
        )
        for lin in self.inter_readouts:
            nn.init.normal_(lin.weight, mean=0.0, std=0.003)
        self.final_norm = PerIrrepO3RMSNorm(
            hidden_dim,
            num_vec_channels,
            num_quad_channels,
            linear_mix=readout_linear_mix,
        )
        self.final_geom_norm = BiasFreeRMSNorm(
            3, eps=0.0001, linear_mix=max(readout_linear_mix, 0.25)
        )
        self.delta_h_norm = BiasFreeRMSNorm(hidden_dim, linear_mix=readout_linear_mix)
        final_state_dim = hidden_dim + layer_inv_dim
        self.energy_gv = nn.Linear(final_state_dim, 2 * hidden_dim)
        self.energy_out = nn.Linear(hidden_dim, 1)
        nn.init.normal_(self.energy_out.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.energy_out.bias)
        if self.long_range:
            dh = hidden_dim // 2
            self.lr_norm = BiasFreeRMSNorm(
                final_state_dim, linear_mix=readout_linear_mix
            )
            self.lr_head = nn.Sequential(
                nn.Linear(final_state_dim, dh),
                nn.SiLU(),
                nn.Linear(dh, 2 * num_lr_channels),
            )
            nn.init.normal_(self.lr_head[-1].weight, mean=0.0, std=0.25)
            nn.init.zeros_(self.lr_head[-1].bias)
            self.lr_elec_scale = nn.Parameter(torch.full((num_lr_channels,), -1.2))
            self.lr_disp_scale = nn.Parameter(torch.full((num_lr_channels,), -1.5))
        self.direct_force_head = DirectForceHead(
            state_dim=final_state_dim,
            hidden_dim=hidden_dim,
            num_vec_channels=num_vec_channels,
            num_quad_channels=num_quad_channels,
        )
        self.direct_force_head.requires_grad_(self.direct_forces)
        if direct_forces:
            self.output_fields = ("Ea", "Fa")
        rcov_table = torch.full((max_z,), 0.75, dtype=torch.float32)
        for zk, rv in CORDERO_R_COV.items():
            if 0 <= zk < max_z:
                rcov_table[zk] = float(rv)
        self.register_buffer("rcov_table", rcov_table)
        self.register_buffer(
            "energy_mean", torch.tensor(float(energy_mean), dtype=torch.float64)
        )
        self.register_buffer(
            "energy_std", torch.tensor(float(energy_std), dtype=torch.float64)
        )
        elem_table = torch.zeros(max_z, dtype=torch.float64)
        if per_element_ref is not None:
            for z_val, ref_e in per_element_ref.items():
                if 0 <= int(z_val) < max_z:
                    elem_table[int(z_val)] = float(ref_e)
        self.register_buffer("per_element_ref", elem_table)
        self.energy_bias = nn.Parameter(torch.zeros(1))

    def project_tap(self, state, ctx, index):
        v, q, mu, shape = state.equi
        return cat(
            [
                state.scalar,
                geometry(mu, ctx.cache["cloud_fixed"][1], shape),
                *norms(v, q),
            ]
        )

    def long_range_terms(self, final, mu, shape, group, counts, pairs):
        q, c = self.lr_head(self.lr_norm(final)).chunk(2, -1)
        q = q / math.sqrt(self.num_lr_channels)
        mean = (
            scatter_sum(q, group, len(counts))
            / (counts * self.roles).clamp_min(1)[:, None]
        )
        q = (q - mean.index_select(0, group)) * F.softplus(self.lr_elec_scale).sqrt()
        c = (
            F.softplus(c)
            / math.sqrt(self.num_lr_channels)
            * F.softplus(self.lr_disp_scale).sqrt()
        )
        variance = shape.diagonal(dim1=1, dim2=2).mean(-1)
        if pairs is None:
            energy = dense_cloud_energy(
                mu,
                variance,
                q,
                c,
                group,
                self.roles if self.exclude_intra_atom_lr else 1,
            )
            return energy.view(-1, self.roles).sum(-1) / self.roles**2
        energy = mu.new_zeros(len(mu))
        for i, j in pairs:
            d2 = (mu[i] - mu[j]).square().sum(-1)
            var = variance[i] + variance[j]
            coul = erf_kernel(d2, torch.rsqrt(2 * var))
            disp = (d2**3 + (3 + var.sqrt()) ** 6).reciprocal()
            pair = dot(q[i], q[j]) * coul - dot(c[i], c[j]) * disp
            energy = share_pair(energy, i, j, pair)
        return energy.view(-1, self.roles).sum(-1) / self.roles**2

    def repulsion(self, pos, z, pairs):
        energy = pos.new_zeros(len(pos))
        rc = self.rcov_table[z]
        for i, j in pairs:
            r_cut = self.core_alpha_sr * (rc[i] + rc[j])
            d_soft = ((pos[i] - pos[j]).square().sum(-1) + self.r0**2).sqrt()
            zi, zj = z[i].to(pos.dtype).clamp_min(1), z[j].to(pos.dtype).clamp_min(1)
            a_ij = 2.0 * 0.8854 * 0.52917721 / (zi.pow(0.23) + zj.pow(0.23))
            x = d_soft / a_ij
            phi = (
                0.1818 * torch.exp(-3.2 * x)
                + 0.5099 * torch.exp(-0.9423 * x)
                + 0.2802 * torch.exp(-0.4029 * x)
                + 0.02817 * torch.exp(-0.2016 * x)
            )
            env = c3_cutoff_envelope(d_soft / r_cut)
            e_pair_ev = 14.399645 * self.core_scale * (zi * zj / d_soft) * phi * env
            energy = share_pair(energy, i, j, e_pair_ev)
        return energy / self.energy_std.to(pos.dtype).clamp_min(1e-6)

    def forward(self, state, ctx, taps, inputs):
        if not torch.is_tensor(taps[0]):
            taps = [self.project_tap(t, ctx, i) for i, t in enumerate(taps)]
        v, q, mu, shape = state.equi
        mu0 = ctx.cache["cloud_fixed"][1]
        h, v, q = self.final_norm(state.scalar, v, q)
        h0 = taps[0][:, : h.size(-1)]
        final = cat(
            [
                self.delta_h_norm(state.scalar - h0),
                h,
                self.final_geom_norm(geometry(mu, mu0, shape)),
                *norms(v, q),
            ]
        )
        gate, value = self.energy_gv(final).chunk(2, -1)
        local = self.energy_out(F.silu(gate) * value)
        for i, (norm, read) in enumerate(zip(self.inter_norms, self.inter_readouts)):
            local = local + read(norm(taps[i + 1] - taps[i]))
        group = ctx.batch[:: self.roles]
        counts = scatter_sum(
            mu.new_ones(len(group)), group, batch_size_from_counts(inputs.get("N"))
        )
        size = counts.index_select(0, group)
        z = inputs["Za"].long().reshape(-1)
        energy = local.reshape(-1, self.roles).mean(-1) + self.energy_bias / size
        prepared = inputs.get("_prepared_topology")
        if self.long_range:
            pairs = (
                prepared[2]
                if prepared is not None
                else molecular_pairs(
                    ctx.batch, self.roles if self.exclude_intra_atom_lr else 1
                )
            )
            energy = energy + self.long_range_terms(
                final, mu, shape, ctx.batch, counts, pairs
            )
        if self.covalent_core and self.core_scale:
            pairs = prepared[3] if prepared is not None else molecular_pairs(group)
            energy = energy + self.repulsion(inputs["Ra"], z, pairs)
        # Split the per-molecule offset evenly. EnergyReduce owns the atom sum.
        ea = (
            energy * self.energy_std + self.energy_mean / size + self.per_element_ref[z]
        )
        output = {"Ea": ea.to(mu.dtype)}
        if self.direct_forces:
            output["Fa"] = (
                self.direct_force_head(final, v, q, mu - mu0, len(z), self.roles)
                * self.energy_std
            )
        return output
