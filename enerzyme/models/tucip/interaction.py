"""Sparse Cartesian cloud interactions, shared by eager blocks and recipe FX.

The displacement points from the sender to the receiver, as in TUCIP.
Tensor layouts are [M,3,V], [M,3,3,Q], and [E,3,B] for the polar edge memory.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

from ..mp.block import BlockState
from ..mp.basis.hybrid import HybridExpSincRBF
from ..mp.ops.cartesian_messages import cartesian_sum, pair_moments, polar_update
from ..mp.ops.csr import anchored_weights, edge_swiglu, head_columns
from ..mp.ops.gaussian import gaussian_overlap, gaussian_shells
from ..mp.ops.sites import site_step
from ..mp.equivariant.cartesian import symmetric_traceless as sym_traceless
from ..mp.nn.field_norm import BiasFreeRMSNorm, PerIrrepO3RMSNorm
from .geometry import cat, covariance, dot


def message_banks(scalar, vector, quadrupole, memory):
    return ((scalar,), (vector,) * 4 + (memory,), (quadrupole,) * 3 + (memory,))


class CloudBlock(nn.Module):
    precision_fields = ("cache",)

    def __init__(
        self,
        hidden_dim: int = 196,
        num_vec_channels: int = 72,
        num_quad_channels: int = 32,
        d_edge: int = 64,
        d_bond_vec: int = 16,
        d_edge_vec: int = 24,
        d_edge_quad: int = 16,
        num_radial: int = 32,
        num_fourier_shells: int = 8,
        num_torsion: int = 16,
        num_heads: int = 4,
        r_max: float = 5.5,
        r0: float = 0.06,
        r0_intra: float = 0.25,
        k_bond_splats: int = 1,
        s_min: float = 0.2,
        max_shift: float = 0.5,
        overlap_features: bool = True,
        anisotropic: bool = True,
        d_ffn: int = 201,
        dropout: float = 0.0,
        use_edge_8shell: bool = True,
        use_4body_triple: bool = True,
    ):
        super().__init__()
        self.dropout = float(dropout)
        self.d_s = hidden_dim
        self.d_v = num_vec_channels
        self.d_q = num_quad_channels
        self.d_edge = d_edge
        self.d_bv = d_bond_vec
        self.d_ev = d_edge_vec
        self.d_eq = d_edge_quad
        self.num_shells = num_fourier_shells
        self.num_torsion = num_torsion
        self.num_heads = num_heads
        self.r_max = r_max
        self.r0 = r0
        self.r0_intra = float(r0_intra)
        self.n_roles = 1 + int(k_bond_splats)
        self.s_min = s_min
        self.max_shift = max_shift
        self.overlap_features = bool(overlap_features)
        self.use_edge_8shell = bool(use_edge_8shell)
        self.use_4body_triple = bool(use_4body_triple)
        self.anisotropic = bool(anisotropic)
        self.norm1 = PerIrrepO3RMSNorm(hidden_dim, num_vec_channels, num_quad_channels)
        self.edge_norm = BiasFreeRMSNorm(d_edge)
        self.bond_vec_norm = BiasFreeRMSNorm(d_bond_vec, eps=1e-4)
        self.rbf = HybridExpSincRBF(num_radial=num_radial, r_max=r_max, r0=r0)
        init_tau = torch.logspace(math.log10(0.35), math.log10(5.5), num_fourier_shells)
        self.log_tau_shells = nn.Parameter(
            torch.log(init_tau), requires_grad=self.use_edge_8shell
        )
        init_decay = torch.linspace(1.2, 0.05, num_heads)
        self.raw_head_decay = nn.Parameter(torch.log(torch.expm1(init_decay)))
        self.v_edge_all = nn.Linear(
            num_vec_channels,
            4 * num_torsion + 2 * d_bond_vec + num_fourier_shells + d_edge_vec,
            bias=False,
        )
        self.q_edge_all = nn.Linear(
            num_quad_channels, 2 * d_edge_quad + num_fourier_shells, bias=False
        )
        overlap_dim = 6 if self.overlap_features else 0
        shell_dim = 3 * num_fourier_shells if self.use_edge_8shell else 0
        triple_dim = num_torsion if self.use_4body_triple else 0
        e_geom_dim = (
            overlap_dim
            + num_radial
            + shell_dim
            + 3 * num_torsion
            + triple_dim
            + 5 * d_edge_quad
            + 4 * d_bond_vec
        )
        edge_cat_dim = d_edge + e_geom_dim
        self.htr_edge_gv = nn.Linear(edge_cat_dim, 2 * d_edge)
        self.htr_node_gv = nn.Linear(hidden_dim, 4 * d_edge, bias=False)
        self.htr_out = nn.Linear(d_edge, d_edge)
        nn.init.normal_(self.htr_out.weight, std=0.02)
        nn.init.zeros_(self.htr_out.bias)
        self.htr_b_gate = nn.Linear(edge_cat_dim, 4 * d_bond_vec)
        self.htr_b_out = nn.Linear(4 * d_bond_vec, d_bond_vec, bias=False)
        nn.init.normal_(self.htr_b_out.weight, std=0.02)
        self.node_qkv = nn.Linear(hidden_dim, 3 * hidden_dim, bias=False)
        self.attn_edge_proj = nn.Linear(edge_cat_dim, num_heads)
        self.attn_self_bias = nn.Linear(hidden_dim, num_heads)
        nn.init.zeros_(self.attn_edge_proj.bias)
        nn.init.zeros_(self.attn_self_bias.bias)
        self.edge_gv = nn.Linear(edge_cat_dim, 2 * hidden_dim)
        msg_out_dim = (
            hidden_dim + (4 * d_edge_vec + d_bond_vec) + (3 * d_edge_quad + d_bond_vec)
        )
        self.msg_head = nn.Linear(hidden_dim, msg_out_dim)
        nn.init.normal_(self.msg_head.weight, std=0.02)
        nn.init.zeros_(self.msg_head.bias)
        self.v_msg_out = nn.Linear(
            4 * d_edge_vec + d_bond_vec, num_vec_channels, bias=False
        )
        self.q_msg_out = nn.Linear(
            3 * d_edge_quad + d_bond_vec, num_quad_channels, bias=False
        )
        self.norm2 = PerIrrepO3RMSNorm(hidden_dim, num_vec_channels, num_quad_channels)
        tp_v_cov_dim = d_edge_vec if self.anisotropic else 0
        self.tp_v_all = nn.Linear(
            num_vec_channels,
            2 * num_vec_channels + 3 * num_quad_channels + tp_v_cov_dim + 1,
            bias=False,
        )
        self.tp_q_all = nn.Linear(num_quad_channels, 2 * num_quad_channels, bias=False)
        in_ffn = hidden_dim + 2 * num_vec_channels + 2 * num_quad_channels
        self.ffn_gv = nn.Linear(in_ffn, 2 * d_ffn)
        self.ffn_out = nn.Linear(
            d_ffn, hidden_dim + num_vec_channels + num_quad_channels
        )
        nn.init.normal_(self.ffn_out.weight, std=0.02)
        nn.init.zeros_(self.ffn_out.bias)
        self.tp_v_out = nn.Linear(
            num_vec_channels + num_quad_channels, num_vec_channels, bias=False
        )
        self.tp_q_out = nn.Linear(2 * num_quad_channels, num_quad_channels, bias=False)
        dh = hidden_dim // 2
        cov_out_dim = 1 + d_edge_vec + num_quad_channels if self.anisotropic else 1
        self.cov_mlp = nn.Sequential(
            nn.Linear(hidden_dim, dh), nn.SiLU(), nn.Linear(dh, cov_out_dim)
        )
        self.register_buffer("eye3", torch.eye(3))
        self.register_buffer(
            "head_columns",
            head_columns(
                sum(message_banks(hidden_dim, d_edge_vec, d_edge_quad, d_bond_vec), ()),
                num_heads,
            ),
            persistent=False,
        )

    def cloud_pairs(self, graph, mu, r0, w, b, compact=False):
        d = graph.displacement(mu)
        r2 = dot(d, d)
        if compact and self.dropout == 0:
            # Keep inactive memories unchanged, including when an edge leaves
            # and then re-enters the support. Never change dropout RNG order.
            (active,) = torch.where(r2.detach() < (self.r_max + 1e-4) ** 2)
            graph = graph.subset(active)
            d, r2, r0, w, b = (x.index_select(0, active) for x in (d, r2, r0, w, b))
        soft = (r2 + r0.square()).sqrt()
        unit = d * soft.reciprocal()[:, None]
        t2 = sym_traceless(unit[:, :, None, None] * unit[:, None, :, None])
        return graph, w, b, d, r2, soft, soft - r0, unit, t2

    def restore_edges(self, graph, w, b, w_next, b_next):
        return graph.restore(w, w_next), graph.restore(b, b_next)

    def gaussian_overlap(self, graph, shape, d, u, shared_outer=False):
        return gaussian_overlap(graph, shape, d, u, self.anisotropic, shared_outer=shared_outer)

    def cloud_moments(self, graph, Vn, Qn, u, t2, b):
        return pair_moments(
            graph,
            self.v_edge_all(Vn),
            self.q_edge_all(Qn),
            u,
            t2,
            b,
            self.bond_vec_norm(b),
            self.num_torsion,
            self.num_shells,
            self.use_4body_triple,
        )

    def gaussian_shells(self, moments, sa, sb, trace, r2, soft):
        return gaussian_shells(
            moments, sa, sb, trace, r2, soft, torch.exp(2 * self.log_tau_shells)
        )

    def cloud_features(self, overlap, radial, shells, angular):
        parts = [overlap] if self.overlap_features else []
        parts.append(radial)
        if self.use_edge_8shell:
            parts.append(shells)
        return cat([*parts, angular])

    def scalar_memory(self, graph, h, w, features, env):
        g, v = self.htr_edge_gv(cat([self.edge_norm(w), features])).chunk(2, -1)
        gi, gj, vi, vj = self.htr_node_gv(h).chunk(4, -1)
        hidden = edge_swiglu(graph, g, v, gi, gj, vi, vj)
        dw = F.dropout(self.htr_out(hidden), self.dropout, self.training)
        updated = w + env[:, None] * dw
        return updated, cat([self.edge_norm(updated), features])

    def vector_memory(self, b, gates, env, u, bi, bj, qi_u, qj_u):
        return polar_update(b, gates, env, u, bi, bj, qi_u, qj_u, self.htr_b_out)

    def anchor_attention(self, graph, h, bias, env, distance):
        nq, nk, nv = self.node_qkv(h).chunk(3, -1)
        q, k, v = graph.left(nq), graph.right(nk), graph.right(nv)
        width = self.d_s // self.num_heads
        score = (
            dot(
                q.unflatten(-1, (self.num_heads, width)),
                k.unflatten(-1, (self.num_heads, width)),
            )
            * width**-0.5
        )
        weights = anchored_weights(
            graph,
            score,
            bias,
            distance,
            env,
            F.softplus(self.raw_head_decay),
            self.attn_self_bias(h),
        )
        return weights, q + k, v

    def cloud_filters(self, attention, qk, values, gates):
        g, v = gates.chunk(2, -1)
        raw = self.msg_head(F.silu(g + qk) * (v + values))
        return (raw * attention.index_select(1, self.head_columns)).split(
            (self.d_s, 4 * self.d_ev + self.d_bv, 3 * self.d_eq + self.d_bv), -1
        )

    def cloud_sum(self, graph, scalar, vector, quad, u, precision, vn, qj_u, b, t2, qj):
        dv, dq = cartesian_sum(graph, vector, quad, u, precision, vn, qj_u, b, t2, qj)
        return (
            graph.sum(F.dropout(scalar, self.dropout, self.training)),
            self.v_msg_out(dv),
            self.q_msg_out(dq),
        )

    def intra_cloud(self, h, V, Q):
        Ev = self.d_ev
        hn2, Vn2, Qn2 = self.norm2(h, V, Q)
        if self.anisotropic:
            U1, U2, Vq1, Vq2, Vfq, Vcov, vshift = torch.split(
                self.tp_v_all(Vn2),
                [self.d_v, self.d_v, self.d_q, self.d_q, self.d_q, Ev, 1],
                dim=-1,
            )
        else:
            U1, U2, Vq1, Vq2, Vfq, vshift = torch.split(
                self.tp_v_all(Vn2),
                [self.d_v, self.d_v, self.d_q, self.d_q, self.d_q, 1],
                dim=-1,
            )
            Vcov = None
        Q1, Q2 = self.tp_q_all(Qn2).chunk(2, dim=-1)
        u2_norm, u12_dot = (dot(U2, U2, 1) + 1e-8).sqrt(), dot(U1, U2, 1)
        q2_norm, q12_dot = (dot(Q2, Q2, (1, 2)) + 1e-8).sqrt(), dot(Q1, Q2, (1, 2))
        ffn_cat = cat([hn2, u2_norm, u12_dot, q2_norm, q12_dot])
        fg, fv2 = self.ffn_gv(ffn_cat).chunk(2, dim=-1)
        ffn_hidden = F.silu(fg) * fv2
        if self.dropout > 0.0 and self.training:
            ffn_hidden = F.dropout(ffn_hidden, p=self.dropout, training=True)
        dh_f, gv_f, gq_f = torch.split(
            self.ffn_out(ffn_hidden), [self.d_s, self.d_v, self.d_q], dim=-1
        )
        # Contract the three Cartesian components with channels contiguous.
        Vq_coupled = dot(Q1, Vfq.unsqueeze(1), dim=2)
        V_cand = self.tp_v_out(cat([U1 * gv_f.unsqueeze(-2), Vq_coupled]))
        Q_vv_raw = Vq1.unsqueeze(-2) * Vq2.unsqueeze(-3) * gq_f[:, None, None, :]
        Q_qq_raw = dot(Q1.unsqueeze(3), Q2.unsqueeze(1), dim=2)
        Q_cand = self.tp_q_out(sym_traceless(cat([Q_vv_raw, Q_qq_raw])))
        return h + dh_f, V + V_cand, Q + Q_cand, Vcov, vshift.squeeze(-1)

    def move_cloud(self, mu0, mu, movable, shift, memory=0.5):
        if self.n_roles == 1 or self.max_shift == 0:
            return mu0
        offset = site_step(mu - mu0, shift, self.max_shift, memory)
        return mu0 + movable[:, None] * offset

    def cloud_shape(self, h, v, q):
        return covariance(self, h, v, q)

    def eager(self, h, v, q, mu, shape, w, b, graph, mu0, movable, r0):
        hn, vn, qn = self.norm1(h, v, q)
        g, we, be, d, r2, soft, dist, u, t2 = self.cloud_pairs(graph, mu, r0, w, b)
        radial, env = self.rbf(r2)
        prec, si, sj, tr, overlap = self.gaussian_overlap(g, shape, d, u)
        angular, moments, bi, bj, qi_u, qj_u, vj, qj = self.cloud_moments(
            g, vn, qn, u, t2, be
        )
        shells = self.gaussian_shells(moments, si, sj, tr, r2, soft)
        features = self.cloud_features(overlap, radial, shells, angular)
        we, x = self.scalar_memory(g, hn, we, features, env)
        be = self.vector_memory(be, self.htr_b_gate(x), env, u, bi, bj, qi_u, qj_u)
        a, qk, values = self.anchor_attention(g, hn, self.attn_edge_proj(x), env, dist)
        gs, gv, gq = self.cloud_filters(a, qk, values, self.edge_gv(x))
        dh, dv, dq = self.cloud_sum(g, gs, gv, gq, u, prec, vj, qj_u, be, t2, qj)
        h, v, q, vcov, shift = self.intra_cloud(h + dh, v + dv, q + dq)
        mu = self.move_cloud(mu0, mu, movable, shift)
        return h, v, q, mu, self.cloud_shape(h, vcov, q), we, be

    def forward(self, state, ctx):
        args = (state.scalar, *state.equi, *state.edge, *ctx.cache["cloud_fixed"])
        if hasattr(self, "_live_rows"):
            result = self._live_rows(self, ctx, *args)
        elif hasattr(self, "fn"):
            from ..mp.recipe.bind import _fn

            result = _fn(self, ctx)(self, *args)
        else:
            result = self.eager(*args)
        return BlockState(result[0], result[1:5], result[5:])
