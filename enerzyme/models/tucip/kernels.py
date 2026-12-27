"""Expose individual operations of a frozen cloud block to the FX compiler.

Only the block's projection names and Cartesian bank layout are specific to
the model. Lowering uses the actual operands of each recipe instruction.
"""

import operator
from copy import copy

import torch
from torch import nn
from torch.nn import functional as F

from ..mp.ops.cartesian_messages import (
    projected_moments,
    projected_update,
    projected_sum,
)
from ..mp.ops.gaussian import gaussian_overlap, gaussian_shells
from ..mp.ops.csr import FrozenCSR, HeadBanks, anchored_weights
from ..mp.recipe.fixed import FixedLowering, FrozenProjection
from .interaction import message_banks


class _Fields(nn.Module):
    """Frozen coefficients and weight bindings for one fixed pair domain."""

    def __init__(self, block, layout):
        super().__init__()
        self.layout = layout
        self.edge = FrozenProjection((block.htr_edge_gv,))
        self.filters_out = FrozenProjection((block.msg_head,))
        self.banks = HeadBanks(
            message_banks(block.d_s, block.d_ev, block.d_eq, block.d_bv),
            block.num_heads,
            layout.i.device,
        )
        if not torch.equal(self.banks.columns, block.head_columns):
            raise ValueError("frozen message banks require the declared head layout")
        self.radial = block.rbf.frozen_coefficients()
        self.tau2 = (2 * block.log_tau_shells).exp()
        self.decay = F.softplus(block.raw_head_decay)

    def for_rows(self, rows):
        # The coefficients are shared. A pending VJP owns its own row layout.
        fields = copy(self)
        fields.layout = rows.layout
        return fields

    def radial_pairs(self, block, mu, r0):
        return block.rbf.pairs(self.layout, mu, r0, coefficients=self.radial)

    def overlap(self, block, sigma, d, u, shared_outer=False):
        return gaussian_overlap(self.layout, sigma, d, u, block.anisotropic, shared_outer=shared_outer)

    def shells(self, block, *fields):
        return gaussian_shells(
            *fields, self.tau2, triton=self.layout.backend is not None
        )

    def moments(self, block, v, q, u, b):
        g = self.layout
        ve, qe = block.v_edge_all(v), block.q_edge_all(q)
        norm = block.bond_vec_norm
        bn = g.rms(b, norm.gamma, norm.eps, norm.linear_mix)
        angular, moments, qi, qj = projected_moments(
            g,
            ve,
            qe,
            bn,
            b,
            u,
            block.num_torsion,
            block.num_shells,
            block.use_4body_triple,
        )
        offset = 4 * block.num_torsion
        bi, bj = ve[:, :, offset : offset + 2 * block.d_bv].chunk(2, -1)
        eq = block.d_eq
        return (
            angular,
            moments,
            bi,
            bj,
            qi,
            qj,
            ve[:, :, -block.d_ev :],
            qe[:, :, :, eq : 2 * eq],
        )

    def scalar_update(self, block, h, w, geometry, env):
        g = self.layout
        norm = block.edge_norm

        def features(memory):
            normalized = g.rms(memory, norm.gamma, norm.eps, norm.linear_mix)
            return torch.cat((normalized, geometry), -1)

        gates = self.edge.project(features(w))
        hidden = g.swiglu(*gates.chunk(2, -1), *block.htr_node_gv(h).chunk(4, -1))
        ws = torch.addcmul(w, env[:, None], block.htr_out(hidden))
        return ws, features(ws)

    def polar_update(self, block, *args):
        return projected_update(self.layout, *args, block.htr_b_out)

    def normalize(self, block, h, score, bias, env, dist):
        scale = (block.d_s // block.num_heads) ** -0.5
        return anchored_weights(
            self.layout,
            score * scale,
            bias,
            dist,
            env,
            self.decay,
            block.attn_self_bias(h),
        )

    def filters(self, block, attention, query, key, value, gates):
        hidden = self.layout.swiglu(*gates.chunk(2, -1), query, key, None, value)
        return self.banks.scale(
            self.filters_out.project(hidden),
            attention,
            triton=self.layout.backend is not None,
        )

    def reduce_cartesian(self, block, *args):
        vector, quad = projected_sum(self.layout, *args)
        return block.v_msg_out(vector), block.q_msg_out(quad)


class CloudLowering(FixedLowering):
    """Lower supported local operations. A failed proof keeps the original call."""

    def __init__(self, block, pairs=None, *, triton=False):
        if pairs is None:
            # Only the device is needed to construct the coefficient bank.
            empty = next(block.parameters()).new_empty(0, dtype=torch.long)
            layout = FrozenCSR(empty, empty, 0, triton=triton)
        else:
            layout = FrozenCSR(pairs.i, pairs.j, pairs.size, triton=triton)
        super().__init__(block, _Fields(block, layout), runtime_rows=pairs is None)
        self.radials = {}

    def start(self, graph, owner, program):
        super().start(graph, owner, program)
        self.radial_inputs = {
            op.inputs[0] for op in program.ops if op.kind == "cloud_radial"
        }

    def emit(self, op, args):
        kind = op.kind
        if kind == "cloud_pairs" and op.outputs[4] in self.radial_inputs:
            pairs, mu, r0, w, b = args
            d, r2, soft, dist, u, _, radial, env = self.call(
                "radial_pairs", (mu, r0), 8
            )
            self.radials[r2] = radial, env
            return pairs, w, b, d, r2, soft, dist, u, self.harmonic(u)
        if kind == "cloud_radial":
            return self.radials.get(args[0])
        if kind == "gaussian_overlap":
            return self.call("overlap", (*args[1:], bool(op.literal)), 5)
        if kind == "gaussian_shells":
            return self.call("shells", args)
        if kind == "cloud_moments":
            _, v, q, u, t2, b = args
            if self.is_harmonic(t2, u):
                a, m, bi, bj, qi, qj, vn, q = self.call("moments", (v, q, u, b), 8)
                return (
                    a,
                    m,
                    self.left(bi),
                    self.right(bj),
                    qi,
                    qj,
                    self.right(vn),
                    self.right(q),
                )
        if kind == "scalar_memory":
            return self.call("scalar_update", args[1:], 2)
        if kind == "vector_memory":
            b, gates, env, u, bi, bj, qi, qj = args
            vi, vj = self.source(bi, self.i), self.source(bj, self.j)
            if vi is not None and vj is not None:
                return self.call("polar_update", (b, gates, env, u, vi, vj, qi, qj))
        if kind == "anchor_attention":
            _, h, bias, env, dist = args
            qkv = self.graph.call_method("node_qkv", (self.owner, h))
            q, k, v = self.split(self.graph.call_method("chunk", (qkv, 3, -1)), 3)
            score = self.head_dot(q, k, self.block.num_heads)
            (att,) = self.call("normalize", (h, score, bias, env, dist))
            qk = self.graph.call_function(operator.add, (self.left(q), self.right(k)))
            return att, qk, self.right(v)
        if kind == "cloud_filters":
            att, qk, values, gates = args
            qkv = self.endpoint_sum_and_value(qk, values)
            if qkv is not None:
                return self.call("filters", (att, *qkv, gates), 3)
        if kind == "cloud_sum":
            _, scalar, fv, fq, u, prec, vn, qu, b, t2, qj = args
            v, q = self.source(vn, self.j), self.source(qj, self.j)
            if v is not None and q is not None and self.is_harmonic(t2, u):
                dv, dq = self.call(
                    "reduce_cartesian", (u, prec, v, q, qu, b, fv, fq), 2
                )
                return self.sum(scalar), dv, dq
        return None
