"""HyFF V1 and Flash. All rank-two channels use five orthonormal STF coordinates."""

import math
from dataclasses import replace

import torch
from torch import nn

from ..mp.block import Block, BlockState
from ..mp.core import FieldEmbed
from ..mp.equivariant.cartesian import packed_l2_to_stf
from ..mp.head import Head
from ..mp.nn.element_experts import ElementMLP, element_groups
from ..mp.nn.radial_mlp import radial_mlp
from ..mp.ops import gather, scatter_sum
from ..mp.ops.coordination import coordination_scale
from .common import ElectronicAttention, coordination, switch


class CartesianInput(FieldEmbed):
    """Share the species partition, pair chemistry and STF map across layers."""

    topology_fields = ("Za",)

    def prepare_force_topology(self, Za):
        # Species counts determine split sizes. No coordinate enters this
        # host-side grouping and all expert weights stay in the force graph.
        return element_groups(self.lookup.index_select(0, Za.long()))

    def __init__(self, width, family, chemical_width, atomic_numbers, max_z):
        super().__init__(width=width)
        self.chem = nn.Linear(chemical_width, 8, bias=False) if family == "flash" else None
        self.register_buffer("stf", packed_l2_to_stf(torch.eye(5, dtype=torch.float64)), persistent=False)
        lookup = torch.full((max_z + 1,), -1, dtype=torch.long)
        lookup[list(atomic_numbers)] = torch.arange(len(atomic_numbers))
        self.register_buffer("lookup", lookup)

    def forward(self, inputs, ctx):
        s = super().forward(inputs, ctx).scalar
        groups = inputs.get("_element_groups", ctx.cache.get("element_groups"))
        if groups is None:
            groups = self.prepare_force_topology(inputs["Za"])
        rbf = ctx.rbf
        if self.chem is not None:
            p = self.chem(inputs["element_embedding"])
            rbf = torch.cat((rbf, gather(p, ctx.sender) + gather(p, ctx.receiver)), -1)
        graph = replace(ctx, rbf=rbf, cache={})
        for radius, indices in inputs.get("_layer_indices", {}).items():
            graph.cache[("edge_indices", radius, True)] = indices
        return BlockState(s, edge=graph, aux={"groups": groups, "stf": self.stf.to(s)})


def geometry(graph, stf):
    # B(u)[k] = Y_k u. Bv packs ST(v x u), its transpose applies T to u.
    u = graph.vec / graph.dist.clamp_min(1.0e-9)[:, None]
    b = (u @ stf.reshape(15, 3).T).reshape(-1, 5, 3)
    u = u.unsqueeze(-1)
    return u, b, torch.bmm(b, u)


def aggregate(graph, scalar, vector, tensor):
    # One receiver reduction for all three orders.
    msg = torch.cat((scalar[:, None], vector, tensor), dim=1)
    out = scatter_sum(msg, graph.receiver, graph.num_nodes)
    return out[:, 0], out[:, 1:4], out[:, 4:]


def invariants(v, t, stf, mode):
    v2, t2 = v.square().sum(1), t.square().sum(1)
    norms = torch.cat((v2, t2), -1)
    if mode == "flash":
        norms = torch.asinh(norms / (1 + torch.sqrt(1 + norms)))
    else:
        norms = torch.sqrt(norms + 1.0e-8)
        if mode == "efm":
            norms = torch.asinh(norms)
    v = v * torch.rsqrt(1 + v2)[:, None]
    t = t * torch.rsqrt(1 + t2)[:, None]
    matrix = (t.transpose(1, 2) @ stf.flatten(1)).unflatten(-1, (3, 3))
    tv = (matrix @ v.transpose(1, 2).unsqueeze(-1)).squeeze(-1)
    # tr(T^3) = 3 det(T) for traceless 3x3 matrices, including singular T.
    a, b, c = matrix.unbind(-2)
    cubic = 3 * (a * torch.linalg.cross(b, c)).sum(-1)
    return (norms, cubic, (tv * v.transpose(1, 2)).sum(-1), tv.square().sum(-1)), v


def linear_or_identity(src, dst):
    return nn.Identity() if src == dst else nn.Linear(src, dst, bias=False)


class CartesianBlock(Block):
    def __init__(self, spec, index, count, species, chemical_width, c3, electronic, prune):
        super().__init__()
        h, t, e = spec.hidden, spec.tensor, spec.edge
        self.mode = spec.family
        self.flash = self.mode == "flash"
        self.first = index == 0
        self.last = index == len(spec.cutoffs) - 1
        self.scalar_only = self.flash and index == 2
        self.cross = self.flash or index == len(spec.cutoffs) - 2
        self.cutoff, self.width = spec.cutoffs[index], spec.switches[index]
        self.c3 = c3
        self.prune = prune and self.cutoff < max(spec.cutoffs)
        self.h, self.t = h, t
        self.scalar_norm = nn.LayerNorm(h)
        self.update_norm = nn.LayerNorm(h)
        paths = (3 if self.first or self.scalar_only else 7) * e
        r = spec.radial
        if self.flash:
            self.sender = nn.Linear(h, paths)
            self.radial = radial_mlp(count + 8, paths, [r, r], bias=True).net
            gates = e if self.scalar_only else 3 * e
            self.receiver = nn.Linear(h, gates, bias=False)
            self.exponent = nn.Parameter(torch.zeros(gates))
        else:
            self.sender = nn.Sequential(nn.Linear(h, h), nn.SiLU(), nn.Linear(h, paths))
            self.radial = radial_mlp(count, paths, [r], bias=True).net
        if not self.first:
            self.v_in = linear_or_identity(t, e)
            self.t_in = linear_or_identity(t, e)
        self.s_out = nn.Linear(e, h, bias=False)
        if not self.scalar_only:
            self.v_out = linear_or_identity(e, t)
            self.t_out = linear_or_identity(e, t)
            self.v_mix = nn.Linear(t, 2 * t, bias=False)
            self.t_mix = nn.Linear(t, 2 * t, bias=False)
            self.closure = nn.Linear(2 * t, h, bias=False)
            if self.cross:
                self.cross_gain = nn.Parameter(torch.zeros(2, t))
                nn.init.constant_(self.cross_gain[0], math.atanh(0.05))
        inputs = h + (0 if self.scalar_only else 5 * t) + (2 if self.flash else 0)
        outputs = h if self.scalar_only else h + (2 if self.last else 4) * t
        self.expert = ElementMLP(species, inputs, spec.mlp, outputs, chemical_width + 2 if self.flash else 0)
        self.attention = ElectronicAttention(h, chemical_width if self.flash else 0) if electronic else None
        self.efm = None
        if self.mode == "efm":
            self.output_gate = nn.Parameter(torch.ones(outputs))
            if not self.last:
                from .frame import FrameMixing

                self.efm = FrameMixing(h, t, count, e, index, spec.cutoffs[0], prune)

    def transport(self, state, norm, graph, env):
        src = graph.sender
        filt = self.radial(graph.rbf) * (0.25 * env[:, None])
        weights = gather(self.sender(norm), src) * filt
        u, b, q = graph.cached("hyff_angles", lambda: geometry(graph, state.aux["stf"]))
        if self.first:
            s, vr, tr = weights.chunk(3, -1)
            return aggregate(graph, s, u * vr[:, None], q * tr[:, None])
        v, t = state.equi
        v = gather(self.v_in(v), src)
        t = gather(self.t_in(t), src)
        if self.scalar_only:
            s, vt, tv = weights.chunk(3, -1)
        else:
            s, vr, vv, tv, tr, tt, vt = weights.chunk(7, -1)
        s = s + vt * (u * v).sum(1) + tv * (q * t).sum(1)
        if self.scalar_only:
            return scatter_sum(s, graph.receiver, graph.num_nodes), None, None
        mv = v * vv[:, None] + u * vr[:, None] + torch.bmm(b.transpose(1, 2), t) * tv[:, None]
        mt = t * tt[:, None] + q * tr[:, None] + torch.bmm(b, v) * vt[:, None]
        return aggregate(graph, s, mv, mt)

    def forward(self, state, ctx):
        graph = state.edge.within(self.cutoff) if self.prune else state.edge
        env = graph.cached(
            ("hyff_switch", self.cutoff, self.width, self.c3),
            lambda: switch(graph.dist, self.cutoff, self.width, self.c3),
        )
        if hasattr(self, "fn"):
            from ..mp.recipe.bind_hyff import step

            result = step(self, state, ctx, graph, env)
            if result is not None:
                return result
        ctx = state.edge
        norm = self.scalar_norm(state.scalar)
        ds, dv, dt = self.transport(state, norm, graph, env)
        cond = None
        extra = ()
        if self.flash:
            degree = scatter_sum(env, graph.receiver, ctx.num_nodes)
            gate = (1 + self.receiver(norm)) * coordination_scale(degree[:, None], self.exponent, 20)
            if self.scalar_only:
                ds = ds * gate
            else:
                gs, gv, gt = gate.chunk(3, -1)
                ds, dv, dt = ds * gs, dv * gv[:, None], dt * gt[:, None]
            extra = (coordination(degree, 20.0),)
        s = state.scalar + self.s_out(ds)
        if self.flash:
            s, alloc = self.attention(s, ctx)
            cond = torch.cat((ctx.inputs["element_embedding"], alloc), -1)
        if self.scalar_only:
            x = torch.cat((self.update_norm(s), *extra), -1)
            s = s + self.expert(x, state.aux["groups"], cond)
            return BlockState(s, edge=ctx, aux={"condition": cond})

        v, t = self.v_out(dv), self.t_out(dt)
        if not self.first:
            v, t = v + state.equi[0], t + state.equi[1]
        if self.efm is not None:
            es, ev, et = self.efm(norm, state, ctx)
            s, v, t = s + es, v + ev, t + et
        vu, vv = self.v_mix(v).chunk(2, -1)
        tu, tv = self.t_mix(t).chunk(2, -1)
        stf = state.aux["stf"]
        inv, unit_v = invariants(vv, tv, stf, self.mode)
        x = torch.cat((self.update_norm(s), *inv, *extra), -1)
        update = self.expert(x, state.aux["groups"], cond)
        if self.mode == "efm":
            update = update * self.output_gate
        if self.last:
            us, vd, td = update.split((self.h, self.t, self.t), -1)
        else:
            us, vd, vg, td, tg = update.split((self.h,) + (self.t,) * 4, -1)
        dots = torch.cat(((vu * vv).sum(1), (tu * tv).sum(1)), -1)
        if self.flash:
            dots = dots.asinh()
        s = s + us + self.closure(torch.cat((vd, td), -1) * dots)
        if self.attention is not None and not self.flash:
            s, _ = self.attention(s, ctx)
        if not self.last:
            if self.cross:
                # Both local cross products use the original, unmixed copies.
                basis = torch.einsum("kij,njc->nkic", stf, unit_v if self.flash else vv)
                cv = (basis * tu[:, :, None]).sum(1)
                ct = (basis * vu[:, None]).sum(2)
                gv, gt = self.cross_gain.tanh()
                vu, tu = vu + gv * cv, tu + gt * ct
            if self.flash:
                vg, tg = vg.tanh(), tg.tanh()
            v, t = v + vg[:, None] * vu, t + tg[:, None] * tu
        return BlockState(s, (v, t), edge=ctx, aux=state.aux)


class ThinShell(Block):
    """Flash's outermost layer transports only four scalar channels."""

    def __init__(self, spec, count, c3):
        super().__init__()
        h, r, e = spec.hidden, spec.radial, max(1, spec.edge // 2)
        self.cutoff, self.width, self.c3 = spec.cutoffs[-1], spec.switches[-1], c3
        self.norm = nn.LayerNorm(h)
        self.sender = nn.Sequential(nn.Linear(h, h), nn.SiLU(), nn.Linear(h, e))
        self.receiver = nn.Linear(h, e, bias=False)
        self.radial = radial_mlp(count + 8, e, [r, r], bias=True).net
        self.out = nn.Sequential(nn.Linear(e, h), nn.SiLU(), nn.Linear(h, h))

    def forward(self, state, ctx):
        env = switch(state.edge.dist, self.cutoff, self.width, self.c3)
        if hasattr(self, "fn"):
            from ..mp.recipe.bind_flash import thin_step

            result = thin_step(self, state, ctx, env)
            if result is not None:
                return result
        ctx = state.edge
        norm = self.norm(state.scalar)
        msg = gather(self.sender(norm), ctx.sender) * self.radial(ctx.rbf) * (0.25 * env[:, None])
        agg = scatter_sum(msg, ctx.receiver, ctx.num_nodes)
        s = state.scalar + self.out(agg * (1 + self.receiver(norm)) / math.sqrt(21))
        return BlockState(s, aux=state.aux)


class FlashHead(Head):
    """Flash reads only the final scalar, chemistry and last electronic allocation."""

    def forward(self, state, ctx, taps, inputs):
        return {"atom_feature": torch.cat((state.scalar, state.aux["condition"]), -1).unsqueeze(-1)}
