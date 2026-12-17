"""Execute routed E2Former-V3 attention on native compact atom banks."""

import torch

from ...e2former.v3 import RoleBlock
from ..block import Block
from .bind import _fn, _instrumented, bind_interactions
from .bind_e2former import emit_module
from .e2roles_templates import make_template
from .lower import lower


def lower_block(program, inputs, paths):
    return lower(program, inputs, True, bindings=paths, functional_activations=True, emit_bound_module=emit_module)


def _route_inputs(nodes, restore, graph):
    query = nodes.index_select(0, graph.query_atoms)
    source = nodes.index_select(0, graph.source_atoms)
    query_rows = restore.index_select(0, graph.query_atoms)
    if graph.low_rows is None:
        source_rows = restore.index_select(0, graph.source_atoms)
    else:
        # Only reachable low rows are lifted. The joint bank still starts with
        # every high row, since every one of those rows needs a query.
        low = torch.arange(graph.low_rows.numel(), device=graph.low_rows.device) + query.shape[0]
        source_rows = torch.cat((graph.high_rows, low))
    return query, source, source_rows, query_rows


class _RoleStep(RoleBlock):
    def __init__(self, source):
        Block.__init__(self)
        self.role = source.role
        for name, layer in source.named_children():
            self.add_module(name, layer)

    def forward(self, state, ctx):
        graph = state.edge[self.role]
        if not graph.query_atoms.numel():
            return state
        if (
            not graph.i.numel()
            or graph.neighbors is not None
            or torch.is_autocast_enabled(graph.i.device.type)
            or _instrumented(self.cross, self.norm, self.ffn_norm, *self.attention.modules(), *self.ffn.modules())
        ):
            # Keep the native no-edge FFN, explicit padded kernels and hook boundaries.
            return super().forward(state, ctx)

        high, low = state.equi
        x, source, source_rows, query_rows = ctx.cached(
            ("recipe_role", self.role), lambda: _route_inputs(ctx.inputs["atom_embedding"], state.aux["restore"], graph)
        )
        if self.role == "H2A":
            extra = (torch.cat((high, low)), source, source_rows)
        else:
            target, partner = (high, low) if self.role == "A2H" else (low, high)
            if graph.low_rows is not None:
                partner = partner.index_select(0, graph.low_rows)
            extra = (target, source, source_rows, partner, query_rows)
        if not self.attention.flash:
            extra += (graph.sh.unsqueeze(-1),)
        (result,) = _fn(self, ctx)(
            self,
            rbf=graph.rbf,
            window=graph.cutoff,
            x=x,
            extra=extra,
            i=graph.i,
            j=graph.j,
            n=graph.query_atoms.numel(),
        )
        if self.role == "H2A":
            banks = result.split((high.size(0), low.size(0)))
        else:
            banks = (result, low) if self.role == "A2H" else (high, result)
        return state._replace(equi=banks)


def bind(core, cutoff, name):
    spec, seed, bindings, ports = make_template(core, cutoff)

    def prepare(block, program, paths):
        return _RoleStep(block)

    bind_interactions(core, name, spec, ports, bindings, seed=seed, prepare=prepare)
    core._joint_cpu_force_inference = True
    core._joint_cuda_force_inference = True
    if core.role_widths[0] != core.role_widths[1]:
        from .roles import bank_force_options

        for key, value in bank_force_options().items():
            setattr(core, key, value)
