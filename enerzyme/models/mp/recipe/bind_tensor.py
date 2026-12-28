"""Execute a matrix program between the native embedding and feature head."""

import torch

from ...tensornet.blocks import TensorNetBlock
from .bind import _fn, _instrumented, _radial_cache, bind_interactions
from .lower import lower
from .tensor_templates import make_template


class _TensorStep(TensorNetBlock):
    def forward(self, state, ctx):
        receiver, sender, basis, window = state.edge
        if (
            not receiver.numel()
            or torch.is_autocast_enabled(basis.device.type)
            or _instrumented(*self.interaction.modules())
            or (self.charge_head is not None and _instrumented(*self.charge_head.modules()))
        ):
            return super().forward(state, ctx)
        tensor = state.equi.flatten(1, 2)
        if self.charge_head is None:
            extra = (tensor, state.aux["charge_scale"].unsqueeze(-1))
            options = dict(radial_cache=_radial_cache(ctx) if basis is ctx.rbf else None)
        else:
            extra = (tensor, state.scalar, state.aux["total_charge"].unsqueeze(-1))
            options = dict(batch=ctx.batch)
        values = _fn(self, ctx)(
            self, rbf=basis, window=window.unsqueeze(-1), extra=extra, i=receiver, j=sender, n=ctx.num_nodes, **options
        )
        scalar = values[1] if self.charge_head is not None else state.scalar
        return state.with_updates(equi=values[0].unflatten(1, (3, 3)), scalar=scalar)


def lower_block(program, inputs, paths):
    return lower(program, inputs, True, bindings=paths, functional_activations=True)


def bind(core, cutoff, name):
    spec, seed, bindings, head, ports = make_template(core, name)

    def prepare(block, program, local):
        return _TensorStep(block.interaction, block.charge_head)

    bind_interactions(core, name, spec, ports, bindings, seed=seed, head=head, prepare=prepare)
    core._joint_cpu_force_inference = True
    core._joint_cuda_force_inference = True
