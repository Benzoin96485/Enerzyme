"""Bind local attention to the scalar, angular and edge state of the native stack."""

import torch

from ..block import FnBlock
from ..message.vector import RadialAttentionBlock
from ..message.vector_tiles import vector_tiles
from .bind import _fn, _instrumented, _radial_cache, bind_interactions
from .lower import lower
from .polynomial import weighted_sum
from .vector_templates import make_template


def _emit(graph, op, layer, nodes, owner):
    if op.kind == "learned_sum":
        return graph.call_function(weighted_sum, (layer, *nodes))
    if op.kind == "group_sparse_cg":
        # The roll is a separate instruction in the exported program.
        return graph.call_method("contract", (layer, *nodes))
    if op.kind == "exp_normal":
        from .vector_long import emit_module

        return emit_module(graph, op, layer, nodes, owner)
    return None


def lower_block(program, inputs, paths):
    if "fragment_direction" in inputs:
        inputs = (*inputs, "_membership", "_atoms", "_fragments")
    return lower(program, inputs, True, bindings=paths, functional_activations=True, emit_bound_module=_emit)


def _native(layer, state, ctx, i, j):
    if not i.numel() or torch.is_autocast_enabled(i.device.type) or _instrumented(*layer.modules()):
        return True
    if torch.compiler.is_compiling():
        return False
    if hasattr(layer, "ratio"):
        from ...quinnet.interaction import QuinNetInteraction
        from ..message.angular_tiles import angular_tile_size

        return bool(angular_tile_size(layer, state.equi, i, (QuinNetInteraction, torch.nn.Linear, torch.nn.LayerNorm)))
    return vector_tiles(ctx, layer, state.equi, i, j) is not None


class _RadialStep(RadialAttentionBlock):
    def forward(self, state, ctx):
        i, j, basis, window, direction = ctx.cache["attention_edges"]
        if _native(self.module, state, ctx, i, j):
            return super().forward(state, ctx)
        options = {}
        if self.module.dk_proj is not None or self.module.dv_proj is not None:
            options = dict(rbf=basis, radial_cache=_radial_cache(ctx) if basis is ctx.rbf else None)
        scalar, vector = _fn(self, ctx)(
            self,
            x=state.scalar,
            v=state.equi,
            window=window[:, None],
            i=i,
            j=j,
            n=ctx.num_nodes,
            unit=direction,
            **options,
        )
        return state.with_updates(scalar=scalar, equi=vector)


class _EdgeStep(FnBlock):
    def forward(self, state, ctx):
        i, j, _, window, direction = ctx.cache["attention_edges"]
        if _native(self.module, state, ctx, i, j):
            return super().forward(state, ctx)
        if self.packed:
            local = dict(extra=(state.equi, state.edge, direction.unsqueeze(-1)))
        else:
            local = dict(v=state.equi, extra=(state.edge,), unit=direction)
        values = _fn(self, ctx)(self, x=state.scalar, window=window[:, None], i=i, j=j, n=ctx.num_nodes, **local)
        return state.with_updates(scalar=values[0], equi=values[1], edge=values[2] if len(values) == 3 else state.edge)


def bind(core, cutoff, name):
    spec, seed, bindings, head, ports = make_template(core, name)

    def prepare(block, program, paths):
        if isinstance(block, RadialAttentionBlock):
            return _RadialStep(block.module, block._fn)
        if "module.layernorm" in paths.values():
            step = _EdgeStep(block.module, block._fn)
            step.packed = core.embed.lmax == 2
            return step
        from .vector_long import prepare as long_step

        return long_step(block, program, paths)

    bind_interactions(core, name, spec, ports, bindings, seed=seed, head=head, prepare=prepare)
    # CPU Inductor can split the head broadcast and the column-wise
    # endpoint gradient along incompatible axes. Keep these kernels
    # separate without changing CUDA or the layer rewrite search.
    core._cpu_force_training_option = "max_fusion_size"
    if name in ("et", "visnet_pima"):
        core._cpu_force_inference_option = "max_fusion_size"
    if name in ("visnet_lsrm", "visnet_pima") and core.blocks[0].module.vec_layernorm.norm_type == "max_min":
        # Even tracing the coordinate VJP with eager kernels changes
        # small bias gradients in the long-range FP32 force loss.
        core._native_force_training_dtypes = (torch.float32,)
        core.block_recipe["native_force_training_dtypes"] = [str(torch.float32)]
    if name != "freecg":  # The pipeline checks e3nn code generation for FreeCG.
        core._joint_cpu_force_inference = True
        core._joint_cuda_force_inference = True
