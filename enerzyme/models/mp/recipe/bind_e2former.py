"""Run bounded attention programs with the original E2Former parameters and topology."""

import torch

from ...e2former.stages import FragmentGraph
from ..block import FnBlock
from . import bind_so2
from .bind import _fn, _instrumented, bind_interactions, bind_training_backends
from .e2former_templates import make_template
from .lower import lower
from .neighbors import fragment_force_backends


def emit_module(graph, op, layer, nodes, owner):
    if op.kind == "degree_bilinear":
        # The scalar MLP following this projection has its own instructions.
        return graph.call_method("_project", (layer, *nodes))
    if op.kind == "wigner_sum":
        receiver, source, values, weights, index = nodes
        return graph.call_method("__call__", (layer, receiver, source, None, values, weights, index))
    if op.kind == "path_mix":
        return graph.call_method("forward_linear", (layer, *nodes))
    if op.kind == "gaussian_grid":
        # The fragment stage preserves the shape of its distance input.
        flat = graph.call_method("flatten", nodes)
        return graph.call_method("__call__", (layer, flat))
    return bind_so2.emit_module(graph, op, layer, nodes, owner)


def lower_block(program, inputs, paths):
    fixed = tuple(k for k in program.fixed_inputs if k not in inputs)
    return lower(
        program, (*inputs, *fixed), True, bindings=paths, functional_activations=True, emit_bound_module=emit_module
    )


class _FragmentStep(FragmentGraph):
    """Keep discrete selection and the differentiable center calculation native."""

    def _radial_features(self, graph, ctx):
        if _instrumented(self.radial) or torch.is_autocast_enabled(graph["edge_dis"].device.type):
            return super()._radial_features(graph, ctx)
        distance = graph["edge_dis"]
        (features,) = _fn(self, ctx)(self, extra=(distance.reshape(-1, 1), graph["present"]))
        return features.unflatten(0, distance.shape)


class _AttentionStep(FnBlock):
    def forward(self, state, ctx):
        aux = state.aux
        if (
            torch.is_autocast_enabled(state.equi.device.type)
            or _instrumented(*self.module.modules())
            or (self.fragment and not aux["centers"].shape[0])
        ):
            return super().forward(state, ctx)
        graph = aux["graph"]
        inputs = {"node_position": aux["pos"].unsqueeze(-1), "_atomic_numbers": aux["Za"]}
        features = state.edge.flatten(0, 1)
        if self.vectors:
            inputs[self.vectors] = graph["edge_vec"].reshape(-1, 3, 1)
        if self.fragment:
            extra = state.equi, features
            inputs.update(dict(
                fragment_position=aux["centers"].unsqueeze(-1),
                _membership=aux["ids"],
                fragment_neighbor_distance=graph["edge_dis"].reshape(-1, 1),
                fragment_neighbor_source=graph["f_sparse_idx_node"].flatten(),
                fragment_neighbor_mask=graph["present"],
            ))
        else:
            extra = (state.equi,)
            inputs.update(dict(
                neighbor_rbf=features,
                neighbor_distance=graph["edge_dis"].reshape(-1, 1),
                neighbor_source=graph["f_sparse_idx_node"].flatten(),
                neighbor_mask=graph["present"],
            ))
            if self.axial:
                # Reuse the single random roll per atom from NeighborhoodEmbed
                # and the per-block frozen CG tables loaded from the checkpoint.
                tp = self.module.ga.attention_order_module.first_order_tp.so2_tp
                inputs["_axial_frame"] = graph["wigner"], graph["wigner_inv"], tp.selected_idx, tp.CG_weight
        args = {"n": ctx.num_nodes} if self.aggregate else {}
        (out,) = _fn(self, ctx)(self, extra=extra + tuple(inputs[k] for k in self.fixed), **args)
        return state.with_equi(out)


def bind(core, cutoff, name):
    spec, seed, bindings, head, ports = make_template(core, cutoff, name)

    def prepare(block, program, paths):
        if isinstance(block, FragmentGraph):
            return _FragmentStep(
                block.radial,
                block.cutoff,
                block.max_neighbors,
                block.mode,
                block.min_nodes,
                block.random_state,
                block.use_frames,
                block.lmax,
                block.paths,
            )
        step = _AttentionStep(block.module, block._fn)
        step.fixed = program.fixed_inputs
        step.fragment = "_membership" in step.fixed
        step.axial = "_axial_frame" in step.fixed
        step.vectors = next((name for name in step.fixed if name.endswith("neighbor_vector")), None)
        step.aggregate = any(op.kind == "neighbor_value_sum" for op in program.ops)
        return step

    bind_interactions(core, name, spec, ports, bindings, seed=seed, head=head, prepare=prepare)
    core._joint_cpu_force_inference = True
    core._joint_cuda_force_inference = True
    if core.embed.use_frames:
        # The CUDA FP32 backward of the axial value paths otherwise corrupts
        # radial-network gradients even when the coordinate VJP agrees.
        core._cuda_force_training_option = {"force_pointwise_cat": True}
        core._cuda_force_training_option_dtype = torch.float32
    core._match_training_dropout = core.embed.use_frames or any(
        block.module.ga.alpha_dropout is not None for block in core.blocks if isinstance(block, _AttentionStep)
    )
    if getattr(core, "long_layers", 0):
        bind_training_backends(core, fragment_force_backends())
