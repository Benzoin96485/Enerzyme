"""Borrow PhysNet's gated interaction and residual stacks without moving the per-layer heads."""

import operator

import torch

from ..nn.md_kernels import md_cuda_enabled
from .bind import (
    _fn,
    _instrumented,
    _radial_cache,
    _sender_indices,
    activated_projections,
    activation_op,
    bind_interactions,
    residual_template,
)
from .lower import lower


def _specialize(core, body, readout):
    block = core.blocks[0]
    layer = block.interaction
    kind, params = core._physnet_activation
    if kind == "ssp":
        kind = "shifted_softplus"
    activation = layer.activation_fn
    dropout = layer.dropout.p

    def residual(options, stack):
        options.update(depth=stack.num_residual, activation=kind)
        if kind not in (None, "silu") and not getattr(activation, "simple", False):
            options.pop("learnable")
            options["activation_params"] = params
        if dropout:
            options["dropout"] = dropout

    paths = dict(
        g="interaction.k2f",
        central="interaction.dense_i",
        neighbor="interaction.dense_j",
        m="interaction.residual_stack",
        delta="interaction.dense",
        scaled="interaction.u",
        x_out="residual_stack",
    )
    ops = []
    for op in body["ops"]:
        key, operation = op[:2]
        if operation == "shifted_softplus":
            op = activation_op(op, activation, kind, params)
            if key == "activated" and op[1] == "tempered":
                # Pre-activation and the update use the very same alpha and beta.
                op[-1] = {"share": "xa"}
            elif activation is not None and key in ("xa", "activated"):
                paths[key] = "interaction.activation_fn"
        elif operation == "residual_stack":
            residual(op[-1], block.get_submodule(paths[key]))
        elif dropout and key in ("central", "neighbor"):
            op[2] = "dropped"
        ops.append(op)
        if dropout and key == "xa":
            ops.append(["dropped", "dropout", "xa", dropout])
            paths["dropped"] = "interaction.dropout"
    body["ops"] = ops
    if readout is not None:
        residual(readout, core.head.readouts[0])
    return paths


def bind(core, cutoff, name):
    spec = residual_template(core, name, cutoff, core.blocks[0].dim_feature_in, feature_mode="layers")
    keys = spec["blocks"].keys()
    paths = _specialize(core, spec["blocks"]["layer0"], spec.get("readout"))
    head = {key: f"readouts.{i}" for i, key in enumerate(keys)} if "readout" in spec else {}
    ports = {key: ((), ("x_out",)) for key in keys}
    bind_interactions(core, name, spec, ports, {key: paths for key in keys}, seed={}, head=head,
                      boundary=dict(dense_activations=("xi", "source")))
    core._match_training_dropout = "dropped" in paths
    core._joint_cpu_force_inference = True
    core._joint_cuda_force_inference = True


def _emit(graph, op, layer, nodes, owner):
    if op.kind == "channel_scale":
        return graph.call_function(operator.mul, (layer, *nodes))


def lower_block(program, inputs, paths):
    program = activated_projections(program, paths, only={"xi", "source"})
    return lower(program, inputs, True, bindings=paths, emit_bound_module=_emit)


def step(block, state, ctx):
    layer = block.interaction
    x = state.scalar
    if (
        _instrumented(layer, layer.dropout)
        or torch.is_autocast_enabled(x.device.type)
        or (not torch.compiler.is_compiling() and not block.training and md_cuda_enabled(x))
    ):
        return None
    (updated,) = _fn(block, ctx)(
        block,
        x=x,
        rbf=ctx.rbf,
        i=ctx.receiver,
        j=_sender_indices(ctx),
        n=ctx.num_nodes,
        radial_cache=_radial_cache(ctx),
    )
    return state._replace(scalar=updated)
