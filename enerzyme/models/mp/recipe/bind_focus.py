"""Bind the DPA4 focus stack and DPA4C invariant descriptor to live parameters."""

from dataclasses import replace
import math

import torch

from ..block import FnBlock
from ..equivariant.body_order import bispectrum_contraction, vector_tensor_invariants
from ..nn.descriptor import channel_gram
from .bind import _fn, _instrumented, bind_interactions
from .descriptor import _degree
from .focus_templates import make_template
from .lower import lower
from .optimize import subprogram


def _project_radial(conv, layer, values):
    # The mixer reads only m=0 rows. Preserve the native checkpoint's row map.
    index = conv.degree_index_m
    if conv.radial_mixer is not None:
        index = index[: conv.lmax + 1]
    return layer(values).index_select(1, index)


def _focus_attention(conv, bias, logits, window, receiver, nodes):
    return conv.aggregate.weights(logits.unflatten(-1, bias.shape), window, receiver, nodes, bias, conv.eps)


def _gram(readout, block, degree):
    start, stop = readout.gram_offsets[degree - 1 : degree + 1]
    offdiag = readout.gram_offdiag[start:stop]
    scale = torch.ones_like(offdiag, dtype=block.dtype).masked_fill_(offdiag, math.sqrt(2.0))
    return channel_gram(block, readout.gram_index[start:stop], scale)


def _cubic(readout, degrees, *inputs):
    idx = readout.triples.index(degrees)
    if degrees == (1, 1, 2):
        full, quartic = vector_tensor_invariants(*inputs)
    else:
        start, stop = readout.coupling_offsets[idx : idx + 2]
        shape = tuple(2 * d + 1 for d in degrees)
        full = bispectrum_contraction(readout.coupling[start:stop].reshape(shape).to(inputs[0]), *inputs)
    start, stop = readout.probe_offsets[idx : idx + 2]
    value = full.index_select(1, readout.probe_index[start:stop]) * readout.probe_scale[start:stop].to(full)
    return (value, quartic) if degrees == (1, 1, 2) else value


def _emit(graph, op, layer, nodes, owner):
    call = graph.call_function
    if op.kind == "linear_no_bias" and op.name == "radial":
        conv = call(getattr, (call(getattr, (owner, "module")), "so2_conv"))
        return call(_project_radial, (conv, layer, *nodes))
    if op.kind == "dynamic_degree_mix":
        return graph.call_method("_mix_m0", (layer, *nodes))
    if op.kind == "attention":
        conv = call(getattr, (call(getattr, (owner, "module")), "so2_conv"))
        return call(_focus_attention, (conv, layer, *nodes))
    if op.kind == "focus_gate" and op.literal["local"]:
        # Native local gates have a leading focus axis.
        args = tuple(graph.call_method("permute", (x, 2, 0, 1, 3)) for x in nodes)
        value = graph.call_method("__call__", (layer, *args))
        return graph.call_method("permute", (value, 1, 2, 0, 3))
    if op.kind in ("s2_grid", "s2_project"):
        return graph.call_method("to_grid" if op.kind == "s2_grid" else "from_grid", (layer, *nodes))
    if op.kind == "channel_gram":
        return call(_gram, (layer, *nodes, op.literal))
    if op.kind in ("vector_tensor_invariants", "gaunt_bispectrum"):
        degrees = (1, 1, 2) if op.kind == "vector_tensor_invariants" else op.literal[0]
        return call(_cubic, (layer, degrees, *nodes))
    return None


def lower_block(program, inputs, paths):
    if program.sphere is None:
        # Reuse the smooth direction and the packed native Gram offsets.
        def specialize(op):
            if op.kind == "cartesian_harmonics":
                return replace(op, literal=dict(op.literal, pre_normalized=True))
            if op.kind == "channel_gram":
                return replace(op, literal=_degree(program.ports[op.inputs[0]]))
            return op

        program = replace(program, ops=[specialize(op) for op in program.ops])
    elif any(op.kind == "so2_modulate" for op in program.ops):
        # The native degree_index_m already supplies every signed order.
        # Drop the standalone split, repeat and concatenate operations.
        ops = [
            replace(op, kind="mul", inputs=(op.inputs[0], "radial"), literal=None) if op.kind == "so2_modulate" else op
            for op in program.ops
        ]
        program = subprogram(replace(program, ops=ops), program.returns, inputs=inputs)
    return lower(program, inputs, True, bindings=paths, functional_activations=True, emit_bound_module=_emit)


def bind(core, cutoff, name):
    spec, seed, paths, head, ports = make_template(core, name)

    def prepare(block, program, local):
        return _FocusStep(block.module, block._fn) if isinstance(block, FnBlock) else block

    bindings = {key: paths.copy() for key in ports}
    boundary = dict(smooth_direction="smooth_edge_direction", gram_tables="readout") if name == "dpa4c" else None
    bind_interactions(core, name, spec, ports, bindings, seed=seed, head=head, prepare=prepare, boundary=boundary)
    core._joint_cpu_force_inference = True
    core._joint_cuda_force_inference = True
    if name == "dpa4":
        # Preserve split differentiation of the internal FP32 normalization for FP64 inputs.
        core._joint_force_inference_dtype = torch.float32


def descriptor_step(block, ctx, embedding, i, j, direction, rbf, window):
    # Keep all shape and endpoint checks in DPA4CBlock.raw_descriptor.
    if torch.is_autocast_enabled(embedding.device.type) or _instrumented(block.pair_film, block.readout):
        return None
    fn = _fn(block, ctx) if ctx is not None else block.fn
    (raw,) = fn(
        block,
        x=embedding,
        i=i,
        j=j,
        n=embedding.shape[0],
        rbf=rbf,
        window=window.reshape(-1, 1).to(embedding),
        extra=(direction.to(embedding).unsqueeze(-1),),
    )
    return raw


class _FocusStep(FnBlock):
    def forward(self, state, ctx):
        if torch.is_autocast_enabled(state.equi.device.type) or _instrumented(*self.module.modules()):
            return super().forward(state, ctx)
        cache = state.aux["edge_cache"]
        conv = self.module.so2_conv
        rotation = cache.D_full.index_select(1, conv.coeff_index_m)
        inverse = cache.Dt_full.index_select(2, conv.coeff_index_m) * conv.inv_rescale_full[None, :, None]
        (value,) = _fn(self, ctx)(
            self,
            extra=(state.equi.squeeze(2), state.edge),
            i=cache.dst,
            j=cache.src,
            n=ctx.num_nodes,
            window=cache.edge_env,
            wigner=rotation,
            inverse=inverse,
        )
        return state._replace(equi=value.unsqueeze(2))
