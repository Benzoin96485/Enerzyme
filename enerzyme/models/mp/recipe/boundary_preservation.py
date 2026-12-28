"""Validate the replacements at the boundary between typed IR and native state.

A binding declares the values supplied by its caller. Each rule discharges
one such premise against the live owner and constructs the program after
substitution. The caller must still prove both the incoming optimization
and equality to the *actual* program received by lower().
"""

from dataclasses import replace
import math

import torch
from torch import nn

from ..dataflow import Dataflow
from ..nn.activation import ShiftedSoftplus, Swish
from ..nn.mlp import DenseLayer
from .ir import Port


LAWS = {
    "buffer_scale": "Replace multiplication or division by a literal with multiplication by the same "
                    "fixed embedding factor or its reciprocal, broadcast over all rows.",
    "dense_activation": "Apply the private affine output's activation inside the original dense owner.",
    "cached_dyad": "Use the same ordered unit-vector tensor power with the Cartesian axes flattened in order.",
    "smooth_direction": "The radial provider supplies the displacement divided by the same guarded norm.",
    "packed_gram": "Select the upper triangle in the original order, with unit diagonal and sqrt(2) off diagonal.",
    "unused_views": "Removing unread projections of a split and their shape-only views preserves all returned values.",
}


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _step(law, op, **facts):
    return dict(law=law, inputs=list(op.inputs), outputs=list(op.outputs), **facts)


def _scale(program, core, mode, steps):
    from .model_symmetry import _standard

    path = core.block_recipe["embedding_bindings"]["neighbor_scale"]
    _check(mode in ("scale", "divide") and _standard(core.embed), "Unverified scale provider.")
    buffer = core.embed.get_buffer(path)
    _check(buffer.ndim == 0 and buffer.is_floating_point() and not buffer.requires_grad
           and buffer.device.type != "meta", "The embedding scale must be a fixed scalar.")
    value = float(buffer)
    _check(math.isfinite(value) and value > 0, "Expected a finite positive neighbor factor.")
    key = "_neighbor_scale"
    _check(key not in program.ports, "Neighbor factor shadows a source value.")
    ops = []
    for op in program.ops:
        if op.kind == mode:
            _check(len(op.inputs) == 1 and type(op.literal) in (int, float) and op.literal == value,
                   f"Embedding factor differs from the source at {op.name}.")
            steps.append(_step("buffer_scale", op, buffer="embed." + path, value=value, reciprocal=mode == "divide"))
            op = replace(op, kind="mul", inputs=(*op.inputs, key), literal=None)
        ops.append(op)
    return replace(program, ports={**program.ports, key: Port("node", "0e", 1)}, ops=ops)


def _activation(op, layer):
    if op.kind == "scale":
        return op.literal == 1 and layer is None
    if op.kind == "silu" and type(layer) is nn.SiLU:
        return not layer.inplace
    kind = {"silu": Swish, "shifted_softplus": ShiftedSoftplus}.get(op.kind)
    if kind is None or type(layer) is not kind or not layer.simple:
        return False
    return (layer._activation_fn == kind.simple_activation_fn.__get__(layer) and
            (kind is not ShiftedSoftplus or layer.log2 == math.log(2.0)))


def _activate(program, owner, paths, names, steps):
    from .model_symmetry import _standard

    flow = Dataflow(program.ops, program.returns)
    aliases, ops = {}, []
    for op in program.ops:
        if op.name not in names:
            ops.append(replace(op, inputs=tuple(aliases.get(k, k) for k in op.inputs)))
            continue
        key, = op.inputs
        affine = flow.private(key, "linear", "linear_no_bias")
        _check(affine is not None and affine.outputs == (key,) and op.outputs == (op.name,),
               f"Dense activation at {op.name} would change a shared value.")
        path = paths[key]
        layer = owner.get_submodule(path)
        width = program.ports[key].width
        _check(type(layer) is DenseLayer and all(_standard(m) for m in layer.modules())
               and layer.shallow_ensemble_size == 1 and tuple(layer.weight.shape) ==
               (width, program.ports[affine.inputs[0]].width)
               and (layer.bias is None if affine.kind == "linear_no_bias" else
                    layer.bias is not None and tuple(layer.bias.shape) == (width,))
               and _activation(op, layer.activation_fn),
               f"Unverified dense activation or affine parameters at {path}.")
        aliases[op.name] = key
        steps.append(_step("dense_activation", op, path=path, activation=op.kind))
    _check(set(aliases) == set(names), "Missing dense activation in the source program.")
    return replace(program, ops=ops, returns=tuple(aliases.get(k, k) for k in program.returns))


def _dyads(program, core, owner, vector, extra, steps):
    from ...camp.moment import CAMPEmbed
    from .model_symmetry import _standard

    _check(type(core.embed) is CAMPEmbed and _standard(core.embed)
           and core.embed.max_rank >= owner.atomic.max_v and vector == "bond_vector"
           and vector in program.fixed_inputs and program.ports[vector] == Port("edge", "1o", 1),
           "Missing ordered tensor-power provider for the edge vectors.")
    ops = []
    powers = {}
    for op in program.ops:
        if op.kind != "cartesian_dyad":
            ops.append(op)
            continue
        rank = op.literal
        _check(op.inputs == (vector,) and type(rank) is int and 1 <= rank <= owner.atomic.max_v
               and rank not in powers and program.ports[op.name].shape == (3**rank, 1),
               f"Invalid cached power or source at {op.name}.")
        powers[rank] = op.name
        steps.append(_step("cached_dyad", op, rank=rank, width=3**rank))
    _check(set(powers) == set(range(1, owner.atomic.max_v + 1)), "Incomplete Cartesian power sequence.")
    extra.extend(powers[rank] for rank in sorted(powers))
    _check(all(vector not in op.inputs for op in ops) and vector not in program.returns,
           "The displacement is still needed after substituting tensor powers.")
    return replace(program, ops=ops, fixed_inputs=tuple(k for k in program.fixed_inputs if k != vector))


def _direction(program, core, field, steps):
    from ...layers.dpa4c_radial import DISTANCE_EPS, DPA4CRadialLayer
    from .model_symmetry import _standard

    mapped = core._name_mapping.get(field, field)
    providers = [layer for layer in core.pre_sequence
                 if any(layer._name_mapping[k] == mapped for k in layer._output_fields)]
    _check(len(providers) == 1 and type(providers[0]) is DPA4CRadialLayer, "Unverified smooth direction provider.")
    provider = providers[0]
    _check(_standard(provider) and field == "smooth_edge_direction" and provider.cache_direction
           and not (provider.test_only or provider.test_exclude or provider.train_only or provider.eval_only)
           and provider._name_mapping[field] == mapped and provider._name_mapping["vij_sr"] ==
           core._name_mapping.get("vij_sr", "vij_sr"), "The cached direction needs the same displacement.")
    ops = []
    for op in program.ops:
        if op.kind == "cartesian_harmonics":
            _check(op.inputs == ("bond_vector",) and "bond_vector" in program.fixed_inputs
                   and op.literal["epsilon"] == DISTANCE_EPS and not op.literal.get("pre_normalized"),
                   "The cached direction uses a different guard or vector.")
            steps.append(_step("smooth_direction", op, field=mapped, epsilon=DISTANCE_EPS))
            op = replace(op, literal={**op.literal, "pre_normalized": True})
        else:
            _check("bond_vector" not in op.inputs, "Cannot replace a second use of the raw displacement.")
        ops.append(op)
    _check("bond_vector" not in program.returns, "The block returns raw displacements.")
    return replace(program, ops=ops)


def _grams(program, owner, paths, path, steps):
    from .descriptor import _degree

    readout = owner.get_submodule(path)
    ops = []
    for op in program.ops:
        if op.kind == "channel_gram":
            port = program.ports[op.inputs[0]]
            degree = _degree(port)
            _check(paths[op.name] == path and readout.degree_channels[degree] == port.width,
                   f"Changed Gram owner or width at {op.name}.")
            start, stop = readout.gram_offsets[degree-1:degree+1]
            index, mask = readout.gram_index, readout.gram_offdiag
            offset = sum(w * (w + 1) // 2 for w in readout.degree_channels[1:degree])
            _check(index.dtype == torch.long and mask.dtype == torch.bool and index.device.type != "meta"
                   and index.device == mask.device and type(start) is int and type(stop) is int
                   and offset == start < stop <= index.numel(), f"Invalid Gram table at {op.name}.")
            row, col = torch.triu_indices(port.width, port.width)
            _check(torch.equal(index[start:stop].cpu(), row * port.width + col)
                   and torch.equal(mask[start:stop].cpu(), row != col),
                   f"Different Gram column order or off-diagonal scaling at {op.name}.")
            steps.append(_step("packed_gram", op, degree=degree, width=port.width, path=path))
            op = replace(op, literal=degree)
        ops.append(op)
    return replace(program, ops=ops)


def specialize(program, core, owner, name, paths, fn):
    """Return the proven substitution, retaining all unmodified operations."""
    binding = core.block_recipe
    boundary = binding["boundary"]
    _check(boundary.keys() <= {"neighbor_scale", "ordered_dyads", "smooth_direction", "gram_tables",
                               "dense_activations"}, "Unknown native input contract.")
    if name == binding.get("embedding_program"):
        # The seed precedes the native substitutions in the interaction.
        # Its own typed operands, order and generated graph must still agree.
        _check(owner is core.embed and tuple(binding["embedding_ports"][0]) == fn.meta["enerzyme_extra_inputs"],
               "Different embedding inputs.")
        return program, []
    extra = list(binding["interaction_ports"][name][0])
    steps = []
    if "neighbor_scale" in boundary:
        program = _scale(program, core, boundary["neighbor_scale"], steps)
        extra.append("_neighbor_scale")
        if any(op.kind == "species_linear" for op in program.ops):
            extra.append("_atomic_numbers")
    if "dense_activations" in boundary:
        program = _activate(program, owner, paths, boundary["dense_activations"], steps)
    if "ordered_dyads" in boundary:
        program = _dyads(program, core, owner, boundary["ordered_dyads"], extra, steps)
    if "smooth_direction" in boundary:
        program = _direction(program, core, boundary["smooth_direction"], steps)
    if "gram_tables" in boundary:
        program = _grams(program, owner, paths, boundary["gram_tables"], steps)
    _check(tuple(extra) == fn.meta["enerzyme_extra_inputs"], "Different native input order or cache slots.")
    removed = fn.meta.get("enerzyme_unused_views")
    if removed:
        _check(set(removed) <= {"split_item", "unflatten", "transpose"}, "Unexpected eliminated operation.")
        steps.append(dict(law="unused_views", inputs=[], outputs=[], operations=list(removed)))
    return program, steps
