"""Static precision boundaries in the post-Core tensor field graph."""

from __future__ import annotations

from .dataflow import layer_flow
from .nn.guards import can_inline


def unconditional(layer):
    return not (
        layer.train_only or layer.eval_only or layer.test_only or layer.test_exclude
    )


def geometry_boundary(model):
    """Can the first coordinate reader return its graph in a narrower dtype?

    Keep the original position leaf live until the final force calculation.
    Do not move a weight or buffer shared with the rest of the model.
    """
    from ..layers._base_layer import BaseFFCore, BaseFFLayer, BaseFFModule
    from ..layers.gradient import ForceLayer

    if (not model.pre_sequence or not model.post_sequence
            or type(model)._execute_layers is not BaseFFCore._execute_layers):
        return False
    first, last = model.pre_sequence[0], model.post_sequence[-1]
    if (not isinstance(first, BaseFFLayer) or type(first).forward is not BaseFFLayer.forward
            or type(first)._forward is not BaseFFModule._forward
            or type(first).get_relevant_input_fields is not BaseFFModule.get_relevant_input_fields
            or "Ra" not in first._input_fields or not first._output_fields
            or type(last) is not ForceLayer or not unconditional(first) or not unconditional(last)
            or any(layer._name_mapping.get("Ra", "Ra") != "Ra" for layer in (first, last))):
        return False
    for layer in (*model.pre_sequence, model, *list(model.post_sequence)[:-1]):
        if (not isinstance(layer, BaseFFModule) or isinstance(layer, ForceLayer)
                or any(layer._name_mapping.get(k, k) == "Ra" for k in layer._output_fields)):
            return False
    owned = {id(x) for x in (*first.parameters(), *first.buffers())}
    if owned:
        for source in (model.named_parameters, model.named_buffers):
            if any(id(x) in owned and not name.startswith("pre_sequence.0.")
                   for name, x in source(remove_duplicate=False)):
                return False
    return True


def affine_sources(layers, sink, field):
    """Walk private versions of a field backwards, nearest affine first.

    Crossing an unrelated layer is safe only when its declared reads describe
    everything it can see. A dynamic reader, callback or conditional producer
    must never see a temporary double, even in a different model mode.
    """
    from ..layers._base_layer import BaseFFLayer, BaseFFModule
    from ..layers.denormalize import AtomicAffineLayer

    if not unconditional(sink) or sink._name_mapping[field] != field:
        return
    start = len(layers)
    for layer in reversed(layers):
        if (
            not isinstance(layer, BaseFFLayer)
            or type(layer).forward is not BaseFFLayer.forward
            or type(layer)._forward is not BaseFFModule._forward
            or type(layer).get_relevant_input_fields
            is not BaseFFModule.get_relevant_input_fields
            or not can_inline(layer)
            or any(
                k in vars(layer)
                for k in ("get_output", "_forward", "get_relevant_input_fields")
            )
        ):
            break
        start -= 1
    flow = layer_flow([*layers[start:], sink])
    pos = len(flow.ops) - 1
    while (pos := flow.private_input(pos, field)) is not None:
        layer = layers[start + pos]
        if (
            type(layer) is not AtomicAffineLayer
            or not unconditional(layer)
            or field not in layer.scales
            or field not in layer.shifts
            or any(k != v for k, v in layer._name_mapping.items())
        ):
            return
        yield start + pos


def bind_affines(layers, sink, field, count):
    """Widen one field only. Round back at the sink, even after model.to()."""
    if type(count) is not int or count < 0:
        raise ValueError("include_affines must be a nonnegative integer")
    if count:
        if sink.accumulation_precision != "float64":
            raise ValueError("include_affines requires accumulation_precision=float64")
        sources = list(affine_sources(layers or [], sink, field))
        if count > len(sources):
            raise ValueError(
                f"include_affines requires {count} private AtomicAffine producers of {field}"
            )
        dtype = layers[sources[0]].scales[field]
        sink.register_buffer("_public_dtype", dtype.new_empty(0), persistent=False)
        for index in sources[:count]:
            layer = layers[index]
            if field not in layer._wide_fields:
                layer._wide_fields = (*layer._wide_fields, field)
    sink.include_affines = count
