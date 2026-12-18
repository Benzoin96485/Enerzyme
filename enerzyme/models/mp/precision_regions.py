"""Static precision boundaries in the post-Core tensor field graph."""

from __future__ import annotations

from .dataflow import layer_flow
from .nn.guards import can_inline


def unconditional(layer):
    return not (
        layer.train_only or layer.eval_only or layer.test_only or layer.test_exclude
    )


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
