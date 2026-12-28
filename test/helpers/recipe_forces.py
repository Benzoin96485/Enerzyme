"""Dynamo checks for the differentiable part of a prepared recipe graph."""

import torch

from enerzyme.models.layers.compiled_grad import (
    _post_pair_indices,
    _prepare_radius_graph,
    forward_with_coordinate_gradients,
)
from enerzyme.diagnostics.harness import clone_batch


def fullgraph_forces(model, batch):
    """Fix only the discrete topology outside the coordinate VJP."""
    model.train()
    data = clone_batch(batch, torch.float64)
    data["Ra"].requires_grad_(True)
    edges, topology = _prepare_radius_graph(model, data)
    assert edges is not None
    if model.requires.topology:
        assert topology is not None
    post_pairs = _post_pair_indices(model, data)
    compiled = torch.compile(forward_with_coordinate_gradients, backend="eager", fullgraph=True)
    # The production VJP enables dynamic cutoff lengths and molecule counts
    # locally. Fullgraph mode on 2.5 otherwise rejects even a segment sum.
    with torch._dynamo.config.patch(capture_dynamic_output_shape_ops=True, capture_scalar_outputs=True):
        return compiled(model, data, edges, topology, post_pairs)
