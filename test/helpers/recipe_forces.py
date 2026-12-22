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
    return compiled(model, data, edges, topology, post_pairs)
