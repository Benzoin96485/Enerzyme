"""Select magnetic supervision before AOTAutograd constructs the backward graph."""

import torch

from ..layers.compiled_grad import (
    _prepare_radius_graph, float64_cuda_reduction_scope, forward_with_coordinate_gradients,
    has_force_hooks, has_module_hooks,
)
from .stages import independent_magnetic_readout


def compile_magnetic_moments(model, *, backend="inductor"):
    """Return a callable producing only Ma on a standard CHGNet stack.

    Keep the model's parameters and training mode. Taking Ma from a compiled
    multi-output graph can give unused energy parameters explicit zero
    gradients. Returning just Ma at the trace boundary preserves absent
    gradients, including those of the final atom update.
    """
    from torch._dynamo import config

    def check_head():
        if "atom_feature_charge" not in model._output_fields or independent_magnetic_readout(model) is None:
            raise ValueError("compile_magnetic_moments requires the standard CHGNet magnetic and energy heads")

    check_head()

    def select(inputs, edges, topology):
        fields = forward_with_coordinate_gradients(model, inputs, edges, topology, skip_post=(1, 2, 3))
        return fields["Ma"]

    # Keep the same single-output function on Dynamo's eager fallback when
    # a sequence of models or sparse shapes exhausts the compilation cache.
    compiled = torch.compile(select, backend=backend)

    def predict(inputs):
        check_head()
        # Hooks may inspect or modify fields in the skipped post-stack.
        if has_module_hooks(model) or has_force_hooks(model):
            return model(inputs)["Ma"]
        edges, topology = _prepare_radius_graph(model, inputs)
        with (
            config.patch(capture_dynamic_output_shape_ops=True, capture_scalar_outputs=True),
            float64_cuda_reduction_scope(model, inputs),
        ):
            return compiled(inputs, edges, topology)

    return predict
