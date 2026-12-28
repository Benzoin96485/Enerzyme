"""BiKNN geometry shared by preset and programmable attention layers."""

import warnings

import torch

from ..layers._base_layer import BaseFFLayer
from ..mp.radial_stack import register_radial_inputs
from .graph_preprocess import build_graph_attention_data
from .radius_graph import prepare_biknn
from .smearing import SiLUSmearing


class BiKNNTopology:
    input_fields = ("biknn_graph", "Ra", "Za", "batch_seg", "cell")
    topology_fields = ("Ra", "batch_seg", "cell")

    def prepare_force_topology(self, Ra, batch_seg, cell):
        return prepare_biknn(Ra, batch_seg, cell, self.graph_params)


class BiKNNGeometryLayer(BaseFFLayer):
    """Expand distances and directions on the discrete neighbor ordering."""

    _uses_prepared_topology = True
    _joint_cpu_force_inference = True
    _version = 2

    def __init__(self, params):
        super().__init__(input_fields={"Ra", "Za", "batch_seg", "cell"}, output_fields={"biknn_graph"})
        self.params = params
        # SiLU has a learned affine map. It must be created before the
        # optimizer sees the model, never during a coordinate derivative.
        self.distance_map = (SiLUSmearing(num_output=params.edge_distance_expansion_size)
                             if params.distance_function == "silu" else None)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, *args):
        if self.distance_map is not None and local_metadata.get("version") == 1:
            path = prefix + "distance_map."
            if not any(key.startswith(path) for key in state_dict):
                warnings.warn("Legacy BiKNN checkpoints did not store the SiLU distance map. "
                              "Keeping its current initialization.", stacklevel=2)
                self.distance_map.state_dict(destination=state_dict, prefix=path)
        super()._load_from_state_dict(state_dict, prefix, local_metadata, *args)

    def get_output(self, Ra, Za, batch_seg, cell=None, _prepared_topology=None):
        graph = build_graph_attention_data(Ra, Za, batch_seg, hparams=self.params, cell=cell,
                                           prepared=_prepared_topology, distance_map=self.distance_map)
        return {"biknn_graph": graph}


def register_biknn(core, *, invariant_input):
    if invariant_input:
        # CUDA Inductor can drop a contribution to the FP32 coordinate VJP
        # through concatenated angular features. A later energy backward
        # still agrees with eager, so guard the returned force itself.
        core._cuda_force_inference_option = {"force_pointwise_cat": True}
        core._cuda_force_inference_option_dtype = torch.float32
        # Older Inductor releases lack this guard. Keep the joint VJP
        # in AOTAutograd with ATen kernels when the option is unavailable.
        from ..layers.compiled_grad import supports_force_options

        if not supports_force_options(core._cuda_force_inference_option):
            core._force_inference_backends = {**getattr(core, "_force_inference_backends", {}),
                                              ("cuda", torch.float32): "aot_eager"}
    core._temporary_inputs = ("biknn_graph",)
    return register_radial_inputs(core, None, {}, biknn_graph=BiKNNGeometryLayer(core.embed.graph_params))
