from typing import Dict, Set, List, Optional, Union
from inspect import signature
from abc import ABC, abstractmethod
import torch
from torch import Tensor
from torch.nn import Module, Sequential
from torch_geometric.data import Data


def get_output_fields(func):
    key_type = signature(func).return_annotation.__args__[0]
    # if key_type is str:
    #     return set()
    # else:
    return set(key_type.__args__)


class BaseFFModule(ABC, Module):
    def __init__(self, input_fields: Optional[Set[str]]=None, output_fields: Optional[Set[str]]=None) -> None:
        super().__init__()
        
        # gather input fields
        if input_fields is None:
            input_fields = set()
            if output_fields is not None:
                for output_field in output_fields:
                    get_function = getattr(self, f"get_{output_field}", None)
                    if callable(get_function):
                        input_fields |= signature(get_function).parameters.keys() - {"self"}
            keys = signature(self.get_output).parameters.keys()
            if "relevant_input" in keys:
                if not input_fields:
                    raise KeyError("Input fields not specified!")
            else:
                input_fields |= keys - {"self"}
        self._input_fields = set(input_fields)
        
        # gather output fields
        if output_fields is None:
            key_type = signature(self.get_output).return_annotation.__args__[0]
            if key_type is str:
                raise KeyError("Output fields not specified!")
            else:
                output_fields = set(key_type.__args__)
        self._output_fields = set(output_fields)

        self._relevant_fields = self._input_fields | self._output_fields
        self._name_mapping = dict()
        for field_name in self._relevant_fields:
            self._name_mapping[field_name] = field_name

        self.adapted_relevant_fields = False

    def _get_relevant_input_fields(self, net_input_fields: Optional[Set[str]]=None) -> Set[str]:
        new_input_fields = self.get_relevant_input_fields(net_input_fields)
        self._input_fields |= new_input_fields
        self._relevant_fields |= new_input_fields
        for field_name in new_input_fields:
            if field_name not in self._name_mapping:
                self._name_mapping[field_name] = field_name
        self.adapted_relevant_fields = True

    def get_relevant_input_fields(self, net_input_fields: Optional[Set[str]]=None) -> Set[str]:
        return self._input_fields

    @torch.compiler.assume_constant_result
    def _compiled_input_fields(self, keys, _layer_id):
        # Freeze the first schema on the actual layer, outside Dynamo's guards
        # on the initialization flag. id(self) guards this trace against reuse
        # on another, still uninitialized instance of the same layer type.
        if not self.adapted_relevant_fields:
            self._get_relevant_input_fields(dict.fromkeys(keys).keys())
        return tuple(self._input_fields)

    @abstractmethod
    def get_output(self, **relevant_input: Dict[str, Tensor]) -> Dict[str, Tensor]:
        ...

    def _forward(self, net_input: Union[Dict[str, Tensor], Data], extra_inputs=None) -> Dict[str, Tensor]:
        relevant_input = dict()
        relevant_input_fields = self._input_fields
        if torch.compiler.is_compiling():
            if type(self).get_relevant_input_fields is not BaseFFModule.get_relevant_input_fields:
                relevant_input_fields = self._compiled_input_fields(tuple(net_input.keys()), id(self))
        elif not self.adapted_relevant_fields:
            self._get_relevant_input_fields(net_input.keys())
            relevant_input_fields = self._input_fields
        if isinstance(net_input, Data):
            net_output = net_input
            for k in relevant_input_fields:
                if k == "batch_seg":
                    relevant_input[k] = net_input["batch"]
                else:
                    relevant_input[k] = net_input.get(self._name_mapping.get(k, k), None)
        else:
            net_output = net_input.copy()
            for k in relevant_input_fields:
                relevant_input[k] = net_input.get(self._name_mapping.get(k, k), None)
        if extra_inputs is not None:
            relevant_input.update(extra_inputs)
        relevant_output = self.get_output(**relevant_input)
        for k in self._output_fields:
            new_k = self._name_mapping[k]
            if k in relevant_output:
                net_output[new_k] = relevant_output[k]
        return net_output


class BaseFFLayer(BaseFFModule):
    def __init__(self, 
        input_fields: Optional[Set[str]]=None, 
        output_fields: Optional[Set[str]]=None,
        train_only: bool=False,
        eval_only: bool=False,
        test_only: bool=False,
        test_exclude: bool=False
    ) -> None:
        super().__init__(input_fields, output_fields)
        self.train_only = train_only
        self.eval_only = eval_only
        self.test_only = test_only
        self.test_exclude = test_exclude

    def reset_field_name(self, **mapping: Dict[str, str]) -> None:
        self._relevant_fields = self._input_fields | self._output_fields
        for k, v in mapping.items():
            if k in self._relevant_fields:
                self._name_mapping[k] = v
            else:
                raise KeyError(f"{k} is not a relevant field name!")

    def get_output(self, **relevant_input: Dict[str, Tensor]) -> Dict[str, Tensor]:
        relevant_output = dict()
        for k in self._output_fields:
            relevant_output[k] = getattr(self, f"get_{k}")(**relevant_input)
        return relevant_output

    def forward(self, net_input: Dict[str, Tensor]) -> Dict[str, Tensor]:
        if self.train_only and not self.training:
            return net_input
        if self.eval_only and self.training:
            return net_input
        return self._forward(net_input)


class BaseFFCore(BaseFFModule):
    def __init__(self, input_fields: Optional[Set[str]]=None, output_fields: Optional[Set[str]]=None):
        super().__init__(input_fields, output_fields)
        self.pre_sequence = Sequential()
        self.post_sequence = Sequential()
        self.test_mode = False

    def forward(self, net_input, *, _ase_force=None):
        if torch.compiler.is_compiling():
            from .compiled_grad import (
                compiled_coordinate_vjp, compiling_fullgraph, forward_with_coordinate_gradients, retained_inference,
                inductor_force_device, uses_cpu_inductor_forces, native_forces,
                compiled_cpu_forces_with_options, cpu_inductor_options,
            )

            # A graph break inside a VJP discards the whole energy trace. In
            # normal inference the ordinary stack can compile on both sides
            # of a break and autograd can differentiate the compiled pieces.
            native = (getattr(self, "_native_cpu_inductor_forces", False) if self.training else
                      getattr(self, "_native_cpu_inductor_force_inference", False))
            partitioned = getattr(self, "_partitioned_cpu_inductor_force_inference", None)
            if not self.training and partitioned is not None and compiling_fullgraph():
                native = partitioned
            devices = ("cpu",)
            norm_dtype = getattr(self, "_partitioned_norm_force_dtype", None)
            if norm_dtype is not None and (self.training or compiling_fullgraph()):
                # This model's norm uses FP32 even in a double-precision stack.
                # Ordinary inference partitions the norm, training needs its
                # native double backward through the full coordinate graph.
                native, devices = norm_dtype, ("cpu", "cuda")
            dtype = native if isinstance(native, torch.dtype) else None
            device = (inductor_force_device(self, net_input, devices=devices, include_eval=not self.training, dtype=dtype)
                      if native is True or dtype is not None else None)
            if device is not None:
                if dtype is not None:
                    name = getattr(self, "architecture", type(self).__name__)
                    message = (f"Fullgraph {dtype} {device.upper()} forces for {name} require native derivatives. "
                               "Use ordinary torch.compile or fullgraph with backend='eager' or 'aot_eager'.")
                else:
                    message = ("Fullgraph CPU force training requires an eager backend for this model"
                               if self.training else "Fullgraph CPU force inference requires an eager backend "
                               "for reusable energy derivatives in this model")
                torch._assert(not compiling_fullgraph(), message)
                return native_forces(self, net_input)
            option = getattr(self, "_cpu_force_training_option" if self.training
                             else "_cpu_force_inference_option", None)
            if option and uses_cpu_inductor_forces(self, net_input, include_eval=not self.training):
                required = (option,) if isinstance(option, str) else option
                overrides = cpu_inductor_options(required)
                if compiling_fullgraph():
                    for name, value in zip(required, overrides):
                        torch._assert(value == 1, f"Fullgraph CPU forces for this preset require {name}=1")
                elif all(value is None or value == 1 for value in overrides):
                    return compiled_cpu_forces_with_options(self, net_input, required)
                else:
                    return native_forces(self, net_input)
            if compiling_fullgraph():
                return forward_with_coordinate_gradients(self, net_input)
            if self.training:
                return compiled_coordinate_vjp(self, net_input)
            joint = (getattr(self, "_joint_cpu_force_inference", False)
                     and uses_cpu_inductor_forces(self, net_input, include_eval=True))
            return retained_inference(self, net_input, joint=joint)
        if _ase_force is not None:
            return self._run_layers(net_input, _ase_force=_ase_force)
        return self._run_layers(net_input)

    def _run_layers(self, net_input, *, prepared_topology=None, _ase_force=None):
        for layer in self.pre_sequence:
            if layer.test_only and not self.test_mode:
                continue
            elif layer.test_exclude and self.test_mode:
                continue
            else:
                net_input = layer(net_input)
        if prepared_topology is None:
            net_output = self._forward(net_input)
        else:
            net_output = self._forward(net_input, extra_inputs={"_prepared_topology": prepared_topology})
        for position, layer in enumerate(self.post_sequence):
            if layer.test_only and not self.test_mode:
                continue
            elif layer.test_exclude and self.test_mode:
                continue
            else:
                # ASE can combine the final ensemble force and its mean reduction.
                if layer is _ase_force and position == len(self.post_sequence) - 2:
                    return layer.reduce_mean_force(net_output, self.post_sequence[-1])
                net_output = layer(net_output)
        return net_output
    
    def adopt_radius_stack(self, built_layers: List[Module], *, vectors: bool = True) -> None:
        """Place radius geometry, embeddings, and post-core heads around this Core.

        The Core inserts its own :class:`DistanceLayer` (``vij_lr``). A
        ``DistanceLayer`` already listed in ``built_layers`` is skipped.
        :class:`RangeSeparationLayer` index fields are renamed from the
        long-range names onto ``idx_i`` / ``idx_j``. Everything before the
        Core goes into ``pre_sequence``; everything after goes into
        ``post_sequence``.
        """
        from .geometry import DistanceLayer, RangeSeparationLayer

        self.calculate_distance = DistanceLayer()
        if vectors:
            self.calculate_distance.with_vector_on("vij_lr")
        self.calculate_distance.reset_field_name(Dij="Dij_lr")
        self.pre_sequence.append(self.calculate_distance)
        pre_core = True
        for layer in built_layers:
            if layer is self:
                pre_core = False
                continue
            if pre_core:
                if isinstance(layer, DistanceLayer):
                    continue
                if isinstance(layer, RangeSeparationLayer):
                    layer.reset_field_name(idx_i_lr="idx_i", idx_j_lr="idx_j")
                self.pre_sequence.append(layer)
            else:
                self.post_sequence.append(layer)

    @abstractmethod
    def build(self, built_layers: List[Module]) -> None:
        ...
