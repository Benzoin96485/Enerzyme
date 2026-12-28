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
                # Iterating homogeneous Data avoids list(PyG KeysView) on Dynamo 2.5.
                keys = (name for name, _ in net_input) if isinstance(net_input, Data) else net_input.keys()
                relevant_input_fields = self._compiled_input_fields(tuple(keys), id(self))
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
            # Dynamo 2.5 treats dict.copy() as the original source when
            # reconstructing a returned dictionary, dropping added fields.
            net_output = {**net_input} if torch.compiler.is_compiling() else net_input.copy()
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

    def _apply(self, fn, recurse=True):
        # A configuration can install a measured policy on CPU before
        # .to(device, dtype). The candidate graphs depend on both. Rebuild
        # after child kernels have moved, keeping the original measurements
        # and all runtime target checks. Static / receiver plans are separate.
        result = super()._apply(fn, recurse=recurse)
        policy = getattr(getattr(self, "layer_plan", None), "policy", None)
        if policy is not None:
            from ..mp.fusion import plan_layers

            self.layer_plan = plan_layers(self, policy=policy)
        return result

    def forward(self, net_input, *, _readout=None):
        # An explicit mixed policy relies on receiving the original FP64
        # graph. Promoting already narrowed coordinates here loses that input.
        if getattr(self, "precision_input_dtype", None) is not None:
            if not isinstance(net_input, dict) or not torch.is_tensor(net_input.get("Ra")):
                raise ValueError("The input precision policy needs a graph dictionary with Cartesian coordinates.")
            if net_input["Ra"].dtype != self.precision_input_dtype:
                raise ValueError(f"Precision policy requires {self.precision_input_dtype} inputs for Ra.")
            for name, value in net_input.items():
                if torch.is_tensor(value) and value.is_floating_point() and value.dtype != self.precision_input_dtype:
                    raise ValueError(f"Precision policy requires {self.precision_input_dtype} inputs, got {name} in {value.dtype}.")
            if torch.is_autocast_enabled(net_input["Ra"].device.type):
                raise ValueError("Run the input precision policy outside autocast.")
        if torch.compiler.is_compiling():
            from .compiled_grad import (
                compiled_coordinate_vjp, compiling_fullgraph, forward_with_coordinate_gradients, retained_inference,
                inductor_force_device, force_backend, native_forces, using_inductor,
                compiled_forces_with_options, cpu_force_options, inductor_options, requires_native_force_training,
                _LEGACY_CPU_SCATTER, _force_coordinates, compile_cpu_scatter, cpu_scatter_options,
            )

            if requires_native_force_training(self, net_input):
                torch._assert(not compiling_fullgraph(),
                              "This model needs native force-loss derivatives at this precision. "
                              "Use ordinary torch.compile or float64.")
                return native_forces(self, net_input)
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
            backend = force_backend(self, net_input)
            if backend is not None and using_inductor():
                torch._assert(not compiling_fullgraph(),
                              f"These derivatives require fullgraph with backend='{backend}' "
                              "or ordinary torch.compile.")
                if self.training:
                    return compiled_coordinate_vjp(self, net_input, backend=backend)
                return retained_inference(self, net_input, joint=True, backend=backend)
            stage = "training" if self.training else "inference"
            for device in ("cpu", "cuda"):
                key = f"_{device}_force_{stage}_option"
                option = getattr(self, key, None)
                if not option or not inductor_force_device(
                    self, net_input, devices=(device,), include_eval=not self.training, dtype=getattr(self, key + "_dtype", None)
                ):
                    continue
                required = cpu_force_options(option) if device == "cpu" else option
                overrides = inductor_options(tuple(required))
                if compiling_fullgraph():
                    for name, value in zip(required, overrides):
                        torch._assert(value == required[name],
                                      f"Fullgraph {device.upper()} forces for this preset require {name}={required[name]}")
                elif all(value is None or value == required[name] for name, value in zip(required, overrides)):
                    return compiled_forces_with_options(self, net_input, device, required)
                else:
                    return native_forces(self, net_input)
            if _LEGACY_CPU_SCATTER and using_inductor():
                coords = _force_coordinates(self, net_input, ("cpu", "cuda"), True, None)
                if coords is None:  # Also cover energy-only models.
                    coords = net_input.get("Ra")
                if coords is not None and coords.device.type == "cpu":
                    dropout = (torch.__version__ < (2, 6) and self.training
                               and getattr(self, "_match_training_dropout", False))
                    unsafe, explicit, dynamic = cpu_scatter_options(dropout)
                    if unsafe:
                        reason = ("Fullgraph CPU dropout training on PyTorch 2.5 requires "
                                  "an eager backend. Use ordinary torch.compile for Inductor." if dropout else
                                  "Fullgraph single-thread CPU scatter requires "
                                  "options={'cpp.dynamic_threads': True} on PyTorch 2.5 and 2.6.")
                        torch._assert(not compiling_fullgraph(), reason)
                        if explicit:
                            return native_forces(self, net_input)
                        # Dynamo 2.5 stores assume_constant_result in a
                        # shared global that a nested trace can overwrite.
                        shape_mode = None if dynamic is None else (True if dynamic else False)
                        return compile_cpu_scatter(self, net_input, shape_mode, dropout)
            if compiling_fullgraph():
                return forward_with_coordinate_gradients(self, net_input)
            if self.training:
                return compiled_coordinate_vjp(self, net_input)
            cpu_joint = getattr(self, "_joint_cpu_force_inference", False)
            cuda_joint = getattr(self, "_joint_cuda_force_inference", False)
            # An explicitly selected backend keeps control of graph lowering.
            # The validated inference override also needs a joint VJP when
            # the caller invokes its eager backend directly.
            joint = backend is not None
            if not joint and (cpu_joint or cuda_joint):
                device = inductor_force_device(
                    self, net_input, devices=("cpu", "cuda"), include_eval=True,
                    dtype=getattr(self, "_joint_force_inference_dtype", None),
                )
                joint = (cpu_joint and device == "cpu") or (cuda_joint and device == "cuda")
            return retained_inference(self, net_input, joint=joint)
        if _readout is not None:
            return self._run_layers(net_input, _readout=_readout)
        return self._run_layers(net_input)

    def _run_layers(self, net_input, *, prepared_topology=None, _readout=None):
        plan = None if torch.compiler.is_compiling() else getattr(self, "layer_plan", None)
        if plan is not None and plan.policy is not None:
            from ..mp.fusion_cost import workload_inputs
            with workload_inputs(self, net_input, readout=_readout):
                return self._execute_layers(net_input, plan, prepared_topology, _readout)
        return self._execute_layers(net_input, plan, prepared_topology, _readout)

    def _execute_layers(self, net_input, plan, prepared_topology, _readout):
        adaptive = plan is not None and plan.policy is not None
        projection = None
        boundary = getattr(self, "_precision_after_geometry", None)
        coordinates = net_input["Ra"] if boundary is not None else None
        stages = self.pre_sequence
        if getattr(self, "_precision_radial", False):
            from ..mp.precision_core import execute_radial_prefix

            net_input = execute_radial_prefix(self, net_input)
            stages = tuple(stages)[3:]
        for layer in stages:
            if layer.test_only and not self.test_mode:
                continue
            elif layer.test_exclude and self.test_mode:
                continue
            elif prepared_topology is not None and getattr(layer, "_uses_prepared_topology", False):
                net_input = layer._forward(net_input, extra_inputs={"_prepared_topology": prepared_topology})
            elif plan is not None and plan.boundary_projection and layer is self.pre_sequence[-1]:
                net_input, projection = plan.project_boundary(self, layer, net_input)
            else:
                net_input = plan.invoke(self, layer, net_input) if adaptive else layer(net_input)
            if boundary is not None and layer is self.pre_sequence[0]:
                # Every downstream reader, including a direct reader of Ra,
                # sees the same graph precision. Keep the casts on the tape.
                from ..mp.precision_core import _cast

                # A provider may publish several fields from a set. A stable
                # traversal gives the same cast sites across processes.
                net_input = _cast(dict(sorted(net_input.items())), boundary.dtype)
        extra = plan.core_inputs(self, net_input) if plan is not None else None
        if projection is not None:
            extra = {**(extra or {}), "_embed_projection": projection}
        if prepared_topology is not None:
            extra = {**(extra or {}), "_prepared_topology": prepared_topology}
        net_output = self._forward(net_input) if extra is None else self._forward(net_input, extra_inputs=extra)
        skip = None
        for position, layer in enumerate(self.post_sequence):
            if skip is not None and position <= skip:
                continue
            if layer.test_only and not self.test_mode:
                continue
            elif layer.test_exclude and self.test_mode:
                continue
            else:
                if boundary is not None and position == len(self.post_sequence) - 1:
                    # The final Force differentiates both the FP64 geometry
                    # path and every later branch through the original Ra.
                    net_output["Ra"] = coordinates
                if plan is not None and position in plan.pairs:
                    updated = plan.pairs_at(self, position, net_output)
                    if updated is not None:
                        net_output = updated
                        skip = plan.pair_end(position)
                        continue
                # An explicitly requested readout can combine a terminal
                # derivative with its consumers (ensemble mean or stress).
                if _readout is not None and layer is _readout[0] and position == _readout[1]:
                    result = _readout[2](net_output)
                    if result is not NotImplemented:
                        return result
                net_output = plan.invoke(self, layer, net_output) if adaptive else layer(net_output)
        return net_output
    
    def adopt_radius_stack(self, built_layers: List[Module], *, vectors: bool = True) -> None:
        """Place radius geometry, embeddings, and post-core heads around this Core.

        The Core inserts its own :class:`DistanceLayer` (``vij_lr``). A
        ``DistanceLayer`` before the Core supplies its reduction order.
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
                    self.calculate_distance._set_reduction(layer.distance_reduction)
                    continue
                if isinstance(layer, RangeSeparationLayer):
                    layer.reset_field_name(idx_i_lr="idx_i", idx_j_lr="idx_j")
                self.pre_sequence.append(layer)
            else:
                self.post_sequence.append(layer)

    @abstractmethod
    def build(self, built_layers: List[Module]) -> None:
        ...
