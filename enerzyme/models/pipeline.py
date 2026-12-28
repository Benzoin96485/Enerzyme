"""Build force fields from a preset and its configured pipeline of layers."""

from inspect import Parameter, signature
from typing import Any, Callable, Dict, List, Literal, Optional

from torch.nn import Module

from ..utils import logger
from . import layers as Layers
from ._e3nn_codegen import DEFAULT_DUAL_PRESETS, IRREPS_PRESETS, construction_lock, traceable_e3nn_kernels


def build_layer(layer: Callable, layer_params: Dict[str, Any], build_params: Dict[str, Any], built_layers: Optional[Dict[str, Module]]=None) -> Module:
    final_params = dict()
    var_keyword = False
    for name, attr in signature(layer).parameters.items():
        if name in layer_params:
            final_params[name] = layer_params[name]
        elif name in build_params:
            final_params[name] = build_params[name]
        elif name == "built_layers" and built_layers is not None:
            final_params[name] = built_layers
        else:
            if attr.kind == Parameter.VAR_KEYWORD:
                var_keyword = True
            elif attr.default is attr.empty:
                raise TypeError(f"{name} value should be provided")
    if var_keyword:
        for key, value in layer_params.items():
            if key not in final_params:
                final_params[key] = value
    return layer(**final_params)


# Adding only execution settings to a preset must keep its physical defaults.
_EXECUTION_SETTINGS = frozenset({
    "block_backend", "fuse_layers", "e3nn_codegen", "cuda_force_inference", "precision_spans", "distance_reduction",
})


def build_model(
    architecture: str,
    layer_params: Optional[List[Dict[Literal["name", "params"], Any]]]=None,
    build_params: Optional[Dict]=None,
    verbose: int=1
) -> Module:
    from .ff import get_ff_core
    from .mp.recipe.ir import check_recipe_placement
    from .presets import get_architecture

    Core, default_build_params, default_layer_params = get_ff_core(architecture)
    preset = get_architecture(architecture).name
    check_recipe_placement(dict(build_params=build_params, layers=layer_params), preset, named=preset != "recipe")
    if build_params is None:
        build_params = default_build_params
    elif preset != "recipe" and build_params and build_params.keys() <= _EXECUTION_SETTINGS:
        # A user-supplied model configuration still replaces the preset as
        # before. In particular, never inject extra units or cutoffs into it.
        build_params = {**default_build_params, **build_params}
    if layer_params is None:
        layer_params = default_layer_params
        if preset == "recipe" and isinstance(build_params.get("recipe"), dict):
            from .presets.recipe import pipeline_layers

            layer_params = pipeline_layers(build_params)
    codegen = build_params.get("e3nn_codegen", "default")
    if codegen not in ("default", "dual", "fx"):
        raise ValueError("e3nn_codegen must be 'default', 'dual' or 'fx'")

    def finish(core):
        if preset != "recipe" and hasattr(core, "schedule") and hasattr(core, "blocks"):
            # Record the public preset after the kernel modules are installed.
            # Multiple presets can use the same Core class and architecture.
            from .preset_source import record_source

            record_source(core, preset, build_params.get("cutoff_sr"))
        # Generated e3nn kernels change the module tree and the workload
        # signature. Plan against the same finished model as calibration.
        if hasattr(core, "build") and "fuse_layers" in build_params:
            from .mp.fusion import FusionPolicy, compile_layers
            options = build_params["fuse_layers"]
            if isinstance(options, dict):
                compile_layers(core, policy=FusionPolicy(**options))
            else:
                compile_layers(core, enabled=options)
        return core

    with construction_lock:
        if codegen == "default":
            if preset not in DEFAULT_DUAL_PRESETS:
                return finish(_build_layers(Core, layer_params, build_params, verbose, preset))
            import e3nn
            # Respect a caller who selected FX process-wide. Keep the CPU
            # force guards below even when no scripted kernel is needed.
            if e3nn.get_optimization_defaults()["jit_script_fx"]:
                codegen = "dual"
        with traceable_e3nn_kernels():
            core = _build_layers(Core, layer_params, build_params, verbose, preset)
        if codegen == "dual":
            from .mp.equivariant.e3nn.dispatch import install_generated_kernels

            install_generated_kernels(core)
            if preset == "recipe":
                from .preset_source import record_recipe

                record_recipe(core)
    if preset == "mace" and codegen != "default":
        from .mace.compile import prepare_edge_tensor_products

        prepare_edge_tensor_products(core)
    elif preset in ("nequix", "equflashv2"):
        core._cpu_force_training_option = "cpp.simdlen"
    elif preset == "equiformer":
        # PyTorch 2.13 CPU kernels miscompute Equiformer FX forces during training.
        core._native_cpu_inductor_forces = True
    elif preset == "equflash" and codegen == "dual":
        # Vectorized FP32 reductions change readout gradients in the force
        # loss. Keep ordinary vectorization for FP64 and all CUDA kernels.
        import torch
        core._cpu_force_training_option = "cpp.simdlen"
        core._cpu_force_training_option_dtype = torch.float32
    return finish(core)


def _build_layers(Core, layer_params, build_params, verbose, preset=None):
    built_layers = []
    core = None
    for layer_param in layer_params:
        layer_name = layer_param["name"]
        params = layer_param.get("params", dict())
        if layer_name == "Core":
            params = dict(params)
            precision_spans = params.pop("precision_spans", build_params.get("precision_spans"))
            block_backend = params.pop("block_backend", build_params.get("block_backend", "native"))
            if block_backend not in ("native", "recipe"):
                raise ValueError("block_backend must be native or recipe")
            cuda_inference = params.pop("cuda_force_inference", build_params.get("cuda_force_inference"))
            Layer = Core
        elif hasattr(Layers, layer_name + "Layer"):
            Layer = getattr(Layers, layer_name + "Layer")
        elif hasattr(Layers, layer_name):
            Layer = getattr(Layers, layer_name)
        else:
            from .compat.layers import LEGACY_LAYERS
            if layer_name not in LEGACY_LAYERS:
                raise NotImplementedError(f"Layer {layer_name} not implemented")
            Layer = LEGACY_LAYERS[layer_name]

        layer = build_layer(Layer, params, build_params, built_layers)
        if layer_name == "Core":
            core = layer
            joint_if_fx = preset in IRREPS_PRESETS
            if block_backend == "recipe":
                from .mp.recipe.bind import CLUSTER_PRESETS, bind_recipe_blocks

                bind_recipe_blocks(core, preset, cutoff=build_params.get("cutoff_sr"))
                joint_if_fx = joint_if_fx or preset in CLUSTER_PRESETS or preset in ("freecg", "allegro")
            if joint_if_fx:
                # Prepare discrete radii before capturing the continuous
                # energy and its coordinate derivative in one graph.
                core._joint_cpu_force_inference_if_fx = True
                core._joint_cuda_force_inference = True
                core._native_empty_short_range_forces = True
            if cuda_inference is not None:
                if cuda_inference not in ("split", "joint"):
                    raise ValueError("cuda_force_inference must be split or joint")
                if not hasattr(core, "_joint_cuda_force_inference"):
                    raise ValueError(f"cuda_force_inference is unavailable for this {preset} program")
                core._joint_cuda_force_inference = cuda_inference == "joint"
        if verbose:
            logger.info(f"built {layer_name}")
        built_layers.append(layer)

    if hasattr(core, "build"):
        core.build(built_layers)
        if "distance_reduction" in build_params:
            # Some Cores insert their own radius prefix. Explicit layers
            # received this setting through build_layer, with local precedence.
            distances = [m for m in getattr(core, "pre_sequence", ()) if isinstance(m, Layers.DistanceLayer)]
            if not distances:
                raise ValueError("distance_reduction requires a Distance layer before the Core")
            if not any(isinstance(m, Layers.DistanceLayer) for m in built_layers[:built_layers.index(core)]):
                for layer in distances:
                    layer._set_reduction(build_params["distance_reduction"])
        if precision_spans is not None:
            from .mp.precision_core import bind_precision_spans
            bind_precision_spans(core, precision_spans)
        if joint_if_fx and cuda_inference is None and core._scripted_force_kernels:
            # A scripted e3nn kernel cannot enter a joint VJP. Keep separate
            # CUDA inference so the surrounding layers can still compile.
            core._joint_cuda_force_inference = False
        # Carry the configured units to inference without changing checkpoint keys.
        for unit in ("Hartree_in_E", "Bohr_in_R"):
            if unit in build_params:
                setattr(core, unit, float(build_params[unit]))
    return core
