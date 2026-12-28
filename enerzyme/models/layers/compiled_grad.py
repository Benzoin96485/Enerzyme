"""Compile force-field inference partitions or joint force-training derivatives."""

from contextlib import contextmanager
from functools import lru_cache, partial
from typing import Any, Dict

import torch
from torch import Tensor
from torch_geometric.data import Data

from .geometry import DistanceLayer, RangeSeparationLayer
from .gradient import ForceLayer
from ..mp.nn.guards import can_inline, has_hooks


@torch.compiler.assume_constant_result
def _trace_fullgraph() -> bool:
    """Keep strict traces in the joint energy/force transform.

    Dynamo supplies fullgraph mode on its translator, with no public
    torch.compiler predicate. Read it at trace time only. Other tracing
    contexts continue to use the self-contained functional VJP.
    """
    from torch._dynamo.symbolic_convert import InstructionTranslator

    try:
        return InstructionTranslator.current_tx().one_graph
    except AttributeError:
        return True


# Dynamo 2.5 stores constant results under the function's __name__ in
# the traced module globals. Keep the callable used on later traces distinct.
compiling_fullgraph = _trace_fullgraph


def _compiler_backend():
    from torch._dynamo.symbolic_convert import InstructionTranslator

    try:
        wrapper = InstructionTranslator.current_tx().output.compiler_fn
    except AttributeError:
        return None
    # Debug wrappers can be nested. In 2.5 they copy instance
    # options but lose class attributes such as compiler_name.
    from torch._dynamo.repro.after_dynamo import WrapBackendDebug

    while isinstance(wrapper, WrapBackendDebug):
        if hasattr(wrapper, "_torchdynamo_orig_backend"):
            wrapper = wrapper._torchdynamo_orig_backend
        else:
            wrapper = wrapper._torchdynamo_orig_callable
    return wrapper


@torch.compiler.assume_constant_result
def _backend_may_use_inductor() -> bool:
    """Custom backends may delegate to Inductor. Eager backends do no kernel lowering."""
    from torch._dynamo.backends.registry import lookup_backend

    backend = _compiler_backend()
    compiler = getattr(backend, "compiler_fn", backend)
    return all(compiler is not lookup_backend(name) for name in ("eager", "aot_eager"))


@torch.compiler.assume_constant_result
def using_inductor() -> bool:
    """Leave explicitly supplied custom backends in control of their graphs."""
    from torch._dynamo.backends.registry import lookup_backend

    backend = _compiler_backend()
    return (getattr(backend, "compiler_name", None) == "inductor"
            or getattr(backend, "compiler_fn", backend) is lookup_backend("inductor"))


def _force_coordinates(core, inputs, devices, include_eval, dtype):
    """Find an active force head with the requested coordinate dtype."""
    for stages in (core.pre_sequence, core.post_sequence):
        for layer in stages:
            if type(layer) is not ForceLayer:
                continue
            if (layer.training and layer.eval_only) or (not layer.training and (not include_eval or layer.train_only)):
                continue
            if (layer.test_only and not core.test_mode) or (layer.test_exclude and core.test_mode):
                continue
            coordinates = inputs.get(layer._name_mapping["Ra"])
            if (coordinates is not None and coordinates.device.type in devices
                    and (dtype is None or coordinates.dtype == dtype)):
                return coordinates
    return None


def requires_native_force_training(core, inputs):
    """Some mixed derivatives are sensitive to the VJP transform itself."""
    if core.training:
        for dtype in getattr(core, "_native_force_training_dtypes", ()):
            if _force_coordinates(core, inputs, ("cpu", "cuda"), False, dtype) is not None:
                return True
    return False


def inductor_force_device(core, inputs, *, devices=("cpu",), include_eval=False, dtype=None):
    coordinates = _force_coordinates(core, inputs, devices, include_eval, dtype)
    if coordinates is not None and _backend_may_use_inductor():
        return coordinates.device.type
    return None


def _force_backends(core, training):
    return getattr(core, "_force_training_backends" if training else "_force_inference_backends", {})


def force_backend_for(core, device, dtype, *, training):
    """Backend for a joint force graph. Split inference keeps its original compiler."""
    if not training and not getattr(core, f"_joint_{device}_force_inference", False):
        return None
    return _force_backends(core, training).get((device, dtype))


def force_backend(core, inputs):
    """Select a backend only for an active force head on a supported device."""
    if _force_backends(core, core.training):
        coords = _force_coordinates(core, inputs, ("cpu", "cuda"), not core.training, None)
        if coords is not None:
            return force_backend_for(core, coords.device.type, coords.dtype, training=core.training)
    return None


def uses_cpu_inductor_forces(core, inputs, *, include_eval=False, dtype=None):
    return inductor_force_device(core, inputs, include_eval=include_eval, dtype=dtype) == "cpu"


@torch.compiler.disable
def native_forces(core, inputs, prepared_topology=None):
    """Run the original force layers with native coordinate and weight derivatives."""
    if prepared_topology is None:
        return core._run_layers(inputs)
    return core._run_layers(inputs, prepared_topology=prepared_topology)


@torch.compiler.disable
def has_module_hooks(root):
    """Read live callbacks before using a compiled path that moves an output head."""
    return any(module._forward_hooks or module._forward_pre_hooks or
               module._backward_hooks or module._backward_pre_hooks for module in root.modules())


def has_force_hooks(core):
    """The joint VJP replaces ForceLayer.forward, including its hook boundary."""
    from torch.nn.modules import module

    global_hooks = (module._global_forward_hooks or module._global_forward_pre_hooks
                    or module._global_backward_hooks or module._global_backward_pre_hooks)
    for stages in (core.pre_sequence, core.post_sequence):
        for layer in stages:
            if (type(layer) is not ForceLayer or (layer.train_only and not layer.training)
                    or (layer.eval_only and layer.training)):
                continue
            if (layer.test_only and not core.test_mode) or (layer.test_exclude and core.test_mode):
                continue
            if (global_hooks or layer._forward_hooks or layer._forward_pre_hooks
                    or layer._backward_hooks or layer._backward_pre_hooks):
                return True
    return False


def _replaces_force_coordinates(core):
    """A joint VJP takes its coordinates from the input to the whole pipeline."""
    positions = set()
    for layer in reversed([*core.pre_sequence, core, *core.post_sequence]):
        if layer is not core and (
            (layer.train_only and not layer.training) or (layer.eval_only and layer.training)
            or (layer.test_only and not core.test_mode) or (layer.test_exclude and core.test_mode)
        ):
            continue
        if positions:
            if layer._forward_hooks or layer._forward_pre_hooks:
                return True
            if any(layer._name_mapping[key] in positions for key in layer._output_fields):
                return True
        if type(layer) is ForceLayer:
            positions.add(layer._name_mapping["Ra"])
    return False


@torch.compiler.disable
def _requires_native_vjp(core):
    # A pre-hook may replace the graph seen by a block. Its distances
    # need not select the same rows as the original distance layer.
    if _vjp_requests(core) and any(b._forward_pre_hooks for b in getattr(core, "blocks", ())):
        return True
    # A hook can change a per-edge affine before its reduction. Moving the
    # affine past the sum would bypass that hook, while tracing the expanded
    # CPU operation can produce wrong values under Inductor horizontal fusion.
    for path in getattr(core, "_affine_sum_paths", ()):
        try:
            layer = core.get_submodule(path)
        except AttributeError:
            return True
        if type(layer) is not torch.nn.Linear or (layer.weight.device.type == "cpu" and not can_inline(layer)):
            return True
    return has_force_hooks(core) or _replaces_force_coordinates(core)


def cpu_force_options(option):
    """Normalize preset controls. The legacy C++ option names all request 1."""
    if isinstance(option, dict):
        return option
    return dict.fromkeys((option,) if isinstance(option, str) else option or (), 1)


@torch.compiler.assume_constant_result
def inductor_options(options):
    """Read explicit Inductor backend overrides before entering its lowering."""
    backend = _compiler_backend()
    overrides = getattr(backend, "config", None)
    if overrides is None:
        # torch.compile forwards options to custom backends as keyword arguments.
        overrides = getattr(backend, "kwargs", {}).get("options", {})
    if not isinstance(overrides, dict):
        overrides = {}
    return tuple(overrides.get(key) for key in options)


# Keep the CPU entry points available to callers of the original force API.
cpu_inductor_options = inductor_options


# In 2.5 and 2.6 the single-thread C++ vector store for a contiguous
# atomic_add overwrites the previous row. It also affects index_select's
# implicit scatter in the weight backward. PyTorch 2.7 loads the old row.
_LEGACY_CPU_SCATTER = torch.__version__ < (2, 7)
_SEPARATE_NONZERO = torch.__version__ < (2, 6)

# The 2.5 CPU compiler can split a length-two dropout VJP loop into
# length-four tiles, or vectorize an unsupported strided atomic store.
_DROPOUT_CPU_OPTIONS = {"cpp.simdlen": 1, "max_fusion_size": 1}


def cpu_scatter_risk(options=None):
    if not _LEGACY_CPU_SCATTER:
        return False
    from torch._inductor import config

    # A temporary global config.patch may be gone by the time the caller
    # differentiates the loss. Only explicit options cover both lowerings.
    options = options or {}
    threads = options.get("cpp.threads", config.cpp.threads)
    single = threads == 1 or (
        ("cpp.threads" not in options or threads < 1) and torch.get_num_threads() == 1
    )
    return single and options.get("cpp.simdlen") != 1 and not options.get("cpp.dynamic_threads")


@torch.compiler.assume_constant_result
def cpu_scatter_options(dropout=False):
    """Read the backend only while tracing. Keep explicit kernel choices intact."""
    backend = _compiler_backend()
    options = getattr(backend, "config", {})
    unsafe = (any(options.get(k) != v for k, v in _DROPOUT_CPU_OPTIONS.items())
              if dropout else cpu_scatter_risk(options))
    return unsafe, bool(options), getattr(backend, "dynamic", None)


@lru_cache(maxsize=6)
def _scatter_forward(dynamic, dropout):
    # Compile just the method so module hooks fire once. Pass the option to
    # the backend so it also covers the caller's lazy parameter backward.
    from ._base_layer import BaseFFCore

    if dropout:
        # The 2.5 top-level wrapper rejects simdlen=1 against its None
        # default. The backend accepts it and keeps it for the backward.
        lower = partial(torch._inductor.compile, options=_DROPOUT_CPU_OPTIONS)
        return torch.compile(BaseFFCore.forward, dynamic=dynamic, backend=lower)
    return torch.compile(BaseFFCore.forward, dynamic=dynamic, options={"cpp.dynamic_threads": True})


@torch.compiler.disable(recursive=False)
def compile_cpu_scatter(core, inputs, dynamic, dropout=False):
    return _scatter_forward(dynamic, dropout)(core, inputs)


def compiled_cpu_forces_with_options(core, inputs, options):
    """Apply the requested Inductor settings to a CPU force graph."""
    return compiled_forces_with_options(core, inputs, "cpu", options)


@torch.compiler.disable
def float64_cuda_reduction_scope(core, inputs):
    """Preserve native dropout draws and float64 CUDA reduction semantics.

    PyTorch 2.13 starts their accumulators in float32 and Triton rejects the
    float64 update ("Loop-carried variable accum0 has initial type fp32 but is
    re-assigned to fp64"), for example in ALIGNN's LayerNorm backward. A preset
    can also opt out in every dtype with ``_cuda_mix_order_reduction=False``
    (AllScAIP, whose dynamic attention ranges raise CantSplit). Training lowers
    its backward inside this scope so the weight backward is covered.

    Its callers only skip their own frame, so Dynamo would otherwise trace this
    function, guard on the flag it patches, and recompile on later calls.
    """
    from contextlib import ExitStack
    from torch._functorch import config as autograd_config
    from torch._inductor import config

    scope = ExitStack()
    if core.training and getattr(core, "_match_training_dropout", False):
        # In a force loss both the sampled energy and its coordinate derivative
        # must see the eager mask for the caller's seed. In PyTorch 2.13 the
        # peak-memory scheduler can move an unused bond mask after the node
        # masks even with native dropout and an unchanged final RNG state.
        if hasattr(config, "fallback_random"):
            scope.enter_context(config.patch(fallback_random=True))
        if getattr(config, "reorder_for_peak_memory", False):
            scope.enter_context(config.patch(reorder_for_peak_memory=False))
    if not getattr(config.triton, "mix_order_reduction", False):
        return scope
    # Multiple force heads can use different names for the differentiated
    # coordinates. A stack without a force head uses the standard input.
    names = {
        layer._name_mapping["Ra"]
        for sequence in (getattr(core, "pre_sequence", ()), getattr(core, "post_sequence", ()))
        for layer in sequence if type(layer) is ForceLayer
        and not ((layer.train_only and not layer.training) or (layer.eval_only and layer.training)
                 or (layer.test_only and not core.test_mode) or (layer.test_exclude and core.test_mode))
    }
    opted_out = getattr(core, "_cuda_mix_order_reduction", True) is False
    coordinates = (inputs.get(name) for name in names or ("Ra",))
    if any(getattr(value, "is_cuda", False) and (opted_out or value.dtype == torch.float64)
           for value in coordinates):
        scope.enter_context(config.patch({"triton.mix_order_reduction": False}))
        if core.training and hasattr(autograd_config, "force_non_lazy_backward_lowering"):
            scope.enter_context(autograd_config.patch(force_non_lazy_backward_lowering=True))
    return scope


def supports_force_options(options):
    """Can the compiler scope these settings over both forward and backward?"""
    from torch._functorch import config as autograd_config
    from torch._inductor import config

    return (all(hasattr(config.cpp if key.startswith("cpp.") else config, key.removeprefix("cpp."))
                for key in options)
            and hasattr(autograd_config, "force_non_lazy_backward_lowering"))


@torch.compiler.disable(recursive=False)
def compiled_forces_with_options(core, inputs, device, options):
    """Lower the forward and backward under the preset’s device-specific kernel options."""
    from torch._functorch import config as autograd_config
    from torch._inductor import config

    if not supports_force_options(options):
        return native_forces(core, inputs)
    # Training's weight backward happens after this scope. During inference
    # the Force layer runs its retained backward here. Let AOT lower that
    # backward on its first use so it records that the caller can reuse it.
    with config.patch(options), autograd_config.patch(
        force_non_lazy_backward_lowering=core.training
    ):
        if core.training:
            return compiled_coordinate_vjp(core, inputs)
        return retained_inference(core, inputs, joint=getattr(core, f"_joint_{device}_force_inference", False))


@torch.library.custom_op("enerzyme::training_edge_rows", mutates_args=())
def _training_edge_rows(mask: Tensor) -> Tensor:
    """Keep the nonempty check with the live selection across compiler backends."""
    rows = torch.where(mask)[0]
    if not rows.numel():
        raise RuntimeError("An empty short-range graph after filtering (including self-only neighborhoods) "
                           "can update unused parameters with fullgraph=True. "
                           "Use ordinary torch.compile for training.")
    return rows


@_training_edge_rows.register_fake
def _training_edge_rows_fake(mask):
    length = torch.library.get_ctx().new_dynamic_size(min=1)
    return mask.new_empty((length,), dtype=torch.long)


def _radius_selection(core, inputs, *, require_rows=False):
    """Run only the discrete part of an unmodified distance and range prefix."""
    if len(core.pre_sequence) < 2:
        return None
    distance, ranges = core.pre_sequence[0], core.pre_sequence[1]
    if type(distance) is not DistanceLayer or type(ranges) is not RangeSeparationLayer:
        return None
    for layer in (distance, ranges):
        if ((layer.train_only and not layer.training) or (layer.eval_only and layer.training)
                or (layer.test_only and not core.test_mode) or (layer.test_exclude and core.test_mode) or has_hooks(layer)
                or "forward" in layer.__dict__ or "get_output" in layer.__dict__):
            return None
    if distance._name_mapping["Dij"] != ranges._name_mapping["Dij_lr"]:
        return None
    # Do not switch the trace's grad mode around a dynamic selection.
    # A deferred size assertion can otherwise abort before the restore.
    fields = {k: inputs.get(distance._name_mapping[k]) for k in distance._input_fields}
    geometry = distance.get_output(**fields)
    if ranges.include_self:
        if any(ranges._name_mapping[k] != distance._name_mapping[v] for k, v in (
            ("Ra", "Ra"), ("idx_i_lr", "idx_i"), ("idx_j_lr", "idx_j"), ("vij_lr", "vij")
        )):
            return None
        edges = ranges._edge_indices(
            geometry["Dij"], fields["idx_i"], fields["idx_j"], geometry.get("vij"), fields["Ra"]
        )
    else:
        mask = geometry["Dij"] < ranges.cutoff_sr
        edges = _training_edge_rows(mask) if require_rows else torch.where(mask)[0]
    return ranges, fields, geometry, edges


@torch.compiler.disable
def _prepare_radius_graph(core, inputs):
    """Choose discrete neighbors once, before tracing the differentiable geometry."""
    if hasattr(core, "prepare_internal_topology"):
        with torch.no_grad():
            return None, core.prepare_internal_topology(_input_fields(inputs))
    with torch.no_grad():
        prepared = _radius_selection(core, inputs)
    if prepared is None:
        return None, None
    ranges, fields, geometry, edges = prepared
    with torch.no_grad():
        embed = getattr(core, "embed", None)
        block_index = getattr(core, "_force_topology_block", None)
        provider = embed if block_index is None else core.blocks[block_index]
        if getattr(provider, "prepare_force_topology", None) is not None:
            names = [core._name_mapping.get(k, k) for k in provider.topology_fields]
            if isinstance(inputs, Data):
                names = ["batch" if k == "batch_seg" else name for k, name in zip(provider.topology_fields, names)]
            changed = any(layer._forward_hooks or layer._forward_pre_hooks or
                          any(layer._name_mapping[k] in names for k in layer._output_fields)
                          for layer in core.pre_sequence)
            if block_index is not None:
                changed |= any(stage._forward_hooks or stage._forward_pre_hooks
                               for stage in (embed, *core.blocks[:block_index + 1]))
                changed |= any(p.is_floating_point() and p.dtype != geometry["Dij"].dtype
                               for p in core.parameters())
            if not changed and not embed._forward_pre_hooks:
                prepared = provider.prepare_force_topology(*(inputs.get(name) for name in names))
                # A separate fragment graph can coexist with the short-range
                # indices declared by GraphRequires. Rebuild geometry in both.
                key = getattr(prepared, "force_cache_key", None)
                if key is not None:
                    topology = _topology_indices(core, ranges, fields, geometry, edges, inputs)
                    if _SEPARATE_NONZERO and hasattr(prepared, "force_sizes"):
                        from ..mp.graph import PreparedTopology

                        if topology is None:
                            topology = PreparedTopology({}, {}, [])
                        topology.root.update(prepared.force_sizes())
                    if topology is not None:
                        topology.root[key] = prepared
                        return edges, topology
                return edges, prepared
        return edges, _topology_indices(core, ranges, fields, geometry, edges, inputs)


def _vjp_requests(core):
    requests = getattr(getattr(core, "requires", None), "topology", ())
    rows = getattr(getattr(core, "embed", None), "_vjp_rows", ())
    if not _SEPARATE_NONZERO:
        rows = tuple(r for r in rows if core.training and hasattr(r, "training_mask"))
    return (*requests, *rows)


def _topology_indices(core, ranges, fields, geometry, edges, inputs):
    """Build the declared integer topology for an unmodified short-range graph."""
    from ..mp.graph import GraphContext, PreparedTopology, QuadrupletRequest, ReverseEdgeRequest, TripletRequest

    requires = getattr(core, "requires", None)
    requests = _vjp_requests(core)
    if requires is None or requires.edge_set != "sr" or not requests:
        return None
    if any(getattr(r, "before_vjp", False) for r in requests) and (
            any(has_hooks(m) for m in core.pre_sequence) or any(has_hooks(m) for m in core.embed.modules())):
        return None
    if any(type(r) not in (TripletRequest, QuadrupletRequest, ReverseEdgeRequest)
           and not isinstance(getattr(r, "force_cache_key", None), (str, tuple)) for r in requests):
        return None
    # A user-defined preprocessing layer can replace the original geometry.
    # Only reuse indices when the Core consumes these exact distance-layer edges.
    names = ("idx_i_sr", "idx_j_sr", "vij_sr", "Dij_sr")
    if any(core._name_mapping.get(k, k) != ranges._name_mapping[k] for k in names):
        return None
    geometry_names = {ranges._name_mapping[n] for n in names}
    if any(layer._name_mapping[k] in geometry_names
           for layer in list(core.pre_sequence)[2:] for k in layer._output_fields):
        return None
    distance = core.pre_sequence[0]
    if any(ranges._name_mapping[dst] != distance._name_mapping[src] for src, dst in (
        ("idx_i", "idx_i_lr"), ("idx_j", "idx_j_lr"), ("vij", "vij_lr")
    )):
        return None
    if any(p.is_floating_point() and p.dtype != geometry["Dij"].dtype for p in core.parameters()):
        return None
    if isinstance(edges, tuple):
        selected = ranges._select_edges(edges, geometry["Dij"], fields["idx_i"], fields["idx_j"], geometry.get("vij"))
        dist, vec = selected["Dij_sr"], selected.get("vij_sr")
        receiver, sender = selected["idx_i_sr"].long(), selected["idx_j_sr"].long()
    else:
        dist = geometry["Dij"][edges]
        vec = geometry["vij"][edges] if "vij" in geometry else None
        receiver, sender = fields["idx_i"][edges].long(), fields["idx_j"][edges].long()
    if requires.edge_convention == "swap":
        receiver, sender = sender, receiver
        vec = -vec if vec is not None else None
    # Some discrete neighborhoods also depend on composition or fixed atom
    # labels. Precompute only if preprocessing leaves those inputs unchanged.
    static = {}
    for request in requests:
        for key in getattr(request, "force_input_fields", ()):
            name = "batch" if key == "batch_seg" and isinstance(inputs, Data) else core._name_mapping.get(key, key)
            if key == "vij_lr":
                if (distance._name_mapping["vij"] != name or "vij" not in geometry
                        or any(has_hooks(b) for b in core.blocks)
                        or any(layer._name_mapping[k] == name for layer in core.pre_sequence[1:]
                               for k in layer._output_fields)):
                    return None
                static[key] = geometry["vij"]
                continue
            if any(layer._forward_hooks or layer._forward_pre_hooks or
                   any(layer._name_mapping[k] == name for k in layer._output_fields)
                   for layer in core.pre_sequence):
                return None
            static[key] = inputs.get(name)
    ctx = GraphContext(receiver, sender, fields["Ra"].shape[0], dist=dist, vec=vec, inputs=static)
    check_rows = _training_edge_rows if core.training and torch.compiler.is_compiling() else None
    return PreparedTopology.build(ctx, requests, training_rows=check_rows)


@torch.compiler.disable
def _post_pair_indices(core, inputs):
    """Prepare discrete all-pairs membership before differentiating the distances."""
    prepared = {}
    if not any("_force_pair_fields" in type(layer).__dict__ for layer in core.post_sequence):
        return prepared
    preceding = [*core.pre_sequence, core]
    for i, layer in enumerate(core.post_sequence):
        fields = type(layer).__dict__.get("_force_pair_fields")
        active = not ((layer.eval_only and layer.training) or (layer.train_only and not layer.training)
                      or (layer.test_only and not core.test_mode) or (layer.test_exclude and core.test_mode))
        if fields and active and not layer._forward_hooks and not layer._forward_pre_hooks:
            names = {key: ("batch" if key == "batch_seg" and isinstance(inputs, Data) else layer._name_mapping[key])
                     for key in fields}
            # Hooks and earlier layers can change the coordinates, membership or boundary flags.
            changed = any(step._forward_hooks or step._forward_pre_hooks
                          or any(step._name_mapping[k] in names.values() for k in step._output_fields)
                          for step in preceding)
            if not changed and inputs.get(names["Ra"]) is not None:
                pairs = layer._prepare_force_pairs(**{key: inputs.get(name) for key, name in names.items()})
                if pairs is not None:
                    prepared[i] = pairs
        preceding.append(layer)
    return prepared


@contextmanager
def _vjp_state():
    """Restore the caller's autograd state if a compiled pullback aborts."""
    # Dynamo inlines torch.func.vjp's context managers. A runtime error
    # (e.g. an unconverged SCF) can skip their trailing restoration nodes
    # and disable checkpointing on every subsequent model in this thread.
    hooks = torch._C._autograd
    status = getattr(hooks, "_saved_tensors_hooks_get_disabled_error_message", None)
    previous = status() if status else None
    with torch.set_grad_enabled(torch.is_grad_enabled()):
        try:
            yield
        finally:
            if status and status() != previous:
                if previous is None:
                    hooks._saved_tensors_hooks_enable()
                else:
                    hooks._saved_tensors_hooks_disable(previous)


def _independent_charge_affine(core):
    """Recognize a terminal charge branch with no path back to the energy."""
    from .denormalize import AtomicAffineLayer
    from .electrostatics import AtomicCharge2DipoleLayer, ChargeConservationLayer
    from .reduce import EnergyReduceLayer

    layers = core.post_sequence
    start = len(layers) - 5
    if start < 0 or type(layers[start]) is not AtomicAffineLayer:
        return None
    tail = list(layers)[start:]
    if tuple(map(type, tail[1:])) != (ChargeConservationLayer, AtomicCharge2DipoleLayer, EnergyReduceLayer, ForceLayer):
        return None
    if tail[0]._output_fields != {"Ea", "Qa"} or not core.training:
        return None
    for layer in tail:
        if (layer.test_only or layer.test_exclude or layer.eval_only or not layer.training
                or any(name != mapped for name, mapped in layer._name_mapping.items())):
            return None
    if not has_module_hooks(layers):
        return start


@torch.compiler.disable
def _finish_charges(layers, fields, start):
    # Keep charge-only parameters out of AOT's joint energy graph. An
    # unused auxiliary output would turn None into a zero weight gradient.
    fields = layers[start]._forward(fields, extra_inputs={"Ea": None})
    return layers[start + 2](layers[start + 1](fields))


@lru_cache(maxsize=2)
def _coordinate_vjp_runner(backend):
    return torch.compile(forward_with_coordinate_gradients, backend=backend)


@torch.compiler.disable(recursive=False)
def compiled_coordinate_vjp(core, inputs, *, backend=None):
    """Keep differentiable distances inside the VJP and discrete sizes outside it."""
    from torch._dynamo import config

    if getattr(core, "_scripted_force_kernels", False) or _requires_native_vjp(core):
        # Differentiate the live coordinate tensor if an earlier stage replaced it.
        return native_forces(core, inputs)
    separate_vectors = core.training and (
        getattr(core, "architecture", None) in ("visnet", "quinnet", "freecg", "visnet_lsrm")
        or getattr(core, "_terminal_vector", None) is not None
    )
    if separate_vectors:
        from ..presets.compiled_vector import has_training_hooks, train_with_vector_outputs
        if has_training_hooks(core):
            return native_forces(core, inputs)
    edges, topology = _prepare_radius_graph(core, inputs)
    for request in _vjp_requests(core):
        if getattr(request, "before_vjp", False):
            rows = getattr(topology, "root", {}).get(request.force_cache_key)
            if rows is None:
                return native_forces(core, inputs)
            if core.training and hasattr(request, "training_mask") and not rows.numel():
                return native_forces(core, inputs, topology)
    if (getattr(core, "_native_empty_short_range_forces", False) and edges is not None
            and (all(t.numel() == 0 for t in edges) if isinstance(edges, tuple) else edges.numel() == 0)):
        # With no short-range messages, an energy/force loss can be independent of
        # the coordinates. Its joint VJP would materialize a zero derivative.
        return native_forces(core, inputs)
    post_pairs = _post_pair_indices(core, inputs)
    options = {"capture_dynamic_output_shape_ops": True, "capture_scalar_outputs": True}
    if hasattr(config, "skip_nnmodule_hook_guards"):
        # A cached joint VJP must be retraced when callbacks change the
        # energy or its inputs, including after the first compiled call.
        options["skip_nnmodule_hook_guards"] = False
    with config.patch(options), float64_cuda_reduction_scope(core, inputs), _vjp_state():
        if separate_vectors:
            return train_with_vector_outputs(core, inputs, edges, topology, post_pairs)
        if core.training and "atom_feature_charge" in core._output_fields:
            from ..chgnet.stages import train_with_magnetic_readout
            return train_with_magnetic_readout(core, inputs, edges, topology, post_pairs)
        runner = _coordinate_vjp_runner(backend) if backend is not None else forward_with_coordinate_gradients
        affine = _independent_charge_affine(core)
        if affine is not None:
            fields = runner(core, inputs, edges, topology, post_pairs, energy_affine=affine,
                            skip_post=(affine + 1, affine + 2))
            return _finish_charges(core.post_sequence, fields, affine)
        return runner(core, inputs, edges, topology, post_pairs)


@torch.compiler.disable(recursive=False)
def retained_inference(core, inputs, *, joint=False, backend=None):
    """Compile inference with reusable backward activations.

    Force evaluation keeps the energy graph for other response heads and for
    subsequent gradients requested by the caller. An eagerly lowered dynamic
    backward can otherwise overwrite its saved tensors on the first use.
    Only this configuration frame is skipped, so the layers still compile.
    """
    from contextlib import nullcontext
    from torch._dynamo import config as dynamo_config
    from torch._functorch import config

    run = partial(compiled_coordinate_vjp, core, backend=backend) if joint else core._run_layers
    if not hasattr(config, "donated_buffer"):
        return run(inputs)

    # The Inductor FX cache key on PyTorch 2.13 omits AOTAutograd's donated
    # input indices. A cached single-use backward can overwrite buffers even
    # when this invocation requested reusable ones. Keep the caller's tag.
    compiler_config = getattr(torch.compiler, "config", None)
    if hasattr(compiler_config, "cache_key_tag"):
        cache_scope = compiler_config.patch(
            cache_key_tag=compiler_config.cache_key_tag + ":enerzyme-retained-backward"
        )
    else:
        cache_scope = nullcontext()
    hook_scope = nullcontext()
    if (getattr(core, "architecture", None) == "alignn" and getattr(inputs.get("Ra"), "is_cuda", False)
            and hasattr(dynamo_config, "skip_nnmodule_hook_guards")):
        # Guard every gate within the same trace of the full convolution stack.
        hook_scope = dynamo_config.patch(skip_nnmodule_hook_guards=False)
    with config.patch(donated_buffer=False), cache_scope, hook_scope, float64_cuda_reduction_scope(core, inputs):
        return run(inputs)


def _force_from_pullback(energies, pullback):
    if energies.ndim > 1:
        weights = torch.eye(energies.shape[-1], device=energies.device, dtype=energies.dtype)
        return torch.stack([-pullback(row.expand_as(energies))[0] for row in weights], dim=-1)
    return -pullback(torch.ones_like(energies))[0]


_native_pullback = torch.compiler.disable(_force_from_pullback)


def forward_with_coordinate_gradients(core, inputs: Dict[str, Any], edges=None, topology=None,
                                      post_pairs=None, *, core_stage=None, skip_post=(), energy_affine=None) -> Dict[str, Any]:
    """Functional coordinate VJPs make force fitting a single compiled backward.

    The prefix ending at each Force layer returns energy and tensor-valued
    auxiliary outputs in one pass. This preserves random draws and lets losses
    on forces and other heads differentiate the same weights.
    """
    if torch.compiler.is_compiling():
        if compiling_fullgraph():
            torch._assert(not has_force_hooks(core),
                          "ForceLayer hooks require ordinary torch.compile with graph breaks")
            torch._assert(not _replaces_force_coordinates(core),
                          "Replaced force coordinates require ordinary torch.compile with graph breaks")
    elif _requires_native_vjp(core):
        return core._run_layers(inputs)

    def active(layer):
        return not ((layer.test_only and not core.test_mode) or
                    (layer.test_exclude and core.test_mode))

    # PyTorch 2.5 cannot fake a nonzero result inside a VJP. This still
    # selects edges anew on each call. The energy recomputes live geometry.
    # A single dynamic adjoint cannot switch between grad=None and
    # a tensor. Inductor 2.5 can discard a standalone size assertion.
    # Self insertion alone cannot guarantee a nonempty neighbor reduction.
    requests = _vjp_requests(core)
    check_masks = any(hasattr(r, "training_mask") for r in requests)
    strict_rows = (core.training and torch.compiler.is_compiling() and compiling_fullgraph()
                   and getattr(getattr(core, "requires", None), "edge_set", None) == "sr"
                   and (check_masks or hasattr(core, "recipe_plan") or hasattr(core, "block_recipe")
                        or any(getattr(r, "require_edges", False) for r in requests)))
    if ((_SEPARATE_NONZERO or strict_rows) and torch.compiler.is_compiling()
            and edges is None and topology is None):
        prepared = _radius_selection(core, _input_fields(inputs), require_rows=strict_rows)
        if strict_rows and prepared is None:
            torch._assert(not any(isinstance(m, RangeSeparationLayer) for m in core.pre_sequence),
                          "Use ordinary torch.compile for a custom range prefix in force training.")
        if prepared is not None:
            edges = prepared[-1]
            # Strict graphs bypass the ordinary discrete preparation pass.
            if check_masks or (_SEPARATE_NONZERO and requests
                               and all(getattr(r, "before_vjp", False) for r in requests)):
                topology = _topology_indices(core, *prepared, _input_fields(inputs))
                torch._assert(topology is not None, "Use ordinary torch.compile for custom geometry or hooks.")
    stages = [layer for layer in core.pre_sequence if active(layer)]
    # Discover force stages on the actual modules, before replacing parts of
    # the prefix with callables that do not have a Python type under Dynamo.
    force_indices = [i for i, layer in enumerate(stages) if type(layer) is ForceLayer]
    if edges is not None:
        ranges = stages[1]

        def select_neighbors(state):
            fields = {k: state.get(ranges._name_mapping[k]) for k in ranges._input_fields}
            selected = ranges._select_edges(edges, **fields)
            return {**state, **{ranges._name_mapping[k]: v for k, v in selected.items()}}

        if topology is not None:
            from ..mp.graph import PreparedTopology
            from .rbf import SubgraphRadialLayer

            # Use the very same compact edge order in the pre-stack and
            # Core. A second nonzero would introduce an unrelated symbolic
            # length in a graph whose angles have already been selected.
            if isinstance(topology, PreparedTopology):
                for pos, layer in enumerate(stages):
                    if (type(layer) is SubgraphRadialLayer
                            and layer._name_mapping["Dij_sr"] == ranges._name_mapping["Dij_sr"]
                            and not layer._forward_hooks and not layer._forward_pre_hooks):
                        selected = topology.root.get(("edge_indices", layer.basis.cutoff, True))
                        if selected is not None:
                            stages[pos] = partial(layer._forward, extra_inputs={"_edge_ids": selected})
    if topology is not None:
        for pos, layer in enumerate(stages):
            if getattr(layer, "_uses_prepared_topology", False):
                stages[pos] = partial(layer._forward, extra_inputs={"_prepared_topology": topology})
    if edges is not None:
        stages[1] = select_neighbors
    if getattr(core, "_precision_radial", False):
        from ..mp.precision_core import execute_radial_prefix

        stages[:3] = [partial(execute_radial_prefix, core, edges=edges)]
        force_indices = [i - 2 for i in force_indices]
    if core_stage is None:
        core_stage = core._forward if topology is None else partial(
            core._forward, extra_inputs={"_prepared_topology": topology}
        )
    stages.append(core_stage)
    for i, layer in enumerate(core.post_sequence):
        if i not in skip_post and active(layer):
            if i == energy_affine:
                stages.append(partial(layer._forward, extra_inputs={"Qa": None}))
            elif post_pairs and i in post_pairs:
                stages.append(partial(layer._forward, extra_inputs={"_pair_indices": post_pairs[i]}))
            else:
                if type(layer) is ForceLayer:
                    force_indices.append(len(stages))
                stages.append(layer)

    def evaluate(net_input, stop):
        # A later Force layer can differentiate quantities produced by an earlier
        # one. Only the innermost prefix runs the actual message-passing stack.
        start = 0
        for i in reversed(force_indices):
            if i >= stop:
                continue
            layer = stages[i]
            if (layer.train_only and not layer.training) or (layer.eval_only and layer.training):
                continue
            position_name, energy_name, force_name = (layer._name_mapping[k] for k in ("Ra", "E", "Fa"))
            if position_name not in net_input:
                continue

            def energy(positions):
                state = evaluate({**net_input, position_name: positions}, i)
                # Non-tensor input metadata (e.g. a list of molecule sizes)
                # passes through the layer stack and does not enter the VJP.
                fields = {key: value for key, value in state.items() if isinstance(value, Tensor)}
                # After a graph break Dynamo 2.5 can trace just the pullback.
                # AOT then treats E and Ra as independent inputs and returns
                # zero forces. Mark eager VJPs in the auxiliary structure.
                return state[energy_name], (fields,) if _SEPARATE_NONZERO and not torch.compiler.is_compiling() else fields

            energies, pullback, tensor_fields = torch.func.vjp(energy, net_input[position_name], has_aux=True)
            if isinstance(tensor_fields, tuple):
                tensor_fields, = tensor_fields
                forces = _native_pullback(energies, pullback)
            else:
                forces = _force_from_pullback(energies, pullback)
            net_input = {**net_input, **tensor_fields, force_name: forces if layer.training else forces.detach()}
            start = i + 1
            break
        for i in range(start, stop):
            net_input = stages[i](net_input)
        return net_input

    return _restore_input_type(inputs, evaluate(_input_fields(inputs), len(stages)))


def _input_fields(inputs):
    if isinstance(inputs, Data):
        fields = {name: value for name, value in inputs}
        fields["batch_seg"] = fields.get("batch")
        return fields
    return inputs


def _restore_input_type(inputs, fields):
    if isinstance(inputs, Data):
        # PyG spells the membership vector "batch" and updates its Data in place.
        for name, value in fields.items():
            if name != "batch_seg":
                inputs[name] = value
        return inputs
    return fields
