"""``ComposableCore``: one Core class assembled from embed, blocks and head.

Presets (``enerzyme.models.presets``) build the parts and return a
``ComposableCore``; the layer stack treats it like any other
:class:`~enerzyme.models.layers.BaseFFCore`.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import torch
from torch import Tensor, nn

from ..layers import BaseFFCore
from .block import BlockState
from .graph import GraphContext, GraphRequires
from .repr import IrrepsSpec
from .nn.guards import has_hooks
from .nn.md_kernels import md_cuda_enabled
from .head import FeatureHead, Head, ReadoutHead  # noqa: F401


class Embed(nn.Module):
    """Builds the initial ``BlockState`` from raw inputs; ``input_fields`` lists what it reads."""

    input_fields: Tuple[str, ...] = ()

    def forward(self, inputs: Dict[str, Any], ctx: GraphContext) -> BlockState:  # pragma: no cover
        raise NotImplementedError


def initial_angular_features(
    values: Optional[Tensor], reference: Tensor, nodes: int, components: int, channels: int,
) -> Tensor:
    """Read optional node moments in the same layout for native and recipe embeddings."""
    shape = (nodes, components, channels)
    if values is None:
        return reference.new_zeros(shape)
    if not torch.is_tensor(values) or values.shape != shape:
        raise ValueError(f"atom_vector_embedding must have shape [{nodes}, {components}, {channels}]")
    return values.to(reference.dtype)


class FieldEmbed(Embed):
    """Initial state from a node input field.

    ``add_fields`` are summed onto ``field`` when present (charge / spin
    embeddings). ``slot="equi"`` stores the result as the equivariant state,
    for Cores whose node features are irreps from the start.
    ``vector_channels`` adds a zero Cartesian vector state ``(N, 3, C)``.
    """

    def __init__(self, field: str = "atom_embedding", add_fields: Sequence[str] = (),
                 width: Optional[int] = None, vector_channels: Optional[int] = None,
                 slot: str = "scalar") -> None:
        super().__init__()
        if slot not in ("scalar", "equi"):
            raise ValueError(f"slot must be 'scalar' or 'equi', got {slot!r}")
        self.field = field
        self.add_fields = tuple(add_fields)
        self.width = None if width is None else int(width)
        self.vector_channels = None if vector_channels is None else int(vector_channels)
        self.slot = slot
        self.input_fields = (field,) + self.add_fields

    def forward(self, inputs: Dict[str, Any], ctx: GraphContext) -> BlockState:
        x = inputs[self.field]
        for name in self.add_fields:
            extra = inputs.get(name)
            if extra is not None:
                x = x + extra
        if self.width is not None and x.shape[-1] != self.width:
            raise ValueError(f"{self.field} width {x.shape[-1]} != {self.width}")
        if self.slot == "equi":
            return BlockState(equi=x)
        equi = None
        if self.vector_channels is not None:
            equi = x.new_zeros(x.shape[0], 3, self.vector_channels)
        return BlockState(scalar=x, equi=equi)


def radius_stack_builder(core: BaseFFCore, built_layers: List[nn.Module]) -> None:
    core.adopt_radius_stack(built_layers)


class ComposableCore(BaseFFCore):
    """``embed → blocks[schedule] → head`` over a shared :class:`GraphContext`.

    ``schedule`` lists block indices in execution order, so weight sharing is
    ``blocks=[b], schedule=[0, 0, 0]`` without duplicate state_dict entries.
    ``node_field`` gives the node count and compute dtype. ``builder`` places
    the surrounding layer stack (default: :meth:`BaseFFCore.adopt_radius_stack`).
    ``attributes`` are set on the Core for readouts (``feature_irreps``,
    ``dim_feature_out``, ``vector_feature_layout``, ...).
    """

    def __init__(
        self,
        embed: Embed,
        blocks: Sequence[nn.Module],
        head: Head,
        requires: GraphRequires,
        *,
        schedule: Optional[Sequence[int]] = None,
        node_field: str = "atom_embedding",
        builder: Optional[Callable[[BaseFFCore, List[nn.Module]], None]] = None,
        banner: Optional[str] = None,
        extra_input_fields: Iterable[str] = (),
        positional_fields: Sequence[str] = (),
        **attributes: Any,
    ) -> None:
        input_fields: Set[str] = set(requires.input_fields())
        input_fields |= set(getattr(embed, "input_fields", ()))
        input_fields |= set(getattr(head, "input_fields", ()))
        for block in blocks:
            input_fields |= set(getattr(block, "input_fields", ()))
        input_fields |= set(extra_input_fields)
        input_fields.add(node_field)
        super().__init__(input_fields=input_fields, output_fields=set(head.output_fields))
        self.embed = embed
        self.blocks = nn.ModuleList(blocks)
        self.head = head
        self.requires = requires
        self.schedule = list(range(len(self.blocks))) if schedule is None else [int(i) for i in schedule]
        if any(i < 0 or i >= len(self.blocks) for i in self.schedule):
            raise ValueError(f"schedule {self.schedule} indexes outside {len(self.blocks)} blocks")
        self.node_field = node_field
        self.positional_fields = tuple(positional_fields)
        if len(set(self.positional_fields)) != len(self.positional_fields):
            raise ValueError("positional_fields must contain unique input names")
        self._builder = builder or radius_stack_builder
        self._banner = banner
        for key, value in attributes.items():
            setattr(self, key, value)
        self.feature_spec = None
        if "atom_feature" in head.output_fields and hasattr(self, "dim_feature_out"):
            self.feature_spec = IrrepsSpec.atom_feature(
                self.dim_feature_out, getattr(self, "feature_irreps", None), getattr(self, "num_output_blocks", 1)
            )

    def __str__(self) -> str:
        return self._banner if self._banner is not None else super().__str__()

    def build(self, built_layers: List[nn.Module]) -> None:
        self._builder(self, built_layers)
        # A preprocessor may share a discrete selection with the Core.
        # Prepare membership once for both training and retained inference.
        if any(getattr(layer, "_joint_cpu_force_inference", False) for layer in self.pre_sequence):
            self._joint_cpu_force_inference = True
        # A readout can require native force training for a particular dtype.
        # Preserve any stronger restriction already set by the preset.
        readout_dtypes = (layer._native_force_training_dtype for layer in self.post_sequence
                          if getattr(layer, "_native_force_training_dtype", None) is not None)
        self._native_force_training_dtypes = tuple(dict.fromkeys(
            (*getattr(self, "_native_force_training_dtypes", ()), *readout_dtypes)
        ))
        for layer in self.post_sequence:
            if dtype := getattr(layer, "_native_cpu_inductor_forces", None):
                existing = getattr(self, "_native_cpu_inductor_forces", False)
                self._native_cpu_inductor_forces = True if existing and existing != dtype else dtype
            if backends := getattr(layer, "_force_inference_backends", None):
                existing = getattr(self, "_force_inference_backends", {})
                if any(existing[key] != backends[key] for key in existing.keys() & backends.keys()):
                    raise ValueError("conflicting inference backends for the same device and dtype")
                self._force_inference_backends = {**existing, **backends}
            if getattr(layer, "_joint_cpu_force_inference", False):
                self._joint_cpu_force_inference = True
            for key in ("_cpu_force_training_option", "_cpu_force_inference_option"):
                if option := getattr(layer, key, None):
                    from ..layers.compiled_grad import cpu_force_options

                    existing = cpu_force_options(getattr(self, key, None))
                    required = cpu_force_options(option)
                    if any(existing[k] != required[k] for k in existing.keys() & required.keys()):
                        raise ValueError(f"conflicting force compiler options for {key}")
                    setattr(self, key, {**existing, **required} if existing else option)
        # e3nn's generated TorchScript kernels cannot participate in a
        # compiled coordinate VJP. FX versions of the same kernels can.
        self._scripted_force_kernels = any(
            isinstance(getattr(module, name), torch.jit.ScriptModule)
            for module in self.modules() for name in getattr(module, "__codegen__", ())
        )
        # Scripted kernels still allow individual layers to compile during
        # inference. Request a joint graph only when their FX forms are live.
        if not self._scripted_force_kernels and any(
            getattr(layer, "_joint_cpu_force_inference_if_fx", False)
            for layer in (*self.pre_sequence, self, *self.post_sequence)
        ):
            self._joint_cpu_force_inference = True

    def compute_dtype(self, inputs: Dict[str, Any]) -> Optional[torch.dtype]:
        node = inputs.get(self.node_field)
        if torch.is_tensor(node) and node.is_floating_point():
            return node.dtype
        for p in self.parameters():
            return p.dtype
        return None

    def context(self, inputs: Dict[str, Any]) -> GraphContext:
        node = inputs[self.node_field]
        ctx = GraphContext.from_inputs(inputs, self.requires, num_nodes=node.shape[0],
                                       dtype=self.compute_dtype(inputs))
        if (not torch.compiler.is_compiling() and not self.training and md_cuda_enabled(node)
                and hasattr(self.embed, "prepare_interactions")):
            self.embed.prepare_interactions(ctx, self.blocks)
        return ctx

    def _forward(self, net_input, extra_inputs=None):
        if getattr(self, "_precision_joined", False):
            extra_inputs = {**(extra_inputs or {}), "_wide_geometry": net_input.pop("_wide_geometry")}
        state = super()._forward(net_input, extra_inputs)
        # Structured geometry is local to the Core. Do not retain its
        # activations in the caller's dictionary or PyG Data object.
        for field in getattr(self, "_temporary_inputs", ()):
            name = self._name_mapping[field]
            if name in state:
                del state[name]
        return state

    def get_output(self, *args: Any, **inputs: Any) -> Dict[str, Tensor]:
        if args:
            if len(args) > len(self.positional_fields):
                raise TypeError(f"get_output accepts at most {len(self.positional_fields)} positional inputs")
            for field, value in zip(self.positional_fields, args):
                if field in inputs:
                    raise TypeError(f"get_output got multiple values for {field!r}")
                inputs[field] = value
        # The pipeline already ran these providers. Legacy direct callers
        # can still pass bare distances, and may override either result.
        if hasattr(self, "_direct_inputs"):
            for field, position in self._direct_inputs.items():
                if inputs.get(field) is None:
                    provider = self.pre_sequence[position]
                    generated = provider(inputs)
                    # One provider may share geometry between multiple
                    # outputs. Keep user-supplied overrides for its siblings.
                    for output in provider._output_fields:
                        key = provider._name_mapping[output]
                        if key in generated and inputs.get(key) is None:
                            inputs[key] = generated[key]
        ctx = self.context(inputs)
        if not torch.compiler.is_compiling() and (plan := getattr(self, "layer_plan", None)) is not None:
            plan.prepare(self, ctx)
            if ctx.cache.get("_atomic_products"):
                return plan.run_products(self, inputs, ctx)
        return self._run_core(inputs, ctx)

    def _run_core(self, inputs, ctx):
        if getattr(self, "_precision_steps", None) is not None:
            from .precision_core import execute_span
            return execute_span(self, inputs, ctx)
        state = self.embed(inputs, ctx)
        # A head may summarize a tap immediately, so that the list need not
        # keep every intermediate edge tensor alive through the full stack.
        project = getattr(self.head, "project_tap", None) if self.head.needs_taps else None
        if project is not None and has_hooks(self.head):
            # Instrumentation on the head receives the original tap states.
            project = None
        taps: Optional[List[BlockState]] = None
        if self.head.needs_taps:
            taps = [project(state, ctx, 0) if project is not None else state]
        for index in self.schedule:
            state = self.blocks[index](state, ctx)
            if taps is not None:
                taps.append(project(state, ctx, len(taps)) if project is not None else state)
        return self.head(state, ctx, taps, inputs)


class DelegatingCore(ComposableCore):
    """Expose selected component settings and methods at their original Core paths.

    Resolve each alias against the current module tree so assignments, device moves,
    serialization and deepcopy all use the component's registered parameters/buffers.
    """

    def __init__(self, *args, delegates: Dict[str, str], **kwargs) -> None:
        super().__init__(*args, **kwargs)
        paths = {}
        for public_name, target in delegates.items():
            module_path, _, member = target.rpartition(".")
            if not module_path or hasattr(self, public_name):
                raise ValueError(f"Invalid Core alias {public_name!r} for {target!r}")
            getattr(self.get_submodule(module_path), member)
            paths[public_name] = (module_path, member)
        self._delegates = paths

    def __getattr__(self, name):
        target = self.__dict__.get("_delegates", {}).get(name)
        if target is None:
            return super().__getattr__(name)
        module_path, member = target
        return getattr(self.get_submodule(module_path), member)

    def __setattr__(self, name, value):
        target = self.__dict__.get("_delegates", {}).get(name)
        if target is None:
            super().__setattr__(name, value)
        else:
            module_path, member = target
            setattr(self.get_submodule(module_path), member, value)
