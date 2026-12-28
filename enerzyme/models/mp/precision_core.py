"""Boundaries for measured FP64 regions in a composable message-passing graph.

A stage opts in with the GraphContext fields it reads. The step index is
an execution position, so a tied module need not run wide at every use.
Preprocessors may expose shorter closed intervals with their own round trips.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, fields, replace

import torch
from torch.utils._pytree import tree_map

from .graph import GraphContext
from .nn.guards import can_inline, has_hooks
from .precision_regions import unconditional


def _cast(tree, dtype):
    def convert(x):
        return x.to(dtype) if torch.is_tensor(x) and x.is_floating_point() else x

    return tree_map(convert, tree)


# Collect at import time. Dynamo 2.5 cannot inline dataclasses.replace.
_CONTEXT_FIELDS = tuple(field.name for field in fields(GraphContext))


def _wide_context(ctx, names, cache, geometry=None):
    data = {k: getattr(ctx, k) for k in _CONTEXT_FIELDS}
    # Cloud stages declare the floating geometry inside the cache itself.
    data["cache"] = cache
    for k in names:
        if geometry is not None and data[k] is not None and geometry.get(k) is not None:
            data[k] = geometry[k]
        else:
            data[k] = _cast(data[k], torch.float64)
    return GraphContext(**data)


def _wide_call(module, data, ctx, contexts, geometry=None):
    fields = module.precision_fields
    keys = getattr(module, "precision_cache_inputs", None)
    if keys is None:
        ctx = _wide_context(ctx, fields, ctx.cache)
    else:
        # Rebuild floating geometry and projections inside the interval.
        # Only declared discrete inputs cross from the original cache.
        key = fields, keys
        if key not in contexts:
            cache = {k: ctx.cache[k] for k in keys if k in ctx.cache}
            contexts[key] = _wide_context(ctx, fields, cache, geometry)
        wide = contexts[key]
        if not torch.compiler.is_compiling():
            # The lowering takes the live module as its first argument.
            # Its instructions can cross the precision boundary. Projections
            # and cached geometry from the narrower call cannot.
            execution = ("recipe_execution", module)
            if execution in ctx.cache:
                wide.cache[execution] = ctx.cache[execution]
        ctx = wide
    return _call_double(module, data, ctx)


def _call_double(module, *args):
    # Cast live coefficients on the tape. Tied parameters keep one leaf
    # and the selected plan owns no copy of the weights.
    params = {
        name: value.double()
        for name, value in (*module.named_parameters(), *module.named_buffers())
        if value.is_floating_point()
    }
    return torch.func.functional_call(module, params, args)


def _radial_prefix(model):
    """Require a closed distance, strict selection and radial basis chain."""
    from ..layers.rbf import BesselRBFLayer, GaussianRBFLayer, ExpNormalSmearing, SmoothBesselRBFLayer
    from .fusion import direct_range, _plain

    if len(model.pre_sequence) < 3 or not direct_range(model):
        return False
    distance, ranges, basis = model.pre_sequence[0], model.pre_sequence[1], model.pre_sequence[2]
    return (
        distance._with_vector
        and distance._name_mapping["Dij"] == "Dij_lr"
        and type(basis) in (BesselRBFLayer, GaussianRBFLayer, ExpNormalSmearing, SmoothBesselRBFLayer)
        and _plain(basis, "get_rbf", "_get_rbf", "_cutoff_column")
        and _plain_stage(basis)
        and all(unconditional(layer) for layer in (distance, ranges, basis))
        and all(k == v for k, v in basis._name_mapping.items())
        and ("cutoff_values_sr" not in basis._input_fields or ranges.cutoff_fn is not None)
        and not hasattr(model, "_precision_after_geometry")
        and ranges.cutoff_sr == basis.cutoff_sr
    )


def _direct_radial_inputs(model):
    """Require the same short-range producers and order at the first interaction."""
    from ..layers.atom_embedding import BaseAtomEmbedding

    if model.requires.edge_set != "sr" or not model.requires.rbf:
        return False
    names = ("rbf", "Dij_sr", "vij_sr", "cutoff_values_sr", "idx_i_sr", "idx_j_sr")
    if any(model._name_mapping.get(k, k) != k for k in names):
        return False
    # Only independent atom tables may intervene. A new pair selection or
    # a projection replacing a public field would invalidate the direct path.
    for i in range(3, len(model.pre_sequence)):
        layer = model.pre_sequence[i]
        if (not isinstance(layer, BaseAtomEmbedding) or has_hooks(layer)
                or any(layer._name_mapping.get(k, k) in names for k in layer._output_fields)):
            return False
    return True


def execute_radial_prefix(model, data, edges=None):
    """Keep the original neighbor mask and widen only the selected geometry."""
    distance, ranges, basis = model.pre_sequence[0], model.pre_sequence[1], model.pre_sequence[2]
    if torch.compiler.is_compiling():
        # The selected path bypasses the range module after choosing the
        # neighbors. A hook added since planning must never be skipped.
        torch._assert(not (has_hooks(distance) or has_hooks(ranges) or has_hooks(basis)),
                      "The radial precision prefix changed after selection.")
    elif not _radial_prefix(model):
        raise ValueError("The radial precision prefix changed after selection.")
    positions = data["Ra"]
    if positions.dtype not in (torch.float32, torch.float64) or torch.is_autocast_enabled(positions.device.type):
        raise ValueError("A radial precision span requires FP32 or FP64 without autocast.")
    state = distance(data)
    i, j = state["idx_i"], state["idx_j"]
    if edges is None:
        edges = ranges._edge_indices(state["Dij_lr"], i, j, state["vij_lr"], positions)
    # Recompute the subtraction itself. Widening a rounded displacement
    # leaves the original input to the distance and basis derivatives.
    offsets = data.get("offsets")
    short = dict(idx_i_sr=i.index_select(0, edges), idx_j_sr=j.index_select(0, edges))
    wide = distance.get_output(positions.double(), short["idx_i_sr"], short["idx_j_sr"],
                               offsets.index_select(0, edges).double() if offsets is not None else None)
    short["Dij_sr"], short["vij_sr"] = wide["Dij"], wide["vij"]
    if ranges.cutoff_fn is not None:
        short["cutoff_values_sr"] = ranges.cutoff_fn(wide["Dij"], ranges.cutoff_sr, ranges.cuton)
    short = _call_double(basis, short)
    state.update(_cast(short, state["Dij_lr"].dtype))
    if getattr(model, "_precision_joined", False):
        if not _direct_radial_inputs(model) or "_wide_geometry" in state:
            raise ValueError("The direct radial inputs changed after precision selection.")
        # Public fields and all other consumers retain model precision.
        # The private branch stays on this call's coordinate derivative tape.
        state["_wide_geometry"] = dict(
            dist=short["Dij_sr"], rbf=short["rbf"],
            vec=-short["vij_sr"] if model.requires.edge_convention == "swap" else short["vij_sr"],
            cutoff_values=short.get("cutoff_values_sr"),
        )
    return state


def execute_span(model, inputs, ctx):
    """Keep internal activations wide. Side exits, including taps, stay public."""
    first, last = model._precision_steps
    geometry = inputs.pop("_wide_geometry", None) if getattr(model, "_precision_joined", False) else None
    contexts = {}
    dtype = inputs[model.node_field].dtype
    if dtype not in (torch.float32, torch.float64) or torch.is_autocast_enabled(
        inputs[model.node_field].device.type
    ):
        raise ValueError("a precision span requires FP32 or FP64 without autocast")
    if first == 0:
        data = dict(inputs)
        for field in model.embed.input_fields:
            if field in data:
                data[field] = _cast(data[field], torch.float64)
        state = _wide_call(model.embed, data, ctx, contexts)
    else:
        state = model.embed(inputs, ctx)

    project = (
        None if has_hooks(model.head) else getattr(model.head, "project_tap", None)
    )
    taps = [] if model.head.needs_taps else None
    for pos in range(len(model.schedule) + 1):
        if pos:
            block = model.blocks[model.schedule[pos - 1]]
            if first <= pos <= last:
                if first == pos:
                    state = _cast(state, torch.float64)
                state = _wide_call(block, state, ctx, contexts, geometry)
            else:
                state = block(state, ctx)
        if pos == last:
            state = _cast(state, dtype)
        if taps is not None:
            tap = _cast(state, dtype) if first <= pos < last else state
            taps.append(tap if project is None else project(tap, ctx, pos))
    return model.head(state, ctx, taps, inputs)


class _WideProjection(torch.nn.Module):
    """A closed linear projection with the same parameter names and objects."""

    def __init__(self, linear):
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.weight = linear.weight
        self.bias = linear.bias
        self.training = linear.training

    def forward(self, x):
        if x.dtype not in (torch.float32, torch.float64) or torch.is_autocast_enabled(
            x.device.type
        ):
            raise ValueError("a precision span requires FP32 or FP64 without autocast")
        bias = None if self.bias is None else self.bias.double()
        return torch.nn.functional.linear(x.double(), self.weight.double(), bias).to(
            x.dtype
        )


@dataclass(frozen=True)
class CoreRegion:
    operations: tuple[str, ...]
    steps: tuple[int, int] | None = None
    provider: int | None = None
    radial: bool = False
    projection: str | None = None
    prefix: CoreRegion | None = None
    joined: bool = False

    @property
    def spans(self):
        if self.prefix is None:
            return (self.operations,)
        if self.joined:
            return (self.prefix.operations + self.operations,)
        return (self.prefix.operations, self.operations)

    def describe(self, model):
        return dict(
            layer="Core",
            path="",
            operations=[op for span in self.spans for op in span],
            params={"precision_spans": [list(span) for span in self.spans]},
        )

    def install(self, model):
        if self.prefix is not None:
            self.prefix.install(model)
            if self.joined:
                model._precision_joined = True
        if self.radial:
            model._precision_radial = True
        elif self.provider is not None:
            layer = model.pre_sequence[self.provider]
            layer.bind_precision_path(
                tuple(op.split(".", 2)[2] for op in self.operations)
            )
        elif self.projection is not None:
            linear = model.get_submodule(self.projection)
            model.set_submodule(self.projection, _WideProjection(linear))
        else:
            model._precision_steps = self.steps
        model.precision_spans = self.spans


def _plain_stage(m):
    # A functional call replaces floating buffers for its duration. In-place
    # updates to the temporary copies would silently lose running statistics.
    return all(
        can_inline(part)
        and not isinstance(
            part, (torch.jit.ScriptModule, torch.nn.modules.batchnorm._BatchNorm)
        )
        for part in m.modules()
    )


def core_regions(model):
    """Enumerate supported, contiguous regions without inspecting a preset name."""
    from .core import ComposableCore

    if (
        not isinstance(model, ComposableCore)
        or getattr(model, "precision_spans", None)
        or getattr(model.embed, "edge_only", False)
        or getattr(model, "_match_training_dropout", False)
        or not can_inline(model)
        or not _plain_stage(model.head)
        or "get_output" in vars(model)
        or "_forward" in vars(model)
    ):
        return
    prefixes = []
    uses = Counter(id(m) for _, m in model.named_modules(remove_duplicate=False))
    for i, layer in enumerate(model.pre_sequence):
        if (
            uses[id(layer)] == 1
            and hasattr(layer, "precision_paths")
            and _plain_stage(layer)
            and unconditional(layer)
            and "get_output" not in vars(layer)
            and "_forward" not in vars(layer)
            and all(k == v for k, v in layer._name_mapping.items())
        ):
            for path in layer.precision_paths():
                region = CoreRegion(
                    tuple(f"pre_sequence.{i}.{op}" for op in path), provider=i
                )
                yield region
                if i + 1 == len(model.pre_sequence):
                    prefixes.append(region)

    stages = [model.embed, *(model.blocks[i] for i in model.schedule)]
    names = ["embed", *(f"steps.{i}" for i in range(len(model.schedule)))]
    valid = [
        getattr(m, "precision_fields", None) is not None and _plain_stage(m)
        for m in stages
    ]
    # A typed block with its own cache may read the rounded prefix or
    # a direct FP64 branch. The atom embedding stays at model precision.
    radial = None
    if (len(valid) > 1 and valid[1] and hasattr(stages[1], "precision_cache_inputs")
            and _radial_prefix(model)):
        radial = CoreRegion(("pre_sequence.0.distance", "pre_sequence.1.cutoff", "pre_sequence.2.rbf"),
                            provider=2, radial=True)
        yield radial
    counts = Counter(model.schedule)
    for pos, index in enumerate(model.schedule, 1):
        if not valid[pos] or counts[index] != 1:
            continue
        for path in getattr(stages[pos], "precision_projections", ()):
            layer = stages[pos].get_submodule(path)
            if type(layer) is torch.nn.Linear and uses[id(layer)] == 1:
                yield CoreRegion(
                    (f"{names[pos]}.{path}",),
                    (pos, pos),
                    projection=f"blocks.{index}.{path}",
                )

    for start in range(len(stages)):
        for stop in range(start, len(stages)):
            if not valid[stop]:
                break
            region = CoreRegion(tuple(names[start : stop + 1]), (start, stop))
            yield region
            if start == 1 and radial is not None:
                yield replace(region, prefix=radial)
                if _direct_radial_inputs(model):
                    yield replace(region, prefix=radial, joined=True)
            # The preprocessor has its own public outputs. A second span
            # can start at the embedding, after the explicit round trip.
            if start == 0:
                for prefix in prefixes:
                    yield replace(region, prefix=prefix)


def bind_precision_spans(model, spans):
    """Reconstruct an accepted region from the ordinary Core parameters."""
    if isinstance(spans, (tuple, list)) and all(
        isinstance(span, (tuple, list)) and all(type(s) is str for s in span)
        for span in spans
    ):
        spans = tuple(map(tuple, spans))
        for region in core_regions(model):
            if region.spans == spans:
                plan = getattr(model, "layer_plan", None)
                if plan is not None:
                    if plan.receiver_plan is not None:
                        raise ValueError("A receiver plan cannot cross a precision span.")
                    model.layer_plan = None
                region.install(model)
                if plan is not None:
                    # Recompute both the signature and the legal fusion boundaries.
                    from .fusion import compile_layers

                    compile_layers(model, policy=plan.policy)
                return
    raise ValueError(f"unsupported or non-contiguous precision_spans {spans!r}")


def _boundary_tensors(name, value):
    """Only live float fields. Keep logical tuple names in diagnostics."""
    if torch.is_tensor(value):
        if value.is_floating_point() and value.numel():
            yield name, value
    elif isinstance(value, tuple) and hasattr(value, "_fields"):
        for key, x in zip(value._fields, value):
            yield from _boundary_tensors(f"{name}.{key}", x)
    elif isinstance(value, (list, tuple)):
        for i, x in enumerate(value):
            yield from _boundary_tensors(f"{name}.{i}", x)
    elif isinstance(value, dict):
        for key, x in value.items():
            yield from _boundary_tensors(f"{name}.{key}", x)


class BoundaryTrace:
    """Offline observations only. Arm tensor hooks *after* dE/dR was taken."""

    def __init__(self, net):
        self.states = {}
        self.adjoints = {}
        self.handles = []
        self.step = 0
        self.handles.append(net.embed.register_forward_hook(self._save_embed))
        for i in dict.fromkeys(net.schedule):
            self.handles.append(net.blocks[i].register_forward_hook(self._save_block))
        for i, layer in enumerate(net.pre_sequence):
            if hasattr(layer, "precision_paths"):

                def save(m, args, output, index=i):
                    fields = {
                        key: output[key]
                        for key in sorted(m._output_fields)
                        if key in output
                    }
                    self.states[f"pre_sequence.{index}"] = fields

                self.handles.append(layer.register_forward_hook(save))

    def _save_embed(self, m, args, state):
        self.states["embed"] = state

    def _save_block(self, m, args, state):
        self.states[f"steps.{self.step}"] = state
        self.step += 1

    def before_backward(self):
        for stage, state in self.states.items():
            for name, value in _boundary_tensors(stage, state):
                if value.requires_grad:

                    def save(grad, key=name):
                        self.adjoints[key] = grad.detach().cpu()

                    self.handles.append(value.register_hook(save))

    def finish(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        values = {
            name: v.detach().cpu()
            for stage, state in self.states.items()
            for name, v in _boundary_tensors(stage, state)
        }
        self.states.clear()
        return values, self.adjoints


def boundary_errors(stages, reference, measured):
    """Largest scaled primal and loss-adjoint discrepancy at each execution step."""
    report = {stage: {} for stage in stages}
    for kind, gold, values in zip(("forward", "backward"), reference, measured):
        if gold.keys() != values.keys():
            return None
        for key, x in gold.items():
            y = values[key]
            if x.shape != y.shape:
                return None
            ratio = float(((x - y.double()).abs() / (1 + x.abs())).max())
            if not 0 <= ratio < float("inf"):
                return None
            stage = (
                key.split(".", 1)[0]
                if key.startswith("embed.")
                else ".".join(key.split(".")[:2])
            )
            if stage not in report:
                return None
            row = report[stage]
            if ratio > row.get(kind, {}).get("error", -1):
                row[kind] = dict(error=ratio, field=key)
    return report


def order_regions(model, regions, parameter, trace):
    """Try the failing consumer, its producers and their unions before distant steps."""

    def discrepancy(stage):
        row = trace.get(stage, {})
        return row.get("backward", row.get("forward", {})).get("error", 0)

    focus = set()
    for pos, i in enumerate(model.schedule, 1):
        if parameter.startswith(f"blocks.{i}."):
            focus.add(pos)
    if parameter.startswith("embed."):
        focus.add(0)
    if not focus:
        # A producer can have a large adjoint even with no trainable parameters.
        hot = max(trace, key=discrepancy)
        focus.add(int(hot.split(".")[1]) + 1 if hot.startswith("steps.") else 0)

    def rank(region):
        if region.provider is not None:
            endpoints = [f"pre_sequence.{region.provider}"]
            distance = max(0, min(focus) - 1)
        else:
            start, end = region.steps
            endpoints = (
                (f"steps.{start - 1}",) if region.projection else region.operations
            )
            distance = min(max(0, start - pos, pos - 1 - end) for pos in focus)
        error = max(map(discrepancy, endpoints))
        return (
            distance,
            sum(map(len, region.spans)),
            len(region.spans),
            region.projection is None,
            -error,
            len(region.operations),
            region.spans,
        )

    return sorted(regions, key=rank)
