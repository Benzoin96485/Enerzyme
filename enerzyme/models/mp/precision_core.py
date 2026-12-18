"""Boundaries for measured FP64 regions in a composable message-passing graph.

A stage opts in with the GraphContext fields it reads. The step index is
an execution position, so a tied module need not run wide at every use.
Preprocessors may expose shorter closed intervals with their own round trips.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace

import torch
from torch.utils._pytree import tree_map

from .nn.guards import can_inline, has_hooks
from .precision_regions import unconditional


def _cast(tree, dtype):
    def convert(x):
        return x.to(dtype) if torch.is_tensor(x) and x.is_floating_point() else x

    return tree_map(convert, tree)


def _wide_call(module, data, ctx):
    fields = {k: _cast(getattr(ctx, k), torch.float64) for k in module.precision_fields}
    ctx = replace(ctx, **fields)
    params = {
        name: value.double()
        for name, value in module.named_parameters()
        if value.is_floating_point()
    }
    params.update(
        {
            name: value.double()
            for name, value in module.named_buffers()
            if value.is_floating_point()
        }
    )
    # Keep differentiable casts to the actual parameters, including mixed
    # force-loss derivatives. Never store converted weights in the plan.
    return torch.func.functional_call(module, params, (data, ctx))


def execute_span(model, inputs, ctx):
    """Keep internal activations wide. Side exits, including taps, stay public."""
    first, last = model._precision_steps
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
        state = _wide_call(model.embed, data, ctx)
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
                state = _wide_call(block, state, ctx)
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
    projection: str | None = None
    prefix: CoreRegion | None = None

    @property
    def spans(self):
        if self.prefix is None:
            return (self.operations,)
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
        if self.provider is not None:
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
                region.install(model)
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
