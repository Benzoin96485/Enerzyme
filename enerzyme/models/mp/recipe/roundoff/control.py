"""Checked FP64 replay for single poses, streams and rotation statistics."""

import math
from dataclasses import dataclass

import torch
from torch.fx.node import map_aggregate

from . import choices
from .trace import _replay_difference, _Verify, capture_aten, checked_result, lift


def _unfused_copy(model):
    """Isolate already optimized CUDA graph executors from a new trace.

    Disabling JIT optimization has no effect on an execution plan already
    cached in a ScriptModule or ScriptFunction. Reload only those executors
    in memory. Generated e3nn kernels already expose their original FX graph.
    """
    from copy import deepcopy
    from io import BytesIO

    from .....certification.inputs import model_digest
    from ...equivariant.e3nn.dispatch import _GeneratedKernel, _dispatch_spherical_harmonics, _spherical_harmonics
    from ...nn.guards import can_inline

    memo = {}
    generated = False

    def refresh(value):
        if id(value) not in memo:
            with BytesIO() as stream:
                torch.jit.save(value, stream)
                stream.seek(0)
                memo[id(value)] = torch.jit.load(stream)

    for layer in model.modules():
        if isinstance(layer, torch.jit.ScriptModule):
            if not can_inline(layer):
                raise ValueError("Cannot refresh a scripted kernel with hooks or overridden methods.")
            refresh(layer)
        elif type(layer) is _GeneratedKernel or getattr(layer, "sph_func", None) is _dispatch_spherical_harmonics:
            generated = True
        else:
            for value in vars(layer).values():
                if isinstance(value, torch.jit.ScriptFunction):
                    refresh(value)
    if not memo and not generated:
        return model

    replica = deepcopy(model, memo)
    for layer in replica.modules():
        if type(layer) is _GeneratedKernel:
            object.__setattr__(layer, "_script_forward", layer._fx.forward)
        if getattr(layer, "sph_func", None) is _dispatch_spherical_harmonics:
            layer.sph_func = _spherical_harmonics
    if model_digest(replica) != model_digest(model):
        raise ValueError("The eager control changed the stored model tensors.")
    return replica


class _HostReads(torch.overrides.TorchFunctionMode):
    """Expose list and NumPy conversions that make_fx can otherwise omit."""

    def __init__(self):
        self.reads = []

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func in (torch.Tensor.tolist, torch.Tensor.numpy):
            self.reads.append(torch.ops.aten.clone.default(args[0]))
        return func(*args, **(kwargs or {}))


def _shape(value):
    return map_aggregate(value, lambda v: tuple(v.shape) if torch.is_tensor(v) else v)


def _capture_control(run, arguments):
    """Keep host decisions in a separate verification graph.

    A scalar read can specialize a branch whose low precision outputs
    coincide even though its promoted predictions differ. Check those
    reads and dynamic output shapes before reusing the lifted program.
    """
    def capture(*args):
        with _HostReads() as host:
            outputs = run(*args)
        return outputs, tuple(host.reads)

    low = capture_aten(capture, *arguments)
    graph, mapping = torch.fx.Graph(), {}
    outputs, _ = graph.graph_copy(low.graph, mapping)
    graph.output(outputs)
    graph.eliminate_dead_code()
    labels, sites = choices.parameterize(graph, low.graph, mapping)
    program = torch.fx.GraphModule(low, graph)

    nodes = list(low.graph.nodes)
    end = nodes[-1]
    outputs, copies = end.args[0]
    scalars, shapes = [], []
    for n in nodes:
        if n.op != "call_function" or not isinstance(n.target, torch._ops.OpOverload):
            continue
        tags = n.target.tags
        if torch.Tag.data_dependent_output in tags:
            scalars.append(n)
        if torch.Tag.dynamic_output_shape in tags:
            # Collect the size at this point, before any in-place resize.
            with low.graph.inserting_after(n):
                shapes.append(low.graph.call_function(_shape, (n,)))
    end.args = ((outputs, tuple(scalars), tuple(shapes), copies, labels),)
    low.graph.eliminate_dead_code()
    low.recompile()
    return low, program, sites


class _ReplayMismatch(ValueError):
    """A captured execution no longer represents the current inputs."""


def _verify_inputs(guards, stored):
    scalars, shapes, copies = guards
    expected, sizes, reads = stored
    if (repr(scalars) != repr(expected) or shapes != sizes or
            any(x.dtype != y.dtype or x.shape != y.shape or not torch.equal(
                x.contiguous().reshape(-1).view(torch.uint8), y.contiguous().reshape(-1).view(torch.uint8))
                for x, y in zip(copies, reads, strict=True))):
        raise _ReplayMismatch("The original ATen replay changed a host read or dynamic output shape. "
                              "Capture the new frame separately.")


def _signature(data):
    return tuple((k, tuple(v.shape), v.stride(), str(v.dtype)) if torch.is_tensor(v)
                 else (k, repr(v)) for k, v in sorted(data.items()))


@dataclass
class _Program:
    keys: tuple
    low: torch.fx.GraphModule
    high: torch.fx.GraphModule
    saved: torch.fx.GraphModule | None
    guards: list
    info: dict
    cut_info: dict | None


class TraceControl:
    """Amortize graph capture over poses while checking each original replay.

    Sampled orientations never choose a graph. Each input layout uses the
    identity pose of its first supplied frame. Pass *every* tensor as an
    argument so a second frame can have different offsets, species or edges.
    """

    capacity = 4

    def __init__(self, model, graphs, fmt, *, mode="trace", split_vjp=False):
        from ..precision_report import MIXED_CAST_RULE, _mixed_input_policy

        if mode not in ("trace", "eager_trace"):
            raise ValueError("Use fp64_mode='trace' or 'eager_trace' for trace estimates.")
        self.source = self.model = model
        self.fmt, self.mode = fmt, mode
        self.sources = {}
        self.layout = {}
        for data in graphs:
            signature = _signature(data)
            self.sources.setdefault(signature, data)
            self.layout[id(data)] = signature
        self.cache = {}
        self.info = dict(mode=mode, dtype="torch.float64", graphs=0, checked_poses=0,
                         scope="Measured difference from a promoted ATen trace with rounded literals. "
                               "Control replay checked at each comparison pose. No exact-arithmetic bound.")
        self.info["split_vjp"] = split_vjp
        self.input_policy = _mixed_input_policy(model)
        if self.input_policy:
            self.info.update(input_policy=self.input_policy, cast_rule=MIXED_CAST_RULE)
        if split_vjp:
            self.info["scope"] += (" Also promote only the reverse pass at the summed energy seed. "
                                   "forward_Fa compares the two promoted forces, reverse_Fa compares "
                                   "the original control force with the saved-operand replay.")
        if mode == "eager_trace":
            if fmt[0].type == "cuda":
                self.model = _unfused_copy(model)
            self.info["refreshed_jit"] = self.model is not model
            self.info["scope"] += (" Optional MD kernels and JIT optimizations disabled and math SDPA "
                                   "requested only on the control path. "
                                   "The difference includes changes in dispatch. "
                                   "eager_path_max records the largest observed gaps before promotion.")
            self.info["eager_path_max"] = dict(E=0., Fa=0.)

    def layout_groups(self, graphs):
        """Return stable group numbers only if input layouts exceed cache capacity."""
        if len(self.sources) <= self.capacity:
            return None
        order = {key: i for i, key in enumerate(self.sources)}
        return [order[self.layout[id(data)]] for data in graphs]

    def _build(self, data):
        from ..precision_report import _energy_forces, _prepare

        # Random poses use a matrix product which can change input strides.
        # Capture the identity through the same preparation as those poses.
        identity = torch.eye(3, dtype=torch.float64, device="cpu") if self.layout else None
        inputs = _prepare(data, *self.fmt, identity)
        keys = tuple(k for k in sorted(inputs) if torch.is_tensor(inputs[k]))
        fixed = {k: x for k, x in inputs.items() if k not in keys}

        def run(*tensors):
            out = self.model(dict(fixed, **dict(zip(keys, tensors, strict=True))))
            return _energy_forces(out, inputs["Ra"].shape)

        def arguments():
            return tuple(inputs[k].detach().clone().requires_grad_(k == "Ra") for k in keys)

        reference = tuple(v.detach().clone() for v in run(*arguments()))
        low, program, sites = _capture_control(run, arguments())
        # A direct FP64-to-FP32 table cast is a live narrowing in a
        # mixed program. Match the fixed-coordinate interval interpreter.
        if self.input_policy:
            program.meta["mixed_policy"] = self.input_policy
        high, info = lift(program)
        saved, cut_info = lift(program, saved=True) if self.info["split_vjp"] else (None, None)
        with torch.no_grad():
            result, *guards, labels = low(*arguments())
            self._verify(result, reference)
            checked_result(_Verify(high).run(*arguments(), *labels), reference)
            if saved is not None:
                checked_result(_Verify(saved).run(*arguments(), *labels), reference)
        if sites:
            info["fixed_choices"] = sites
            if "fixed_choices" not in self.info:
                self.info["scope"] += " " + choices.SCOPE
                self.info["fixed_choices"] = {}
            self.info["fixed_choices"].update(sites)
        self.info["graphs"] += 1
        for k, observed in zip(("scalar_reads", "dynamic_shapes", "host_copies"), guards, strict=True):
            self.info[k] = self.info.get(k, 0) + len(observed)
        return _Program(keys, low, high, saved, guards, info, cut_info)

    @staticmethod
    def _verify(replay, actual):
        if difference := _replay_difference(replay, actual):
            raise _ReplayMismatch(f"The original ATen replay changed at this pose. {difference} "
                                  "Check JIT warm-up, custom kernels, branch changes or nondeterminism.")

    def compare(self, data, inputs):
        from ..precision_report import _energy_forces

        signature = self.layout[id(data)] if self.layout else _signature(data)
        if signature not in self.cache:
            # A size limit keeps a long, heterogeneous trajectory from
            # retaining one graph module for every edge count.
            if len(self.cache) >= self.capacity:
                self.cache.pop(next(iter(self.cache)))
            self.cache[signature] = self._build(self.sources.get(signature, data))
        program = self.cache[signature]
        args = [inputs[k].detach().clone() for k in program.keys]
        out = self.model(inputs)
        actual = _energy_forces(out, data["Ra"].shape)
        with torch.no_grad():
            try:
                result, *current, labels = program.low(*(x.clone() for x in args))
            except (RuntimeError, IndexError) as exc:
                raise _ReplayMismatch("The original ATen replay failed on this input.") from exc
            self._verify(result, actual)
            _verify_inputs(current, program.guards)
            # Bind this pose's discrete decisions in both promoted runs.
            # The graph cache contains no assignments from earlier poses.
            args.extend(labels)
            frozen = None
            if program.saved is not None:
                energy, force = checked_result(program.saved(*(x.clone() for x in args)), actual)
                if not torch.equal(energy, actual[0].double()):
                    raise ValueError("The saved-operand replay changed the forward energy.")
                frozen = {"E": energy, "Fa": force}
            e, f = checked_result(program.high(*args), actual)
        self.info["checked_poses"] += 1
        return out, {"E": e, "Fa": f}, frozen, labels

    def evaluate(self, data, inputs):
        """Measure the candidate with normal dispatch, then check the control."""
        if self.mode == "trace":
            low, high, frozen, labels = self.compare(data, inputs)
            return low, low, high, frozen, labels

        from torch.nn.attention import SDPBackend, sdpa_kernel

        from ...nn.md_kernels import md_inference_kernels
        from ..precision_report import _promoted_inputs

        copied = _promoted_inputs(inputs, widen=False)
        candidate = self.source(inputs)
        # CUDA kernels can write outside ATen, JIT fusion can hide
        # writes from make_fx and fused attention may not support FP64.
        # Change these choices only while computing the control.
        with md_inference_kernels(False), sdpa_kernel(SDPBackend.MATH), torch.jit.optimized_execution(False):
            low, high, frozen, labels = self.compare(data, copied)
        return candidate, low, high, frozen, labels

    def stream(self, data):
        """Recapture on a changed frame. Randomized tests never use this fallback."""
        from ..precision_report import _prepare

        def evaluate():
            inputs = _prepare(data, *self.fmt, None)
            return self.evaluate(data, inputs)

        key = _signature(data)
        reuse = key in self.cache
        action = "reused" if reuse else "captured"
        try:
            candidate, low, high, frozen, labels = evaluate()
        except _ReplayMismatch:
            if not reuse:
                raise
            del self.cache[key]
            candidate, low, high, frozen, labels = evaluate()
            action = "recaptured"
        program = self.cache[key]
        counts = dict(zip(("scalar_reads", "dynamic_shapes", "host_copies"), map(len, program.guards), strict=True))
        if labels:
            from .....certification.inputs import tensor_digest

            counts["labels_sha256"] = tensor_digest(zip(program.info["fixed_choices"], labels, strict=True))
        return candidate, low, high, frozen, program, dict(action=action, **counts)


def _difference(left, right):
    if left.shape != right.shape:
        raise ValueError("Expected matching energy and force members.")
    gap = (left - right).reshape(len(left), -1)
    norms = gap.norm(dim=1)
    norm, maximum = float(norms.max()), float(gap.abs().max())
    if not math.isfinite(norm) or not math.isfinite(maximum):
        raise ValueError("Non-finite gap in FP64 replay.")
    item = dict(frobenius=norm, max_abs=maximum)
    if len(left) > 1:
        item.update(member_norms=norms.tolist())
    return item


def estimate_roundoff(model, data, *, split_vjp=False, mode="trace", control=None):
    """Estimate FP32 gaps by lifting a checked trace at one input pose.

    With an eager control the total gap includes any change of kernels.
    Report this term separately before splitting the remaining error
    into effects of saved operands and reverse arithmetic. Norms need
    not add. The estimate can miss errors shared by the two executions.
    """
    from copy import deepcopy

    from ...precision_identity import numerical_target
    from ..precision_report import _aligned, _dtypes, _fixed_execution, _format, _parameter_format

    fmt = _format(model)
    device, dtype = _parameter_format(model)
    if dtype != torch.float32 or not torch.is_grad_enabled() or torch.compiler.is_compiling():
        raise ValueError("Estimate a CPU FP32 or CUDA FP32 trace in eager mode with gradients enabled.")
    if type(split_vjp) is not bool:
        raise ValueError("split_vjp must be boolean.")
    reuse = control is not None
    if not reuse:
        control = TraceControl(model, (), fmt, mode=mode, split_vjp=split_vjp)
    elif (control.source is not model or control.info["split_vjp"] != split_vjp or control.mode != mode
          or control.fmt != fmt):
        raise ValueError("Trace reuse requires one model and fixed replay settings.")

    models = (model,) if control.model is model else (model, control.model)
    with _fixed_execution(fmt, models=models):
        candidate, low, high, frozen, stored, usage = control.stream(data)

        output_dtypes = {k: str(candidate[k].dtype) for k in ("E", "Fa")}

        def members(out, *, promoted=False):
            allowed = (torch.float64,) if promoted else (dtype, fmt[1])
            if any(out[k].dtype not in allowed or out[k].device != device for k in ("E", "Fa")):
                raise ValueError(f"Expected energy and forces in {allowed} on {device}.")
            e, f = _aligned(out, data["Ra"].shape, None)
            return dict(E=e, Fa=f)

        low = members(low)
        candidate = members(candidate) if mode == "eager_trace" else low
        high = members(high, promoted=True)

        def gaps(target):
            return {k: _difference(candidate[k], target[k]) for k in ("E", "Fa")}

        result = dict(**_dtypes(model, fmt), target=numerical_target(device), mode=mode, members=len(candidate["E"]),
                      graph=stored.info, estimated=gaps(high))
        if fmt[1] != dtype:
            result["output_dtypes"] = output_dtypes
        if control.input_policy:
            result.update(input_policy=control.input_policy, cast_rule=control.info["cast_rule"])
        if mode == "eager_trace":
            result.update(dispatch=gaps(low), refreshed_jit=control.info["refreshed_jit"])
        if "fixed_choices" in stored.info:
            result.update(fixed_choices=dict(sites=stored.info["fixed_choices"], scope=choices.SCOPE,
                                             labels_sha256=usage.pop("labels_sha256")))
        if reuse:
            result["reuse"] = usage
        if split_vjp:
            frozen = members(frozen, promoted=True)
            result["saved_forward"] = dict(
                graph=stored.cut_info, forward=_difference(frozen["Fa"], high["Fa"]),
                reverse=_difference(low["Fa"], frozen["Fa"]))
    # A report must never alias mutable lists in the cached program.
    return deepcopy(result) if reuse else result
