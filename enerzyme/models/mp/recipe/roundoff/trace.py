"""Empirical FP64 replay of a captured FP32 forward and coordinate VJP.

Keep the scalar operands of each original instruction. An ordinary module
conversion can change literals, branch choices and precomputed constants.
No tensor on this path carries an outward rounding guarantee.
"""

import math
import operator
from dataclasses import dataclass

import numpy as np
import torch
from torch.fx.node import map_aggregate


def _node_format(node):
    """A forward or backward ATen instruction has at most one real result format."""
    formats = {t.dtype for t in torch.utils._pytree.tree_leaves(node.meta.get("val"))
               if torch.is_tensor(t) and (t.is_floating_point() or t.is_complex())}
    if len(formats) > 1:
        raise ValueError(f"{node.name} has mixed result formats.")
    return next(iter(formats), None)


def vjp_seed(graph):
    """Find the same cut for empirical, interval and signed VJP replays."""
    energy, _ = list(graph.graph.nodes)[-1].args[0]
    candidates = [n for n in graph.graph.nodes if n.target == torch.ops.aten.ones_like.default
                  and n.args[0].target == torch.ops.aten.sum.default and n.args[0].args[0] is energy]
    if len(candidates) != 1:
        raise ValueError("Expected a unique unit seed on the summed energy.")
    return candidates[0]


def _format64(dtype):
    return {torch.float32: torch.float64, torch.complex64: torch.complex128}.get(dtype, dtype)


def _widen_group(x):
    # Some native operators return a tuple of saved values and indices.
    return map_aggregate(x, lambda t: t.to(dtype=_format64(t.dtype)) if torch.is_tensor(t) else t)


def lift(graph, *, saved=False):
    """Compile a double replay, optionally starting at the reverse seed."""
    aten = torch.ops.aten
    seed = vjp_seed(graph) if saved else None
    active = not saved
    target = torch.fx.Graph()
    formats, copied, converted = {}, {}, {}
    literals, grids, tables = [], [], []

    def high(node):
        if node not in converted:
            converted[node] = target.call_function(_widen_group, (copied[node],))
        return converted[node]

    for n in graph.graph.nodes:
        if n is seed:
            active = True
        fmt = _node_format(n)
        if n.op == "get_attr":
            t = graph.get_parameter(n.target) if n.target in graph._parameters else getattr(graph, n.target)
            if not torch.is_tensor(t):
                raise ValueError(f"Cannot promote attribute {n.target}.")
            fmt = t.dtype if t.is_floating_point() or t.is_complex() else None
        formats[n] = fmt
        if n.op == "call_function" and n.target is not operator.getitem:
            if not isinstance(n.target, torch._ops.OpOverload) or n.target.namespace != "aten":
                raise ValueError(f"Cannot promote a custom operator at {n.name}.")
            if n.target._schema.is_mutable and not n.target._schema.name.endswith("_"):
                raise ValueError("Explicit output buffers are unsupported in the promoted replay.")
        if not active:
            copied[n] = target.node_copy(n, copied.__getitem__)
            continue
        if n.op in ("placeholder", "get_attr") or n.target in (aten.linspace.default, aten.logspace.default):
            copied[n] = target.node_copy(n, copied.__getitem__)
            if n.op == "call_function":
                grids.append(n.name)
            elif (n.op == "get_attr" and fmt == torch.float64 and not t.requires_grad and n.users
                  and all(u.target == aten._to_copy.default and u.kwargs.get("dtype") == torch.float32
                          for u in n.users)):
                # Materialize the fixed operand *after* its storage conversion.
                copied[n] = target.call_function(aten._to_copy.default, (copied[n],), {"dtype": torch.float32})
                tables.append(n.name)
            converted[n] = high(n) if fmt is not None else copied[n]
            continue
        if n.op == "output":
            target.node_copy(n, high)
            continue
        if n.op != "call_function":
            raise ValueError(f"Expected a functional ATen trace at {n.name}.")
        m = target.node_copy(n, high)
        converted[n] = m
        if n.target is operator.getitem:
            continue
        kind = fmt or next((formats[v] for v in n.all_input_nodes if formats[v]), None)
        scalar32 = kind in (torch.float32, torch.complex64)

        def convert(x, *, scalar32=scalar32, name=n.name):
            if isinstance(x, torch.dtype):
                return _format64(x)
            if scalar32 and type(x) is float:
                y = float(np.float32(x))
                if x != y:
                    if not math.isfinite(y):
                        raise ValueError(f"Scalar exceeds the FP32 range at {name}.")
                    literals.append(name)
                return y
            return x

        args = list(map_aggregate(m.args, convert))
        kwargs = dict(map_aggregate(m.kwargs, convert))
        if scalar32 and any(type(v) is int and abs(v) > 2**24 for v in (*args, *kwargs.values())):
            # make_fx can record add.Tensor(t, 16777217). ATen converts
            # that integer to the working format, unlike an integer axis.
            for i, arg in enumerate(n.target._schema.arguments):
                if str(arg.type) not in ("number", "Tensor"):
                    continue
                value = args[i] if i < len(args) else kwargs.get(arg.name)
                if type(value) is int and abs(value) > 2**24:
                    if i < len(args):
                        args[i] = convert(float(value))
                    else:
                        kwargs[arg.name] = convert(float(value))
        # An integer count can feed an implicit default-float square root.
        if n.target == aten.sqrt.default and formats[n.args[0]] is None and fmt == torch.float32:
            with target.inserting_before(m):
                args[0] = target.call_function(aten._to_copy.default, (args[0],), {"dtype": torch.float64})
        if (fmt in (torch.float32, torch.complex64) and kwargs.get("dtype") is None
                and any(a.name == "dtype" and a.kwarg_only for a in n.target._schema.arguments)):
            kwargs["dtype"] = _format64(fmt)
        m.args, m.kwargs = tuple(args), kwargs
        if fmt:
            m.meta["expected_promotion"] = _format64(fmt)
    target.lint()
    module = torch.fx.GraphModule(graph, target)
    return module, dict(literal_sites=sorted(set(literals)), fixed_grids=grids, stored_casts=tables,
                        instructions=len(target.nodes), saved_forward=saved)


class _Verify(torch.fx.Interpreter):
    """Reject a kernel that keeps low-precision outputs in the lifted region."""

    def run_node(self, n):
        out = super().run_node(n)
        dtype = n.meta.get("expected_promotion")
        if dtype is not None:
            for v in torch.utils._pytree.tree_leaves(out):
                if torch.is_tensor(v) and (v.is_floating_point() or v.is_complex()) and v.dtype != dtype:
                    raise ValueError(f"Unexpected precision after promoting {n.name}.")
        return out


def checked_result(outputs, reference):
    if len(outputs) != 2:
        raise ValueError("Expected one energy and coordinate VJP.")
    for x, y in zip(outputs, reference, strict=True):
        if (not torch.is_tensor(x) or x.device != y.device or x.dtype != torch.float64 or x.shape != y.shape
                or not torch.isfinite(x).all()):
            raise ValueError("Promoted trace needs finite FP64 energies and forces with unchanged shapes.")
    return tuple(outputs)


@torch.no_grad()
def replay(graph, x, actual, *, saved=False):
    high, info = lift(graph, saved=saved)
    output = checked_result(_Verify(high).run(x.detach().clone()), actual)
    return info, output


def estimate_roundoff(model, data, *, split_vjp=False, control=None):
    """Estimate FP32 arithmetic error at one CPU pose by lifting the captured graph.

    The replay retains fixed tables, grids, rounded literals and the executed
    coordinate pullback. Both comparisons are empirical. A small gap can also
    mean that both executions made the same error.
    """
    from ...precision_identity import numerical_target
    from ..precision_report import _fixed_execution, _format
    from .analysis import _capture

    device, dtype = _format(model)
    if (device.type != "cpu" or dtype != torch.float32 or data["Ra"].dtype != dtype
            or data["Ra"].device != device or not torch.is_grad_enabled() or torch.compiler.is_compiling()):
        raise ValueError("Estimate a CPU FP32 trace in eager mode with gradients enabled.")
    if type(split_vjp) is not bool:
        raise ValueError("split_vjp must be boolean.")

    def difference(left, right):
        gap = (left.detach().double() - right.detach().double()).flatten()
        norm, maximum = float(gap.norm()), float(gap.abs().max())
        if not math.isfinite(norm) or not math.isfinite(maximum):
            raise ValueError("Non-finite gap in FP64 replay.")
        return dict(frobenius=norm, max_abs=maximum)

    with _fixed_execution(models=(model,)):
        if control is None:
            graph, actual = _capture(model, data)
        else:
            if control.model is not model or control.info["split_vjp"] != split_vjp or control.mode != "trace":
                raise ValueError("Trace reuse requires one model and fixed reverse replay settings.")
            actual, high, frozen, stored, usage = control.stream(data)
        if (actual[0].numel() != 1 or actual[1].shape != data["Ra"].shape
                or any(x.dtype != dtype or x.device != device for x in actual)):
            raise ValueError("Expected one FP32 molecular energy and one force vector per atom.")
        if control is None:
            info, high = replay(graph, data["Ra"], actual)
        else:
            info = stored.info
        result = dict(dtype=str(dtype), target=numerical_target(device), graph=info,
                      estimated={k: difference(a, b) for k, a, b in zip(("E", "Fa"), actual, high, strict=True)})
        if control is not None:
            result["reuse"] = usage
        if split_vjp:
            if control is None:
                stats, (_, reverse) = replay(graph, data["Ra"], actual, saved=True)
            else:
                stats, reverse = stored.cut_info, frozen["Fa"]
            result["saved_forward"] = dict(graph=stats, forward=difference(reverse, high[1]),
                                            reverse=difference(actual[1], reverse))
    if control is not None:
        from copy import deepcopy

        return deepcopy(result)
    return result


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
    from torch.fx.experimental.proxy_tensor import make_fx

    def capture(*args):
        with _HostReads() as host:
            outputs = run(*args)
        return outputs, tuple(host.reads)

    low = make_fx(capture, _error_on_data_dependent_ops=False)(*arguments)
    graph = torch.fx.Graph()
    outputs, _ = graph.graph_copy(low.graph, {})
    graph.output(outputs)
    graph.eliminate_dead_code()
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
    end.args = ((outputs, tuple(scalars), tuple(shapes), copies),)
    low.graph.eliminate_dead_code()
    low.recompile()
    return low, program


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
    return tuple((k, tuple(v.shape), str(v.dtype)) if torch.is_tensor(v)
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

    def __init__(self, model, graphs, fmt, *, mode="trace", split_vjp=False):
        self.model, self.fmt, self.mode = model, fmt, mode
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

    def _build(self, data):
        from ..precision_report import _prepare

        inputs = _prepare(data, *self.fmt, torch.eye(3, dtype=torch.double))
        keys = tuple(k for k in sorted(inputs) if torch.is_tensor(inputs[k]))
        fixed = {k: x for k, x in inputs.items() if k not in keys}

        def run(*tensors):
            out = self.model(dict(fixed, **dict(zip(keys, tensors, strict=True))))
            return out["E"], out["Fa"]

        def arguments():
            return tuple(inputs[k].detach().clone().requires_grad_(k == "Ra") for k in keys)

        reference = tuple(v.detach().clone() for v in run(*arguments()))
        low, program = _capture_control(run, arguments())
        high, info = lift(program)
        saved, cut_info = lift(program, saved=True) if self.info["split_vjp"] else (None, None)
        with torch.no_grad():
            result, *guards = low(*arguments())
            self._verify(result, reference)
            checked_result(_Verify(high).run(*arguments()), reference)
            if saved is not None:
                checked_result(_Verify(saved).run(*arguments()), reference)
        self.info["graphs"] += 1
        for k, observed in zip(("scalar_reads", "dynamic_shapes", "host_copies"), guards, strict=True):
            self.info[k] = self.info.get(k, 0) + len(observed)
        return _Program(keys, low, high, saved, guards, info, cut_info)

    @staticmethod
    def _verify(replay, actual):
        if any(a.dtype != b.dtype or a.device != b.device or not torch.equal(a, b)
               for a, b in zip(replay, actual, strict=True)):
            raise _ReplayMismatch("The original ATen replay changed at this pose. "
                                  "Check custom kernels, branch changes or nondeterministic operations.")

    def compare(self, data, inputs):
        signature = self.layout[id(data)] if self.layout else _signature(data)
        if signature not in self.cache:
            # A size limit keeps a long, heterogeneous trajectory from
            # retaining one graph module for every edge count.
            if len(self.cache) >= 4:
                self.cache.pop(next(iter(self.cache)))
            self.cache[signature] = self._build(self.sources.get(signature, data))
        program = self.cache[signature]
        args = [inputs[k].detach().clone() for k in program.keys]
        out = self.model(inputs)
        actual = out["E"], out["Fa"]
        with torch.no_grad():
            try:
                result, *current = program.low(*(x.clone() for x in args))
            except (RuntimeError, IndexError) as exc:
                raise _ReplayMismatch("The original ATen replay failed on this input.") from exc
            self._verify(result, actual)
            _verify_inputs(current, program.guards)
            frozen = None
            if program.saved is not None:
                energy, force = checked_result(program.saved(*(x.clone() for x in args)), actual)
                if not torch.equal(energy, actual[0].double()):
                    raise ValueError("The saved-operand replay changed the forward energy.")
                frozen = {"E": energy, "Fa": force}
            e, f = checked_result(program.high(*args), actual)
        self.info["checked_poses"] += 1
        return out, {"E": e, "Fa": f}, frozen

    def stream(self, data):
        """Recapture on a changed frame. Randomized tests never use this fallback."""
        from ..precision_report import _prepare

        def evaluate():
            inputs = _prepare(data, *self.fmt, torch.eye(3, dtype=torch.double))
            return self.compare(data, inputs)

        key = _signature(data)
        reuse = key in self.cache
        action = "reused" if reuse else "captured"
        try:
            actual, high, frozen = evaluate()
        except _ReplayMismatch:
            if not reuse:
                raise
            del self.cache[key]
            actual, high, frozen = evaluate()
            action = "recaptured"
        program = self.cache[key]
        counts = dict(zip(("scalar_reads", "dynamic_shapes", "host_copies"), map(len, program.guards), strict=True))
        return ((actual["E"], actual["Fa"]), (high["E"], high["Fa"]), frozen,
                program, dict(action=action, **counts))
