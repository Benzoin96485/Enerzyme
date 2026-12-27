"""Use e3nn's scripted kernel eagerly and trace the same generated FX operations."""
from copy import deepcopy
from math import prod
import operator

import torch
from e3nn import o3
from e3nn.o3._spherical_harmonics import _spherical_harmonics
from e3nn.util import jit
from e3nn.util.codegen import CodeGenMixin

from ...nn.guards import can_inline, generated_signature
from ...nn.md_kernels import layout_trial, linear_trial
from ._multioutput import multioutput_linear, multioutput_plan

_SCRIPTED_SH = torch.jit.script(_spherical_harmonics)


class _BufferTracer(torch.fx.Tracer):
    # Keep scaled Wigner constants as operations on the original buffers when
    # FX retraces serialized code. Folding them produces new _tensor_constantN
    # attributes which cannot follow dtype changes or checkpoint assignments.
    proxy_buffer_attributes = True


def preserve_buffer_keys(module):
    """Keep generated FX kernels tied to the same Wigner buffers across pickle round trips."""
    for kernel in module.modules():
        if isinstance(kernel, torch.fx.GraphModule):
            kernel._tracer_cls = _BufferTracer
    return module


def _shared_signature(tp, graph, *, rebuilding=False):
    # FX may regenerate code on scripting or copying. Check pending edits only
    # at those boundaries, never emit source on the forward path.
    code = generated_signature(graph)
    if code is not None and (not rebuilding or graph.code == graph.graph.python_code("self").src):
        return code, tp.irreps_in1, tp.irreps_in2, tp.irreps_out, tp.weight_numel, tp._in1_dim, tp._in2_dim


def _dispatch_spherical_harmonics(lmax: int, x: torch.Tensor, y: torch.Tensor,
                                  z: torch.Tensor) -> torch.Tensor:
    if torch.jit.is_scripting():
        return _SCRIPTED_SH(lmax, x, y, z)
    # A transformed tensor need not have storage accessible to TorchScript.
    if torch.compiler.is_compiling() or torch._C._are_functorch_transforms_active():
        return _spherical_harmonics(lmax, x, y, z)
    return _SCRIPTED_SH(lmax, x, y, z)


class _GeneratedKernel(torch.nn.Module):
    """One registered set of constants for the two representations of an e3nn kernel."""

    trace_adapter = None
    _multioutput = None

    def __init__(self, graph, *, multioutput=None):
        super().__init__()
        if multioutput is not None:
            self._multioutput = multioutput
        self._bind(graph)

    def _bind(self, graph):
        # Both representations stay outside the module hierarchy. The wrapper
        # owns their constants under the exact names used in old checkpoints.
        self._buffers = graph._buffers
        self._non_persistent_buffers_set = graph._non_persistent_buffers_set
        object.__setattr__(self, "_fx", graph)
        native = jit.compile(graph, recurse=False)
        # Some opt_einsum_fx versions leave permute with a list of arguments.
        # FX graph_copy requires an outer tuple. Keep the inner dimensions list.
        for node in graph.graph.nodes:
            if not isinstance(node.args, tuple):
                node.args = tuple(node.args)
        self._script_code = graph.code
        object.__setattr__(self, "_script", native)
        object.__setattr__(self, "_script_forward", native.forward)
        if self._multioutput is not None:
            self._multioutput_code = graph.code
        self._sync_script_buffers()

    def _sync_script_buffers(self):
        for name, value in self._buffers.items():
            setattr(self._script, name, value)
        # An identity check on a small Python dict avoids reading every
        # constant through the TorchScript C++ interface on every step.
        self._script_buffers = self._buffers.copy()

    def _apply(self, fn, recurse=True):
        result = super()._apply(fn, recurse)
        self._sync_script_buffers()
        return result

    def __setattr__(self, name, value):
        super().__setattr__(name, value)
        native = self.__dict__.get("_script")
        if native is not None and name in self._buffers:
            # Also covers load_state_dict(assign=True). Ordinary loads copy in place.
            setattr(native, name, value)
            self._script_buffers[name] = value

    def train(self, mode=True):
        # These graphs have no children. Repeated model.train()/eval() calls
        # need no state update when this kernel is already in the requested mode.
        if mode is self.training:
            return self
        super().train(mode)
        self._script.train(mode)
        self._fx.train(mode)
        return self

    def __getstate__(self):
        state = super().__getstate__()
        graph = state.pop("_fx")
        state.pop("_script_code", None)
        state.pop("_script")
        state.pop("_script_forward")
        state.pop("_script_buffers")
        if self._multioutput is not None:
            # Retracing may rename nodes. Check for edits before rebuilding
            # the script, then bind to the new generated source in _bind.
            code = state.pop("_multioutput_code")
            if code != graph.code or code != graph.graph.python_code("self").src:
                state.pop("_multioutput")
        # FX's reducer stores generated code rather than the live graph. The
        # enclosing serializer shares its buffer storage and honors map_location.
        state["_generated_code"] = graph.__reduce__()
        return state

    def __setstate__(self, state):
        rebuild, arguments = state.pop("_generated_code")
        arguments[0]["_tracer_cls"] = _BufferTracer
        graph = rebuild(*arguments)
        super().__setstate__(state)
        graph._buffers = self._buffers
        graph._non_persistent_buffers_set = self._non_persistent_buffers_set
        self._bind(graph)
        self._script.train(self.training)
        self._fx.train(self.training)

    def __prepare_scriptable__(self):
        return self._script

    def forward(self, *args):
        if torch.compiler.is_compiling():
            if self.trace_adapter is not None:
                return self.trace_adapter(self._fx, *args)
            return self._fx(*args)
        # Dynamo can fall back inside a coordinate VJP after exhausting
        # its specialization budget. Scripted tensor products can then
        # lose mixed position/weight derivatives despite matching forces.
        if torch._C._are_functorch_transforms_active():
            return self._fx(*args)
        # functional_call temporarily swaps _buffers entries without
        # __setattr__. Only FX sees them. Never bind temporary parameters
        # or an FP64 view to the shared script.
        for name, value in self._script_buffers.items():
            if self._buffers.get(name) is not value:
                return self._fx(*args)
        if self._multioutput is not None and len(args) == 3:
            plan = self._multioutput
            trial = linear_trial() if len(plan.weights) > len(plan.inputs) else None
            layouts = layout_trial()
            if (trial is not None or layouts is not None) and self._fx.code == self._multioutput_code:
                if trial is not None:
                    trial["attempts"] += 1
                out = multioutput_linear(self, plan, *args, grouped=trial is not None, layouts=layouts)
                if out is not None:
                    if trial is not None:
                        trial["executed"] += 1
                    return out
        return self._script_forward(*args)


def copy_for_freeze(model):
    """Make an independent snapshot without serializing generated programs."""
    memo = {}
    programs = []
    for path, source in reversed(list(model.named_modules())):
        dual = type(source) is _GeneratedKernel
        graph = source._fx if dual else source
        if isinstance(graph, torch.fx.GraphModule):
            # GraphModule.__deepcopy__ loses hooks and rebuilds forward.
            if not can_inline(graph):
                raise ValueError("fixed graph optimization requires uninstrumented modules")
            if any(not isinstance(node.args, tuple) for node in graph.graph.nodes):
                raise ValueError(f"FX nodes at {path!r} require a tuple of arguments for copying")
            programs.append((path, graph, generated_signature(graph)))
        if id(source) in memo:
            continue
        if dual:
            if (source._script_forward is not source._script.forward or not can_inline(source._script)
                    or graph.code != source._script_code or graph._buffers is not source._buffers
                    or any(getattr(source._script, k, None) is not v for k, v in source._buffers.items())):
                raise ValueError("cannot freeze a modified generated script or mismatched FX graph")
        elif type(source) in (o3.Linear, o3.TensorProduct, o3.FullyConnectedTensorProduct,
                               o3.FullTensorProduct, o3.ElementwiseTensorProduct, o3.TensorSquare):
            names = vars(source).get("__codegen__")
            if not names or any(not isinstance(source._modules.get(n), torch.fx.GraphModule) for n in names):
                continue
        else:
            continue
        # Copy the ordinary nn.Module state. e3nn's pickle path would
        # serialize FX and its tensors, then retrace the generated Python.
        state = torch.nn.Module.__getstate__(source)
        if dual:
            state.pop("_script_forward")
            state.pop("_script_buffers")
        target = object.__new__(type(source))
        memo[id(source)] = target
        torch.nn.Module.__setstate__(target, deepcopy(state, memo))
        if dual:
            object.__setattr__(target, "_script_forward", target._script.forward)
            target._sync_script_buffers()
    snapshot = deepcopy(model, memo)
    # Copying executes pending graph edits and discards class overrides.
    # Compare the actual executable programs, allowing FX to rename locals.
    for path, graph, signature in programs:
        target = snapshot.get_submodule(path)
        if type(target) is _GeneratedKernel:
            target = target._fx
        before, after = type(graph), type(target)
        if (signature is None or signature != generated_signature(target)
                or getattr(before.__call__, "__code__", None) is not getattr(after.__call__, "__code__", None)
                or before.forward.__defaults__ != after.forward.__defaults__
                or before.forward.__kwdefaults__ != after.forward.__kwdefaults__):
            raise ValueError(f"FX program changed during copy at {path!r}, recompile or restore the methods")
        # FX re-registers only named buffers, dropping aliases and persistence.
        target._tracer_cls = graph._tracer_cls
        target._buffers = deepcopy(graph._buffers, memo)
        target._non_persistent_buffers_set = deepcopy(graph._non_persistent_buffers_set, memo)
    return snapshot


def _split_linear_partitions(owner, name, graph):
    """Give a complete group of disjoint linear slices a single concatenating VJP."""
    if (type(owner) is not o3.Linear or name != "_compiled_main" or owner._compiled_main is not graph
            or not owner.internal_weights or not owner.shared_weights or owner.bias_numel or owner.weight.ndim != 1
            or len(owner.irreps_in) < 2 or len(owner.instructions) < 2 or len(owner.irreps_out) < 2
            or {path.i_in for path in owner.instructions} != set(range(len(owner.irreps_in)))
            or not isinstance(graph, torch.fx.GraphModule) or graph._buffers or graph._tracer_cls is not None
            or not can_inline(owner) or not can_inline(graph)):
        return graph
    # A split returns sibling views with stricter mutation rules than narrow.
    # Accept only the generated, read-only contractions ending in a fresh cat.
    # Avoid recompiling pending graph edits or modifying a shared FX module.
    if ([n.target for n in graph.graph.nodes if n.op == "placeholder"] != ["x", "w", "b"]
            or graph.code != graph.graph.python_code("self").src):
        return graph
    fx = deepcopy(graph.graph)
    slices = {}
    functions = (getattr, operator.getitem, operator.add, operator.mul, torch.einsum, torch.tensordot, torch.cat)
    for node in fx.nodes:
        if node.op == "call_method" and node.target == "narrow":
            if len(node.args) != 4 or node.kwargs:
                return graph
            base, dim, start, width = node.args
            if (dim != -1 or type(start) is not int or type(width) is not int or width <= 0
                    or not isinstance(base, torch.fx.Node) or base.kwargs
                    or base.op != "call_method" or base.target != "reshape" or base.args[1:-1] != (-1,)
                    or not isinstance(base.args[0], torch.fx.Node) or base.args[0].op != "placeholder"):
                return graph
            slices.setdefault(base, []).append(node)
        elif node.op == "call_function":
            if node.target not in functions or node.kwargs.get("out") is not None:
                return graph
        elif node.op == "output":
            out = node.args[0]
            if (not isinstance(out, torch.fx.Node) or out.target != "reshape" or not out.args
                    or not isinstance(out.args[0], torch.fx.Node) or out.args[0].target is not torch.cat):
                return graph
        elif node.op == "call_method" and node.target in ("reshape", "permute", "new_zeros"):
            continue
        elif node.op != "placeholder":
            return graph
    expected = {"x": [t.dim for t in owner.irreps_in], "w": [prod(t.path_shape) for t in owner.instructions]}
    if len(slices) != 2 or {base.args[0].target for base in slices} != expected.keys():
        return graph
    for base, group in slices.items():
        widths = expected[base.args[0].target]
        if len(group) != len(widths) or base.args[-1] != sum(widths):
            return graph
        offset = 0
        for node, width in zip(group, widths, strict=True):
            if node.args[2:] != (offset, width):
                return graph
            offset += width
        with fx.inserting_before(group[0]):
            parts = fx.call_method("split", (base, widths, -1))
            items = [fx.call_function(operator.getitem, (parts, i)) for i in range(len(group))]
        for node, item in zip(group, items, strict=True):
            node.replace_all_uses_with(item)
            fx.erase_node(node)
    fx.lint()
    return torch.fx.GraphModule(graph, fx)


def install_generated_kernels(model):
    """Install dispatch only on generated, parameter-free tensor operations."""
    scripted = False
    for owner in list(model.modules()):
        names = getattr(owner, "__codegen__", ())
        if names and not isinstance(owner, CodeGenMixin):
            scripted |= any(isinstance(getattr(owner, name), torch.jit.ScriptModule) for name in names)
        elif names:
            managed_by_e3nn = []
            # E2Former's Wigner-6j product replaces the kernel generated by its
            # superclass and e3nn records the same module name twice.
            for name in dict.fromkeys(names):
                graph = getattr(owner, name)
                if (isinstance(graph, torch.fx.GraphModule) and not graph._parameters
                        and not graph._modules
                        and all(n.target in graph._buffers for n in graph.graph.nodes if n.op == "get_attr")):
                    lowered = _split_linear_partitions(owner, name, graph)
                    plan = multioutput_plan(owner, lowered, single=True) if lowered is not graph else None
                    # Scripting normalizes tensordot arguments in place. Carry only
                    # a trusted constructor stamp across that transformation.
                    stamp = vars(owner).get("_shared_program") if name == "_compiled_main_left_right" else None
                    trusted = stamp is not None and stamp == _shared_signature(owner, graph, rebuilding=True)
                    kernel = _GeneratedKernel(lowered, multioutput=plan)
                    if trusted:
                        owner._shared_program = _shared_signature(owner, kernel._fx)
                    if lowered is not graph:
                        kernel._partitioned_linear = True
                    setattr(owner, name, kernel)
                else:
                    if isinstance(graph, torch.fx.GraphModule):
                        setattr(owner, name, jit.compile(graph, recurse=False))
                    managed_by_e3nn.append(name)
                    scripted = True
            # e3nn's serializer handles stock ScriptModules and FX GraphModules.
            # Our wrapper serializes its own graph and keeps the original storage keys.
            owner.__codegen__ = managed_by_e3nn
        if type(owner) is o3.SphericalHarmonics and owner.sph_func is _spherical_harmonics:
            owner.sph_func = _dispatch_spherical_harmonics
    model._scripted_force_kernels = scripted
    return model
