"""Empirical FP64 replay of a captured FP32 forward and coordinate VJP.

Keep the scalar operands of each original instruction. An ordinary module
conversion can change literals, branch choices and precomputed constants.
No tensor on this path carries an outward rounding guarantee.
"""

import math
import operator

import numpy as np
import torch
from torch.fx.node import map_aggregate


def _silu_backward(grad_output, self):
    """Record the dispatched operator on tracers that expand its composite fallback."""
    from torch.fx.experimental.proxy_tensor import disable_proxy_modes_tracing, track_tensor_tree

    op = torch.ops.aten.silu_backward.default
    with disable_proxy_modes_tracing() as mode:
        tracer = mode.tracer
        args = tuple(tracer.unwrap_proxy(t) for t in (grad_output, self))
        proxy = tracer.create_proxy("call_function", op, args, {}, name="silu_backward")
        output = op(grad_output, self)
        return track_tensor_tree(output, proxy, constant=None, tracer=tracer)


def capture_aten(fn, *args):
    """Capture the execution for the empirical and interval replays."""
    from torch.fx.experimental import proxy_tensor

    # Older make_fx (including PyTorch 2.8) expands SiLU backward into
    # sigmoid and separate arithmetic even when a native kernel ran.
    # The two have different rounding. Keep the operator at dispatch,
    # without recognizing or rewriting user-defined sigmoid expressions.
    rules = {}
    if not hasattr(proxy_tensor, "autograd_would_have_decomposed"):
        rules[torch.ops.aten.silu_backward.default] = _silu_backward
    return proxy_tensor.make_fx(fn, decomposition_table=rules, _error_on_data_dependent_ops=False)(*args)


def _replay_difference(replay, actual):
    """Report the first disagreement without relaxing the equality check."""
    for field, a, b in zip(("E", "Fa"), replay, actual, strict=True):
        if (a.shape, a.dtype, a.device) != (b.shape, b.dtype, b.device):
            return (f"{field} replay has {tuple(a.shape)}, {a.dtype} on {a.device}. "
                    f"Expected {tuple(b.shape)}, {b.dtype} on {b.device}.")
        if not torch.equal(a, b):
            gap = (a.detach().double() - b.detach().double()).abs().max().item()
            return f"{field} has a maximum absolute difference of {gap:.6g}."
    return None


STORED_OPERAND_RULE = "fx_tensor_attributes_v1"


def _stored_attribute(graph, node):
    """Resolve parameters and tables even when make_fx omits their metadata."""
    value = operator.attrgetter(node.target)(graph)
    if not torch.is_tensor(value):
        raise ValueError(f"Cannot promote attribute {node.target}.")
    # Guard and view recognizers also inspect shape and dtype via meta["val"].
    meta = node.meta.get("val")
    if meta is None:
        node.meta["val"] = value
    elif not torch.is_tensor(meta) or meta.dtype != value.dtype or meta.shape != value.shape:
        raise ValueError(f"Inconsistent metadata for attribute {node.target}.")
    return value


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
        t = _stored_attribute(graph, n) if n.op == "get_attr" else None
        fmt = _node_format(n)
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
            elif (n.op == "get_attr" and not graph.meta.get("mixed_policy") and fmt == torch.float64
                  and not t.requires_grad and n.users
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
