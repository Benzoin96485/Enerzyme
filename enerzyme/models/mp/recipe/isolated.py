"""Partially evaluate message blocks on an empty neighborhood."""

from dataclasses import replace

from torch import nn

from .lower import lower


class IsolatedShift(nn.Module):
    """Evaluate one shared residual row using the live interaction weights."""

    def __init__(self, fn, shapes):
        super().__init__()
        self.fn = fn
        self.shapes = shapes

    def forward(self, owner, reference):
        extra = tuple(reference.new_zeros((1, *shape)) for shape in self.shapes)
        row = reference.new_zeros((1, reference.shape[1]))
        shift, = self.fn(owner, row, extra)
        return reference + shift


class IsolatedNodes(nn.Module):
    """A node-only view of one block, with zero inputs for empty sums."""

    def __init__(self, fn, shapes):
        super().__init__()
        self.fn = fn
        self.shapes = shapes

    def forward(self, owner, reference, aux):
        empty = tuple(reference.new_zeros((reference.shape[0], *shape)) for shape in self.shapes)
        return self.fn(owner, reference, aux + empty)


def _node_graph(program, owner, ops, extra, returns):
    # Borrow the owner even for activations so hooks and loaded weights
    # are shared. Fall back when a rewrite removed one of those modules.
    view = replace(program, ops=ops[::-1], returns=returns)
    fn = lower(view, extra, False, borrowed=True)
    for node in list(fn.graph.nodes):
        if node.op == "call_function" and node.target is getattr and not hasattr(owner, node.args[1]):
            return None
        if node.op == "placeholder" and node.target not in ("owner", "x", "extra"):
            if node.users:
                return None
            fn.graph.erase_node(node)
    fn.recompile()
    return fn


def isolated_nodes(program, state, owner):
    """Slice the live node updates, dropping edge states and their producers.

    Empty sums are disconnected zeros. Keep every live node operation,
    including maps of zero tensors, to preserve gradient participation.
    """
    if any(port.domain not in ("node", "edge") for port in state.values()):
        return None
    nodes = [key for key, port in state.items() if port.domain == "node"]
    returns = tuple(value for key, value in zip(state, program.returns, strict=True) if key in nodes)
    live, empty, ops = set(returns), [], []
    local = {
        "linear", "linear_no_bias", "silu", "add", "sub", "concat", "mul", "dot", "split",
        "scale", "divide", "ones_like", "normalize_moment", "tensor_rms", "coupled_rms",
    }
    for op in reversed(program.ops):
        if live.isdisjoint(op.outputs):
            continue
        live.difference_update(op.outputs)
        if op.kind in ("sum_receiver", "sum_sender"):
            empty.append(op.name)
            continue
        if op.kind == "edge_residual":
            op = replace(op, kind="scale", inputs=op.inputs[:1], literal=1.0)
        if op.kind not in local:
            return None
        ops.append(op)
        live.update(op.inputs)
    if not live.issubset(nodes):
        return None
    fn = _node_graph(program, owner, ops, nodes[1:] + empty, returns)
    if fn is not None:
        return IsolatedNodes(fn, tuple(program.ports[k].shape for k in empty))


def isolated_shift(program, state, owner):
    """Prove x' = x + constant, with all other states remaining zero.

    A sum over no edges has no gradient path to its producers. A product
    with that sum still has a *zero* gradient to its other operand. Keep
    those node maps in the one-row graph so optimizers see the distinction.
    """
    if any(port.domain != "node" for port in state.values()):
        return None
    empty = set(state) - {"x"}
    zero = set(empty)
    constant = set(empty)
    producers = {}
    for op in program.ops:
        if program.ports[op.name].domain != "node":
            continue
        if op.kind in ("sum_receiver", "sum_sender"):
            empty.add(op.name)
            zero.add(op.name)
            constant.add(op.name)
            continue
        for name in op.outputs:
            producers[name] = op
        if op.kind == "coupled_rms":
            zero.update(key for key, arg in zip(op.outputs, op.inputs, strict=True) if arg in zero)
        elif op.kind in ("mul", "dot"):
            if any(k in zero for k in op.inputs):
                zero.add(op.name)
        elif op.kind in ("linear_no_bias", "silu", "add", "sub", "concat", "scale", "repeat_channels"):
            if all(k in zero for k in op.inputs):
                zero.add(op.name)
            if op.kind in ("add", "sub", "concat", "scale") and all(k in empty for k in op.inputs):
                empty.add(op.name)
        elif op.kind != "linear":
            return None
        if all(k in constant for k in op.inputs):
            constant.update(op.outputs)
        constant.update(k for k in op.outputs if k in zero)

    result, *aux = program.returns
    residual = producers.get(result)
    if (not residual or residual.kind != "add" or "x" not in residual.inputs
            or not all(k in empty for k in aux)):
        return None
    shift = residual.inputs[1 - residual.inputs.index("x")]
    if shift not in constant:
        return None
    live, ops = {shift}, []
    for op in reversed(program.ops):
        if live.isdisjoint(op.outputs) or op.kind in ("sum_receiver", "sum_sender"):
            continue
        ops.append(op)
        live.difference_update(op.outputs)
        live.update(op.inputs)
    extra = sorted(live - {"x"})
    if not set(extra) <= empty:
        return None

    fn = _node_graph(program, owner, ops, extra, (shift,))
    if fn is not None:
        return IsolatedShift(fn, tuple(program.ports[k].shape for k in extra))
