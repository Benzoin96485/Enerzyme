"""Cartesian vector norms, angular correlations and neighbor-only sums."""

from dataclasses import dataclass, replace
import operator

import torch

from ..equivariant.body_order import rejection_inner
from ..nn.field_norm import VECNORM_TYPES, VecLayerNorm
from ..nonlocal_.pima import apply_multipoles
from ..ops import scatter_sum
from .ir import Port, _require


PLAIN = {"sum_other_receiver": 1, "rejection_inner": 3, "multipole_field": 2}
LITERAL = {"vector_norm": 1}


def infer(kind, args, opt, channels):
    a = args[0]
    if kind == "sum_other_receiver":
        _require(a.domain == "edge" and not a.edge_local, "sum_other_receiver requires global edge features")
        return [replace(a, domain="node")], None
    if kind == "rejection_inner":
        _require(
            a == args[1] and a.domain == "edge"
            and (a.irrep in ("1o", "polynomial:2") or a.irrep.startswith("polynomial_degree:"))
            and args[2] == replace(a, width=1),
            "rejection_inner needs matching polar edge vectors or polynomial degrees and one direction per edge",
        )
        return [Port("edge", "0e", a.width)], None
    if kind == "multipole_field":
        count = 4 if len(args) == 3 else 3
        _require(a == Port("node", "1o", a.width)
                 and args[-1] == Port("operator", f"multipole:{count}", 1),
                 "multipole_field requires node dipoles and a matching field_operator")
        if count == 4:
            _require(args[1] == Port("node", "0e", a.width), "multipole_field needs matching node charges")
        return args[:-1], None
    if kind == "vector_norm":
        _require(a.irrep in ("1o", "1e", "polynomial:2"),
                 "vector_norm needs three-component vectors or two polynomial degrees")
        _require(
            isinstance(opt, dict)
            and set(opt) == {"mode", "trainable"}
            and opt["mode"] in VECNORM_TYPES
            and type(opt["trainable"]) is bool,
            "vector_norm needs mode none, rms or max_min and boolean trainable",
        )
        if len(args) == 2:
            _require(a == Port("node", "1o", a.width) and args[1] == Port("node", "0e", a.width),
                     "paired vector_norm requires node dipoles and matching node charges")
        return args, dict(hidden_channels=a.width, norm_type=opt["mode"], trainable=opt["trainable"])
    raise AssertionError(kind)


def _field(dipoles, operator):
    return apply_multipoles(dipoles, *operator)


def _charged_field(dipoles, charges, operator):
    source = torch.cat((charges.unsqueeze(1), dipoles), dim=1)
    field = apply_multipoles(source, *operator)
    return field[:, 1:], field[:, 0]


def _normalize_moments(norm, dipoles, charges):
    return norm(dipoles), norm.normalize_field(charges.unsqueeze(1)).squeeze(1)


def _sum_other_receiver(message, receiver, sender, n, rows=None):
    # Filtering at the reduction lets the neighbor and edge embeddings
    # share the original RBF tensor. A self-only graph has no neighbors
    # and keeps the neighbor parameters' gradients absent.
    if rows is not None:
        return scatter_sum(message.index_select(0, rows), receiver.index_select(0, rows), n)
    keep = receiver != sender
    if torch.compiler.is_compiling() or not bool(keep.all()):
        message, receiver = message[keep], receiver[keep]
    return scatter_sum(message, receiver, n)


def emit(graph, module, op, inputs, i, j, n):
    if op.kind == "sum_other_receiver":
        return graph.call_function(_sum_other_receiver, (inputs[0], i, j, n, *inputs[1:]))
    if op.kind == "rejection_inner":
        direction = graph.call_method("squeeze", (inputs[2], -1))
        return graph.call_function(rejection_inner, (*inputs[:2], direction))
    if op.kind == "vector_norm":
        if len(inputs) == 1:
            return module(lambda: VecLayerNorm(**op.literal), *inputs)
        layer = module(lambda: VecLayerNorm(**op.literal), attribute=True)
        pair = graph.call_function(_normalize_moments, (layer, *inputs))
        return [graph.call_function(operator.getitem, (pair, k)) for k in range(2)]
    if op.kind == "multipole_field":
        if len(inputs) == 2:
            return graph.call_function(_field, tuple(inputs))
        pair = graph.call_function(_charged_field, tuple(inputs))
        return [graph.call_function(operator.getitem, (pair, k)) for k in range(2)]
    raise AssertionError(op.kind)


@dataclass(frozen=True)
class TerminalVector:
    """Parameter-free views of the last block, both reading its live modules."""

    prefix: torch.fx.GraphModule
    suffix: torch.fx.GraphModule
    fields: tuple[str, ...]
    inputs: tuple[str, ...]
    operations: tuple[str, ...]


def split_terminal_vector(program, state, scalar, vector, optimize, fuse_edges):
    """Keep the vector-only work out of the force-loss backward.

    AOTAutograd can send zero gradients to parameters of unused outputs of
    a single compiled graph. Cut at shared values, preserving the scalar
    path and passing only the live tensors needed to finish the vector.
    """
    from .fragments import INDEX
    from .lower import lower

    outputs = dict(zip(state, program.returns, strict=True))
    primary, auxiliary = outputs[scalar], outputs[vector]
    early, late = {primary}, {auxiliary}
    prefix, suffix = [], []
    # Only move pure operations with explicit inputs or known graph indices.
    movable = {
        "linear",
        "linear_no_bias",
        "vector_norm",
        "layer_norm",
        "silu",
        "dot",
        "mul",
        "add",
        "concat",
        "split",
        "split_widths",
        "sender",
        "receiver",
        "sum_receiver",
        "transport_sum",
        "scaled_transport_sum",
        "group_sparse_cg",
        "roll_channels",
        *INDEX,
    }
    for op in reversed(program.ops):
        if op.kind == "mps_phase":
            return None
        if early.intersection(op.outputs):
            prefix.append(op)
            early.update(op.inputs)
        elif late.intersection(op.outputs):
            if op.kind not in movable:
                return None
            suffix.append(op)
            late.difference_update(op.outputs)
            late.update(op.inputs)
            if op.kind in INDEX:
                late.add(INDEX[op.kind])
    if not suffix:
        return None
    boundary = tuple(sorted(late - {"direction"}))
    extra = tuple(k for k in state if k not in ("x", "v")) + program.fixed_inputs
    first = replace(program, ops=prefix[::-1], returns=(primary, *boundary))
    last = replace(program, ops=suffix[::-1], returns=(auxiliary,))
    before = lower(first, extra, optimize, fuse_edges=fuse_edges, borrowed=True)
    after = lower(last, boundary, False, borrowed=True)
    # Sender, receiver and unit directions are implicit operands. Forward
    # exactly those used by the terminal graph, including fused transport.
    placeholders = {node.target: node for node in before.graph.nodes if node.op == "placeholder"}
    output = next(node for node in before.graph.nodes if node.op == "output")
    extra_node = next(node for node in after.graph.nodes if node.op == "placeholder" and node.target == "extra")
    for node in list(after.graph.nodes):
        # The optional fragment count is a size hint. Outside the VJP the
        # suffix can infer it again and needs no new differentiable input.
        if node.op == "placeholder" and node.target not in ("owner", "extra", "n", "fragment_count"):
            if node.users:
                if node.target not in ("i", "j", "unit"):
                    return None
                with after.graph.inserting_after(extra_node):
                    read = after.graph.call_function(operator.getitem, (extra_node, len(boundary)))
                node.replace_all_uses_with(read)
                output.args = ((*output.args[0], placeholders[node.target]),)
                boundary += ("_" + node.target,)
            after.graph.erase_node(node)
    fields = tuple(f"_recipe_vector_{i}" for i in range(len(boundary)))
    before.recompile()
    after.recompile()
    return TerminalVector(before, after, fields, boundary, tuple(op.name for op in last.ops))
