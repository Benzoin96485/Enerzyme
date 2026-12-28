"""Measured implementations of typed vector transport and edge inner products."""

from copy import deepcopy
from dataclasses import replace

from torch import fx

from ..equivariant.body_order import rejection_inner
from ..equivariant.product_sum import decline_product
from ..nn.guards import can_inline
from ..ops import gated_vector, md_rejection
from .lower import _Transport, _transport_sum
from .rules import matches


TRANSPORT = "cuda_transport_sum"
REJECTION = "cuda_rejection_inner"


def _transport(vector, axis, a, b, i, j, n, *, budget, layer=None):
    if layer is not None and (type(layer) is not _Transport or not can_inline(layer)):
        decline_product()
    value = gated_vector.try_gated_vector_sum(vector, axis, a, b, i, j, n, budget=budget)
    if value is None:
        decline_product()
    return value


def _inner(left, right, direction, *, budget):
    value = md_rejection.try_rejection_inner(left, right, direction, budget=budget)
    if value is None:
        decline_product()
    return value


def _transport_program(program):
    # Apply only these edits, even if the static plan also packs unrelated
    # projections. Rematch after each replacement to respect shared consumers.
    while True:
        edit = next((edit for rule, edit in matches(program, True, algebra=True)
                     if rule.name in ("transport_sum", "scaled_transport_sum")
                     and gated_vector.supports_transport(*program.ports[edit.replacement.inputs[0]].shape)), None)
        if edit is None:
            return program
        program = edit.apply(program)


def _rewrite(node, rule, budget):
    shape = node.meta.get("vector_shape")
    if not shape:
        return False
    if rule == REJECTION:
        if node.target is not rejection_inner or not md_rejection.supports_rejection(*shape):
            return False
        node.target = _inner
        node.kwargs = dict(budget=budget)
    else:
        if node.target not in (_transport_sum, "__call__") or not gated_vector.supports_transport(*shape):
            return False
        # A standalone recipe borrows its original transport module. A
        # bound interaction uses the functional form and owns no such layer.
        options = dict(budget=budget)
        if node.op == "call_method":
            options["layer"], *args = node.args
            node.op = "call_function"
        else:
            args = node.args
        node.target = _transport
        node.kwargs = options
        vector, axis, a, b, i, j, n = args
        # The same head partition can remain two strided views. Neither
        # gate may change shape for any other consumer of its flattened value.
        if a.meta.get("head_slice") and a.meta["head_slice"] == b.meta.get("head_slice"):
            node.args = (vector, axis, a.args[0], b.args[0], i, j, n)
            for gate in {a, b}:
                if not gate.users:
                    node.graph.erase_node(gate)
        else:
            node.args = tuple(args)
    node.meta["is_wrapped"] = True
    return True


def _choice(base, rule, budget):
    code, sites = [], []
    for index, block in enumerate(base.blocks):
        if not any("vector_shape" in n.meta for n in block.fn.graph.nodes):
            code.append(block)
            continue
        graph = deepcopy(block.fn.graph)
        active = [n for n in list(graph.nodes) if _rewrite(n, rule, budget)]
        sites.extend(f"block{index}.{n.name}:{rule}" for n in active)
        code.append(replace(block, fn=fx.GraphModule(block.fn, graph)) if active else block)
    if sites:
        # Force-loss pullbacks have independent storage and rounding costs.
        return base.rewrite(code, rule, sites, version="v2", edge_kernel=True)


def vector_choices(reference, compile_one, budget, *, transport, rejection):
    """Measure the joint path separately, retaining isolated controls."""
    carried = inner = None
    if transport:
        programs = {name: _transport_program(p) for name, p in reference.blocks.items()}
        carried = _choice(compile_one(replace(reference, blocks=programs)), TRANSPORT, budget)
    if rejection:
        inner = _choice(compile_one(reference), REJECTION, budget)
    if inner is not None and carried is not None:
        joint = _choice(carried, REJECTION, budget)
        if joint is not None:
            yield joint
    if carried is not None:
        yield carried
    if inner is not None:
        yield inner
