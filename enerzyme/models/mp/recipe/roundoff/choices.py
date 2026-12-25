"""Separate registered, discrete graph decisions from continuous arithmetic.

Only integer labels from a pure assignment operation are eligible. Any
other use, including a detached cluster center, leaves the opaque operator
in the trace. The ordinary unsupported-operator check then rejects it.
"""

import operator

import torch


# Each value is the index of a discrete output in the operator's tuple.
_LABELS = {"enerzyme::fit_fragments": 0}
SCOPE = ("Use the measured integer labels at this pose. Reevaluate continuous geometry "
         "and its derivatives. No guarantee for the assignment algorithm or a label change.")


def projections(graph):
    """Locate live integer outputs only after dead projections have gone."""
    choices = []
    for n in graph.nodes:
        if n.op != "call_function" or not isinstance(n.target, torch._ops.OpOverload):
            continue
        schema = n.target._schema
        index = _LABELS.get(schema.name)
        if index is None or schema.is_mutable or schema.overload_name or len(n.users) != 1:
            continue
        u = next(iter(n.users))
        if (u.target is operator.getitem and u.args == (n, index)
                and getattr(u.meta.get("val"), "dtype", None) == torch.int64):
            choices.append(u)
    return choices


def _key(node):
    return node.name + "_labels"


def describe(nodes):
    return {_key(n): str(n.args[0].target) for n in nodes}


def _replace(graph, node, source):
    # Labels may be updated in-place later. Each consumer group must
    # receive its own value, never an alias of the saved tensor.
    with graph.inserting_before(node):
        replacement = graph.call_function(torch.ops.aten.clone.default, (source,))
    replacement.meta = node.meta.copy()
    node.replace_all_uses_with(replacement)


def parameterize(graph, low, mapping):
    """Add one input per discrete choice and expose it on the original replay."""
    nodes = projections(graph)
    if not nodes:
        return (), {}
    names = describe(nodes)
    inverse = {target: source for source, target in mapping.items()}
    start = next(n for n in graph.nodes if n.op != "placeholder")
    labels = []
    for node in nodes:
        original = inverse[node]
        with low.inserting_after(original):
            labels.append(low.call_function(torch.ops.aten.clone.default, (original,)))
        with graph.inserting_before(start):
            arg = graph.placeholder(_key(node))
        arg.meta = node.meta.copy()
        _replace(graph, node, arg)
    graph.eliminate_dead_code()
    return tuple(labels), names


def fix_choices(module, x):
    """Bind a single CPU branch for both Arb and the pointwise FP64 control."""
    from .....certification.inputs import tensor_digest

    graph = module.graph
    nodes = projections(graph)
    if not nodes:
        return
    recorded = {}

    class Record(torch.fx.Interpreter):
        def run_node(self, n):
            value = super().run_node(n)
            if n in nodes:
                recorded[n] = value.detach().clone()
            return value

    Record(module).run(x)
    names = describe(nodes)
    for node in nodes:
        name = _key(node)
        module.register_buffer(name, recorded[node], persistent=False)
        with graph.inserting_before(node):
            source = graph.get_attr(name)
        source.meta = node.meta.copy()
        _replace(graph, node, source)
    graph.eliminate_dead_code()
    module.recompile()
    module.meta["fixed_choices"] = dict(
        sites=names, labels_sha256=tensor_digest((_key(n), recorded[n]) for n in nodes))
