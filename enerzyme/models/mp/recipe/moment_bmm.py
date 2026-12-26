"""Lower weighted harmonic lifts either per row or grouped by receiver."""

from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256

from torch import fx

from ..equivariant.e3nn.channel_product import WeightedSphericalChannels
from ..equivariant.product_sum import decline_product
from ..nn.guards import can_inline
from ..ops._receiver_moments import receiver_moments
from ..ops._weighted_lift import channel_lift, weighted_lift
from ..ops.scatter import scatter_sum
from .ladder import _modulate


_TABLES = ContextVar("receiver_moment_tables", default=None)


@contextmanager
def moment_tables():
    """Share padding and harmonic rows only inside the current forward."""
    token = _TABLES.set({})
    try:
        yield
    finally:
        _TABLES.reset(token)


def _moments(basis, weights, receiver, count, budget, *, layer=None, features=None, lmax=None):
    if layer is not None:
        if type(layer) is not WeightedSphericalChannels or not can_inline(layer):
            decline_product()
        widths = tuple(s.stop - s.start for s in layer.component_slices)
        channels, individual = layer.mul, layer.weight_individual_irreps
    else:
        widths = tuple(range(1, 2 * lmax + 2, 2))
        channels, individual = features.shape[-1], True
    result = receiver_moments(basis, weights, receiver, count, widths, channels,
                              individual=individual, features=features, budget=budget,
                              cache=_TABLES.get(), rule="recipe_contractions")
    if result is None:
        decline_product()
    return result


def _lift(basis, weights, budget, *, layer=None, features=None, lmax=None):
    if layer is not None:
        if type(layer) is not WeightedSphericalChannels or not can_inline(layer):
            decline_product()
        result = channel_lift(layer, basis, weights, budget=budget)
    else:
        widths = tuple(range(1, 2 * lmax + 2, 2))
        result = weighted_lift(basis, weights, widths, features.shape[-1], features=features, budget=budget)
    if result is None:
        decline_product()
    return result


def _rewrite(node, budget, per_row):
    if per_row:
        if not node.meta.get("lift_domain"):
            return False
        lift = node
    else:
        if node.op != "call_function" or node.target is not scatter_sum or len(node.args) != 3 or node.kwargs:
            return False
        lift, receiver, count = node.args
        if not isinstance(lift, fx.Node) or len(lift.users) != 1:
            return False
    if lift.kwargs:
        return False
    if lift.meta.get("weighted_channels") and lift.op == "call_method" and lift.target == "__call__":
        layer, basis, weights = lift.args
        options = dict(layer=layer)
    elif lift.op == "call_function" and lift.target is _modulate:
        weights, features, basis, lmax = lift.args
        options = dict(features=features, lmax=lmax)
    else:
        return False
    node.op = "call_function"
    node.target = _lift if per_row else _moments
    node.args = (basis, weights, budget) if per_row else (basis, weights, receiver, count, budget)
    node.kwargs = options
    node.meta["is_wrapped"] = True
    if not per_row:
        node.graph.erase_node(lift)
    return True


def moment_choice(base, budget, *, per_row=False):
    """Apply the same rewrite to a reference or a compatible product schedule."""
    code, sites = [], []
    rule, version = ("weighted_lift", "v1") if per_row else ("receiver_moments_bmm", "v2")
    edge_only = True
    for i, block in enumerate(base.blocks):
        fn = block.fn
        if not any(n.target is _modulate or n.meta.get("weighted_channels") for n in fn.graph.nodes):
            code.append(block)
            continue
        graph = deepcopy(fn.graph)
        active = []
        for node in list(graph.nodes):
            if _rewrite(node, budget, per_row):
                if per_row:
                    edge_only &= node.meta["lift_domain"] == "edge"
                else:
                    index = node.args[2]
                    edge_only &= index.op == "placeholder" and index.target == "i"
                active.append(node.name)
        sites.extend(f"block{i}.{name}:{rule}" for name in active)
        code.append(replace(block, fn=fx.GraphModule(fn, graph)) if active else block)
    if sites:
        key = dict(graph_id=sha256((base.key["graph_id"] + f"/{rule}/{version}").encode()).hexdigest(),
                   operations=[*base.key["operations"], rule],
                   sites=[*base.key["sites"], *sites])
        # Sender and triplet layouts do not share the receiver width.
        # A composition also needs a row-local product on every block.
        transferable = edge_only and (not base.key["operations"] or base.edge_kernel)
        return replace(base, blocks=tuple(code), key=key, atomic_products=True,
                       node_local=False, edge_kernel=transferable)
