"""Group private weighted harmonic lifts by receiver before the outer product."""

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


def _rewrite(node, budget):
    if node.op != "call_function" or node.target is not scatter_sum or len(node.args) != 3 or node.kwargs:
        return False
    lift, receiver, count = node.args
    if not isinstance(lift, fx.Node) or len(lift.users) != 1 or lift.kwargs:
        return False
    if lift.meta.get("weighted_channels") and lift.op == "call_method" and lift.target == "__call__":
        layer, basis, weights = lift.args
        options = dict(layer=layer)
    elif lift.op == "call_function" and lift.target is _modulate:
        weights, features, basis, lmax = lift.args
        options = dict(features=features, lmax=lmax)
    else:
        return False
    node.target = _moments
    node.args = (basis, weights, receiver, count, budget)
    node.kwargs = options
    node.meta["is_wrapped"] = True
    node.graph.erase_node(lift)
    return True


def moment_choice(base, budget):
    """Apply the same rewrite to a reference or a compatible product schedule."""
    code, sites = [], []
    receiver_only = True
    for i, block in enumerate(base.blocks):
        fn = block.fn
        if not any(n.target is _modulate or n.meta.get("weighted_channels") for n in fn.graph.nodes):
            code.append(block)
            continue
        graph = deepcopy(fn.graph)
        active = []
        for node in list(graph.nodes):
            if _rewrite(node, budget):
                index = node.args[2]
                receiver_only &= index.op == "placeholder" and index.target == "i"
                active.append(node.name)
        sites.extend(f"block{i}.{name}:receiver_moments_bmm" for name in active)
        code.append(replace(block, fn=fx.GraphModule(fn, graph)) if active else block)
    if sites:
        key = dict(graph_id=sha256((base.key["graph_id"] + "/receiver_moments_bmm/v2").encode()).hexdigest(),
                   operations=[*base.key["operations"], "receiver_moments_bmm"],
                   sites=[*base.key["sites"], *sites])
        # Sender and triplet layouts do not share the receiver width.
        # A composition also needs a row-local product on every block.
        transferable = receiver_only and (not base.key["operations"] or base.edge_kernel)
        return replace(base, blocks=tuple(code), key=key, atomic_products=True,
                       node_local=False, edge_kernel=transferable)
