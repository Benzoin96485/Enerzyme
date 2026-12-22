"""Preserve identities across maxima, minima and normalized dot products."""

import operator

import numpy as np
import torch

from .roundoff_arithmetic import definite


def _origin(node, mutated):
    while isinstance(node, torch.fx.Node) and node not in mutated:
        if node.target != torch.ops.aten.detach.default:
            return node
        node = node.args[0]
    return None


def _comparison(node, mutated):
    """Match base == peak or source == gather(peak, same axis, same index)."""
    aten = torch.ops.aten
    if node.target != aten.eq.Tensor:
        return None
    operand, peak = (_origin(x, mutated) for x in node.args)
    if operand is None or peak is None:
        return None
    gather = peak if peak.target == aten.gather.default else None
    if gather is not None:
        peak = _origin(gather.args[0], mutated)
    elif peak.target == aten.max.default and peak.args[0] is operand:
        return peak, 1
    if peak is None or peak.target != aten.scatter_reduce.two or peak.args[4] != "amax":
        return None
    base, axis, index, source, _ = peak.args
    if any(t in mutated for t in (base, source, index)):
        return None
    if gather is None:
        return (peak, 0) if base is operand else None
    if gather.args[1] == axis and gather.args[2] is index and operand is source:
        return peak, 1
    return None


def maximum_comparisons(nodes, mutated):
    result = {}
    for node in nodes:
        match = _comparison(node, mutated)
        if match is not None:
            peak, side = match
            result.setdefault(peak, {})[node] = side
    return result


def empty_maximum(node, comparisons):
    """Allow a discarded -inf initializer and its own VJP equality checks."""
    aten = torch.ops.aten
    if node.target != aten.new_full.default or node.args[2] != -np.inf or not node.users:
        return False
    peaks = {u for u in node.users if u.target == aten.scatter_reduce.two and u.args[0] is node
             and u.args[4] == "amax" and not u.kwargs.get("include_self", True)}
    users = {u for peak in peaks for u, side in comparisons.get(peak, {}).items() if not side}
    return bool(peaks) and all(u in peaks or u in users for u in node.users)


def _winners(values):
    best = max(range(len(values)), key=lambda j: values[j].lower())
    peak = values[best]
    chosen = [j == best or v == peak for j, v in enumerate(values)]
    if any(not ok and not v < peak for ok, v in zip(chosen, values, strict=True)):
        return None, None
    return peak, chosen


def winner_masks(base, axis, index, source, *, include_self=True):
    """Return a proof for each equality, or decline the whole refinement.

    For a fixed receiver, identify a winner by its largest lower bound.
    Every competitor must be strictly smaller or provably equal. The
    winner's comparison with itself follows from its index, even if its
    interval has positive radius. Overlap with a *different* occurrence
    never proves equality.
    """
    if index.shape != source.shape or source.ndim != base.ndim:
        return None
    grid = list(np.indices(index.shape, sparse=True))
    grid[axis] = index
    groups = [[] for _ in range(base.size)]
    for i, dst in enumerate(np.arange(base.size).reshape(base.shape)[tuple(grid)].flat):
        groups[dst].append(i)
    own = np.zeros(base.shape, dtype=bool)
    selected = np.zeros(source.shape, dtype=bool)
    for dst, ids in enumerate(groups):
        if not ids:
            own.flat[dst] = True
            continue
        values = [source.flat[j] for j in ids]
        if include_self:
            values.append(base.flat[dst])
        peak, chosen = _winners(values)
        if chosen is None:
            return None
        if include_self:
            own.flat[dst] = chosen.pop()
        else:
            try:
                own.flat[dst] = definite(base.flat[dst], peak, operator.eq).item()
            except ValueError:
                return None
        selected.flat[ids] = chosen
    return own, selected


def maximum_masks(peak, args, kwargs):
    if peak.target != torch.ops.aten.max.default:
        return winner_masks(*args[:4], **kwargs)
    values = args[0]
    _, winners = _winners(values.reshape(-1))
    if winners is None:
        return None
    return None, np.asarray(winners, dtype=bool).reshape(values.shape)


def subtract_extremum(node, mutated):
    """Recognize x - x.min(dim, keepdim=True).values and the maximum variant."""
    aten = torch.ops.aten
    if node.target != aten.sub.Tensor or node.kwargs.get("alpha", 1) != 1:
        return None
    x, value = node.args
    if (not isinstance(value, torch.fx.Node) or value.target != operator.getitem
            or value.args[1] != 0 or value in mutated or x in mutated):
        return None
    op = value.args[0]
    if (op in mutated or op.target not in (aten.min.dim, aten.max.dim)
            or len(op.args) != 3 or op.args[0] is not x or not op.args[2]):
        return None
    return op.args[1], op.target == aten.max.dim


def cosine_guard(node, mutated):
    """Cauchy-Schwarz for a real dot product divided by two clamped norms."""
    aten = torch.ops.aten

    def matches(n, op):
        return isinstance(n, torch.fx.Node) and n not in mutated and n.target == op

    if (node.target not in (aten.le.Scalar, aten.ge.Scalar)
            or node.args[1] != (1 if node.target == aten.le.Scalar else -1)):
        return False
    ratio = node.args[0]
    if not matches(ratio, aten.div.Tensor):
        return False
    numerator, product = ratio.args
    if matches(numerator, aten.neg.default):
        numerator = numerator.args[0]
    if (not matches(numerator, aten.sum.dim_IntList) or not matches(product, aten.mul.Tensor)
            or len(numerator.args) != 2 or not matches(numerator.args[0], aten.mul.Tensor)):
        return False
    x, y = numerator.args[0].args
    if not all(isinstance(t, torch.fx.Node) and t not in mutated and torch.is_tensor(t.meta.get("val"))
               for t in (x, y)) or x.meta["val"].shape != y.meta["val"].shape:
        return False
    for t, norm in zip((x, y), product.args, strict=True):
        if (not matches(norm, aten.clamp_min.default) or type(norm.args[1]) not in (int, float)
                or not norm.args[1] > 0):
            return False
        length = norm.args[0]
        if (not matches(length, aten.linalg_vector_norm.default) or len(length.args) != 3
                or length.args[0] is not t or length.args[1] != 2
                or length.args[2] != numerator.args[1]):
            return False
    return True
