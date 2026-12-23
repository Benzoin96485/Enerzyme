"""Relate comparisons to their consumers, extrema and normalized dot products."""

import math
import operator

import numpy as np
import torch

from .arithmetic import definite


def _real(node):
    return (isinstance(node, torch.fx.Node)
            and getattr(node.meta.get("val"), "dtype", None) in (torch.float32, torch.float64))


def _predicate(node, mutated):
    aten = torch.ops.aten
    comparisons = (aten.eq.Scalar, aten.ne.Scalar, aten.lt.Scalar, aten.le.Scalar, aten.gt.Scalar, aten.ge.Scalar)
    return (isinstance(node, torch.fx.Node) and node.target in comparisons and not node.kwargs
            and _real(node.args[0]) and node.args[0] not in mutated
            and type(node.args[1]) in (int, float) and math.isfinite(node.args[1]))


def reduced_comparisons(nodes, mutated):
    """Find scalar predicates observable only through monotone Boolean reductions."""
    aten = torch.ops.aten

    def reduction(user, node):
        op = user.target
        return (isinstance(op, torch._ops.OpOverload) and op.overloadpacket in (aten.all, aten.any)
                and not op._schema.is_mutable and user.args[0] is node and user.all_input_nodes == [node])

    return {n for n in nodes if _predicate(n, mutated) and n.users and n not in mutated
            and all(reduction(u, n) for u in n.users)}


def mask_limits(op, x, threshold):
    """Return the certain and possible true entries of a real comparison."""
    opposite = {"lt": "ge", "le": "gt", "gt": "le", "ge": "lt"}

    def limits(t):
        if not t.is_finite():
            raise ValueError("Unproved finiteness in an interval guard.")
        if op == "eq":
            return t == threshold, t.overlaps(threshold)
        if op == "ne":
            return not t.overlaps(threshold), not (t == threshold)
        return getattr(operator, op)(t, threshold), not getattr(operator, opposite[op])(t, threshold)

    return tuple(np.asarray(t, dtype=bool) for t in np.frompyfunc(limits, 1, 2)(x))


def reduced_mask(op, x, threshold, users):
    """Use a representative mask only if both extrema give the same result at every use."""
    lower, upper = mask_limits(op, x, threshold)
    if np.array_equal(lower, upper):
        return lower, False
    for user in users:
        a, b = (user.target(torch.from_numpy(mask), *user.args[1:], **user.kwargs) for mask in (lower, upper))
        if not torch.equal(a, b):
            raise ValueError("Undecided reduced interval guard.")
    return lower, True


def selection_comparisons(nodes, mutated):
    """Find private masks used only to select between already computed real values."""
    aten = torch.ops.aten

    def selects(mask):
        return mask.users and all(
            u.target == aten.where.self and not u.kwargs and u.args[0] is mask and u not in mutated
            and _real(u) and all(_real(v) for v in u.args[1:]) for u in mask.users)

    result = set()
    for n in nodes:
        if _predicate(n, mutated) and n not in mutated and selects(n):
            result.add(n)
        # The backward of clamp intersects two comparisons in place.
        # The written operand must be fresh, with no aliases or other reads.
        if n.target == aten.logical_and_.default and not n.kwargs and selects(n):
            a, b = n.args
            if (a is not b and _predicate(a, mutated) and _predicate(b, mutated) and b not in mutated
                    and list(a.users) == list(b.users) == [n]):
                result.update((a, b))
    return result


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
    for value, source in ((operand, peak), (peak, operand)):
        reduction = value
        if value.target == aten.view.default:
            reduction = _origin(value.args[0], mutated)
        if (reduction is not None and reduction.target == aten.amax.default and reduction.args[0] is source
                and torch.is_tensor(source.meta.get("val")) and torch.is_tensor(value.meta.get("val"))):
            # Restoring the reduced axes as singleton dimensions is the
            # only reshape which preserves every comparison by broadcast.
            shape = list(source.meta["val"].shape)
            axes = reduction.args[1] if len(reduction.args) > 1 else ()
            for axis in axes or range(len(shape)):
                shape[axis] = 1
            if list(value.meta["val"].shape) == shape:
                return reduction, 1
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
    if peak.target == torch.ops.aten.scatter_reduce.two:
        return winner_masks(*args[:4], **kwargs)
    values = args[0]
    axes = args[1] if len(args) > 1 else ()
    axes = {i % values.ndim for i in axes} if axes and values.ndim else set(range(values.ndim))
    order = sorted(range(values.ndim), key=lambda i: i in axes)
    width = int(np.prod([values.shape[i] for i in axes]))
    rows = values.transpose(order).reshape(-1, width)
    masks = np.empty(rows.shape, dtype=bool)
    for i, row in enumerate(rows):
        _, winners = _winners(row)
        if winners is None:
            return None
        masks[i] = winners
    result = masks.reshape(tuple(values.shape[i] for i in order))
    return None, result.transpose(np.argsort(order))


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
