"""Directional enclosures for a saved-operand coordinate VJP.

For each row of live adjoints keep a matrix Q enclosing a (possibly
singular) PSD matrix with (u.T @ delta)**2 <= u.T @ Q @ u for all u.
Both the rounded and ideal deviations from the same dyadic centre obey
this inequality. This is a worst-case support function, without any
probability or independence assumption. See the certification guide.
"""

from collections import OrderedDict, deque
from dataclasses import dataclass
from math import prod

from flint import arb, arb_mat
import numpy as np

from .arithmetic import array
from .norms import Slot


@dataclass(eq=False, slots=True)
class _Row:
    start: int
    size: int
    gram: arb_mat | None


def _append(maps, size, out, slot, coefficient):
    if not isinstance(slot, Slot):
        # Inactive operands have already contributed to the local budget.
        return
    origin = slot.row
    if origin.gram is None or coefficient == 0:
        return
    a = maps.get(origin)
    if a is None:
        a = maps[origin] = arb_mat(size, origin.size)
    i = slot.index - origin.start
    # Combine repeated occurrences before squaring, e.g. a gathered
    # adjoint used more than once in the same dot product.
    a[out, i] = a[out, i] + coefficient


def _dense(shape, x, coefficient, side):
    """Yield output rows of a batched product without expanding the Jacobian."""
    # The innermost dimension of these views is the contraction axis.
    if side == "left":
        x = x.swapaxes(-2, -1)[..., None, :, :]
        coefficient = coefficient[..., :, None, :]
    else:
        x = x[..., :, None, :]
        coefficient = coefficient.swapaxes(-2, -1)[..., None, :, :]
    terms = shape + (x.shape[-1],)
    a, b = (np.broadcast_to(t, terms) for t in (x, coefficient))
    for row in np.ndindex(shape[:-1]):
        yield a[row], b[row]


def _source_rows(shape, x, coefficient, targets):
    """Group pointwise, reduction and scatter inputs by destination row."""
    rows = prod(shape[:-1])
    size = shape[-1] if shape else 1
    if isinstance(targets, str):
        for a, b in _dense(shape, x, coefficient, targets):
            yield ((i//a.shape[-1], v, c) for i, (v, c) in enumerate(zip(a.flat, b.flat, strict=True)))
    elif targets is None:
        src = np.broadcast_to(x, shape).reshape(rows, size)
        scale = np.broadcast_to(array(coefficient), shape).reshape(rows, size)
        for a, b in zip(src, scale, strict=True):
            yield ((i, v, c) for i, (v, c) in enumerate(zip(a, b, strict=True)))
    else:
        dest, src, weight = np.broadcast_arrays(targets, x, array(coefficient))
        indices = dest.ravel()
        order = np.argsort(indices, kind="stable")
        offsets = np.searchsorted(indices, np.arange(rows+1)*size, sorter=order)
        for first, last in zip(offsets[:-1], offsets[1:], strict=True):
            yield ((int(indices[k]) % size, src.flat[k], weight.flat[k]) for k in order[first:last])


def _separate_dots(sources):
    """Do adjacent projected rows draw from disjoint input blocks?"""
    if len(sources) != 1:
        return False
    slots, _, side = sources[0]
    if not isinstance(side, str) or side != "right":
        return False
    # A fixed right multiplier contracts each row of the left operand.
    # After a transpose those rows can still be channels of the same
    # block. Inspect the actual provenance, independent of memory layout.
    for matrix in slots.reshape(-1, *slots.shape[-2:]):
        previous = set()
        for row in matrix:
            origins = {s.row for s in row if isinstance(s, Slot)}
            if not previous.isdisjoint(origins):
                return False
            previous = origins
    return True


def _blocks(shape, width, sources, *, whole_axes=False):
    """Stream contiguous output groups, including split channel dimensions.

    A transpose can leave a magnetic component or a singleton on the
    last axis. The saved-operand transfer fills blocks across trailing
    axes. In the joint pass, a singleton added to broadcast a gate
    leaves the channel partition unchanged. Scalar projections with
    distinct input blocks already consume the channels of each row.
    Fold their row axis only if it fits intact, as for any further axis.
    Both preserve the leading axis of a matrix or higher-rank tensor.
    """
    inner = shape[-1] if shape else 1
    span = inner
    for extent in reversed(shape[1:-1]):
        if span >= width:
            break
        if whole_axes and span * extent > width and (span > 1 or _separate_dots(sources)):
            break
        span *= extent
    rows = [_source_rows(shape, *spec) for spec in sources]
    for base in range(0, prod(shape), span):
        pending = {}
        start = 0
        for offset in range(0, span, inner):
            for it in rows:
                for i, v, c in next(it):
                    j = offset + i
                    first = j - j % width
                    if first not in pending:
                        pending[first] = {}
                    _append(pending[first], min(width, span-first), j-first, v, c)
            # Destinations in a scatter can arrive out of order within
            # one original row. No future row can touch a complete block.
            end = offset + inner
            while start < end and (start+width <= end or end == span):
                yield slice(base+start, base+min(span, start+width)), pending.pop(start, {})
                start += width


def _recenter(gram):
    """Reset interval wrapping while preserving a directional majorant.

    For entry errors |E_ij| <= r_ij use 2 |x_i x_j| <= x_i^2 + x_j^2.
    Both row and column radii matter, since the stored matrix need
    not be exactly symmetric even though the ideal product is.
    """
    n = gram.nrows()
    centre = gram.mid()
    error = gram - centre
    box = arb_mat(n, 1, [arb(0, 1)]*n)
    rows = (error*box).entries()
    cols = (error.transpose()*box).entries()
    for i, (u, v) in enumerate(zip(rows, cols, strict=True)):
        centre[i, i] = (centre[i, i] + (u.abs_upper() + v.abs_upper())/2).upper()
    return centre


def _combine(local, maps):
    """Cauchy bound for sums of signed linear images and an axis-aligned box.

    For terms with Gram matrices H_i and any positive p_i, the matrix
    sum(p_i) * sum(H_i / p_i) suffices. Choose p_i near sqrt(trace(H_i)).
    A component radius d contributes d to the diagonal and d to the price.
    Form one output block at a time to limit live matrix storage.
    """
    gram = arb_mat(len(local), len(local))
    cost = sum(local, arb(0)).upper()
    for i, d in enumerate(local):
        gram[i, i] = d
    for row, a in maps.items():
        image = a * row.gram * a.transpose()
        trace = image.trace().abs_upper()
        if trace.is_zero():
            continue  # Zero trace of a PSD matrix implies a zero image.
        price = trace.sqrt().upper()
        cost += price
        gram = gram + image / price
    return (gram * cost if not cost.is_zero() else None), cost


class _Branches:
    """Eliminate recent common sources before taking absolute values.

    Retain a bounded window of affine equations, independent of the tape.
    Eviction and search limits affect tightness only. Every unexpanded
    branch is included with its original directional enclosure.
    """

    def __init__(self):
        self.history = OrderedDict()
        self.cells = 0
        self.joins = self.selected = 0

    def add(self, row, terms, maps):
        if not maps or row.gram is None:
            return
        cells = row.size**2 + sum(x.size*(row.size+x.size) for x in maps)
        self.cells += cells
        self.history[row] = (terms, maps, cells)
        while self.cells > 2_000_000 or len(self.history) > 16384:
            self.cells -= self.history.popitem(last=False)[1][-1]

    def _paths(self, maps):
        if not 2 <= len(maps) <= 16:
            return ()
        # Breadth first search for a shared predecessor of distinct
        # inputs. A path contains descendants, excluding the common row.
        queue = deque(maps)
        seen = {x: (x, ()) for x in maps}
        paths = set()
        while queue and len(seen) < 80:
            x = queue.popleft()
            root, path = seen[x]
            if x not in self.history or len(path) >= 10:
                continue
            parents = self.history[x][1]
            if len(parents) > 8:
                continue
            for y in parents:
                if y not in seen:
                    seen[y] = (root, (*path, x))
                    queue.append(y)
                elif seen[y][0] is not root:
                    paths.update((*path, x))
                    paths.update(seen[y][1])
        return sorted(paths, key=lambda x: -x.start)

    def compose(self, terms, maps):
        paths = self._paths(maps)
        if not paths:
            return None
        terms, maps = terms.copy(), maps.copy()
        for x in paths:
            # Each equation is valid about the same centre used by all
            # consumers. Accumulate the signed paths first, then charge
            # the fresh errors (including recentreing) exactly once.
            local, parents, _ = self.history[x]
            a = maps.pop(x)
            box = arb_mat(len(local), 1, [arb(0, d) for d in local])
            for i, v in enumerate((a*box).entries()):
                terms[i] = (terms[i] + v.abs_upper()).upper()
            for y, b in parents.items():
                u = a*b
                maps[y] = maps[y] + u if y in maps else u
        self.joins += 1
        return _combine(terms, maps)


class Ellipsoids:
    """Propagate short channel blocks. Distinct rows may be arbitrarily correlated."""

    def __init__(self, width, *, whole_axes=False):
        self.width = width
        self.whole_axes = whole_axes
        self.rows = self.maps = self.tightened = self.resets = 0
        self.recentered = 0
        self.branches = _Branches()

    def stats(self):
        return dict(block_size=self.width, partition="whole_axes" if self.whole_axes else "contiguous",
                    rows=self.rows, maps=self.maps,
                    tightened=self.tightened, resets=self.resets, recentered=self.recentered,
                    joins=self.branches.joins, selected=self.branches.selected)

    def refine(self, slots, local, nominal, sources):
        if not slots.size:
            return
        shape = slots.shape
        local, nominal = array(local).reshape(shape), array(nominal).reshape(shape)
        for section, maps in _blocks(shape, self.width, sources, whole_axes=self.whole_axes):
            self.rows += 1
            self.maps += len(maps)
            terms = [(x.abs_upper()+y.rad()).upper()
                     for x, y in zip(local.flat[section], nominal.flat[section], strict=True)]
            gram, cost = _combine(terms, maps)
            values = slots.flat[section]
            joined = self.branches.compose(terms, maps)
            if joined and joined[1] < cost:
                gram, cost = joined
                self.branches.selected += 1
            if gram is not None:
                gram = self._intersect(values, gram, cost)
            else:
                for v in values:
                    if not v.ball.rad().is_zero():
                        v.ball = v.ball.intersection(v.centre)
                        self.tightened += 1
            if gram is not None and len(values) >= 2:
                gram = _recenter(gram)
                self.recentered += 1
            row = _Row(values[0].index, len(values), gram)
            self.branches.add(row, terms, maps)
            for v in values:
                v.row = row

    def _intersect(self, values, gram, cost):
        box = []
        for i, v in enumerate(values):
            r = gram[i, i].abs_upper().sqrt().upper()
            if r < v.ball.rad():
                v.ball = v.ball.intersection(v.centre + arb(0, r))
                self.tightened += 1
            box.append((v.ball-v.centre).abs_upper())
        # A box is sometimes sharper after the scalar and Euclidean checks.
        # A new ellipsoid from this box remains valid across all later uses.
        if sum(box, arb(0)).upper() < cost:
            self.resets += 1
            return _combine(box, {})[0]
        return gram
