"""Directional enclosures for a saved-operand coordinate VJP.

For each row of live adjoints keep a matrix Q enclosing a (possibly
singular) PSD matrix with (u.T @ delta)**2 <= u.T @ Q @ u for all u.
Both the rounded and ideal deviations from the same dyadic centre obey
this inequality. This is a worst-case support function, without any
probability or independence assumption. See the certification guide.
"""

from dataclasses import dataclass
from math import prod

from flint import arb, arb_mat
import numpy as np

from .roundoff_arithmetic import array
from .roundoff_norms import Slot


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


class Ellipsoids:
    """Propagate short channel blocks. Distinct rows may be arbitrarily correlated."""

    def __init__(self, width):
        self.width = width
        self.rows = self.maps = self.tightened = self.resets = 0

    def stats(self):
        return dict(block_size=self.width, rows=self.rows, maps=self.maps,
                    tightened=self.tightened, resets=self.resets)

    def refine(self, slots, local, nominal, sources):
        if not slots.size:
            return
        shape = slots.shape
        size = shape[-1] if shape else 1
        width = min(size, self.width)
        rows = [_source_rows(shape, *spec) for spec in sources]
        local, nominal = array(local).reshape(shape), array(nominal).reshape(shape)
        for start in range(0, slots.size, size):
            blocks = [{} for _ in range(0, size, width)]
            for it in rows:
                for i, v, c in next(it):
                    k, j = divmod(i, width)
                    _append(blocks[k], min(width, size-k*width), j, v, c)
            for k, maps in enumerate(blocks):
                self.rows += 1
                self.maps += len(maps)
                section = slice(start+k*width, start+min(size, (k+1)*width))
                terms = [(x.abs_upper()+y.rad()).upper()
                         for x, y in zip(local.flat[section], nominal.flat[section], strict=True)]
                gram, cost = _combine(terms, maps)
                values = slots.flat[section]
                if gram is not None:
                    gram = self._intersect(values, gram, cost)
                else:
                    for v in values:
                        if not v.ball.rad().is_zero():
                            v.ball = v.ball.intersection(v.centre)
                            self.tightened += 1
                row = _Row(values[0].index, len(values), gram)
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
