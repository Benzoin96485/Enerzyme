"""Directional rounding enclosures through a forward pass and its executed VJP.

Both ideal and rounded values share the same binary expansion point at
each primitive. Propagate their individual deviations in short ellipsoids.
Pull back their difference with signs through the same linear maps. This
pass needs neither saved numerical operands nor observed adjoint caps.
"""

from math import prod

from flint import arb
import numpy as np

from .roundoff_arithmetic import _sigmoid, array, contract, elementwise
from .roundoff_ellipsoids import Ellipsoids
from .roundoff_fx import Interpreter
from .roundoff_lengths import Lengths
from .roundoff_norms import Slot
from .roundoff_tape import Tape

_ZERO = arb(0)
_ONE = arb(1)


class _Cell(arb):
    """An Arb ball with an identity that survives layout and indexing.

    Ordinary Arb arithmetic returns plain balls. At such a boundary we
    charge the entire uncertainty of the resulting interval. Only an
    explicitly enqueued map can carry a new signed dependence.
    """
    __slots__ = ("slot",)


def _wrap(slot):
    value = _Cell(slot.ball)
    value.slot = slot
    return value


def _unpack(t):
    if isinstance(t, _Cell):
        slot = t.slot
        return slot, slot.centre, _ZERO, (t-slot.centre).abs_upper()
    return None, t.mid(), t.rad(), t.rad()


class _Operand:
    def __init__(self, x):
        self.x = array(x)
        self.exact = all(v.is_exact() and not isinstance(v, _Cell) for v in self.x.flat)
        if self.exact:
            self.centre = self.x
            self.gap = self.dev = _ZERO
            self.slots = None
            return
        slots, centre, gap, dev = np.frompyfunc(_unpack, 1, 4)(self.x)
        self.centre = array(centre)
        # Gap is only the part with no signed representation. Dev bounds
        # the total deviation, needed even for tracked quadratic terms.
        self.gap, self.dev = array(gap), array(dev)
        self.slots = array(slots) if any(v is not None for v in array(slots).flat) else None

    def source(self, weight=1, target=None):
        return () if self.slots is None else ((self.slots, weight, target),)

    def gaps(self):
        return np.broadcast_to(array(self.gap), self.x.shape)


class Joint(Interpreter):
    """Propagate conditional rounding uncertainty across the complete trace."""

    def __init__(self, graph, dtype, units, block_size):
        if not units:
            raise ValueError("Joint bounds require a rounding model.")
        super().__init__(graph, dtype, units)
        self.block_size = block_size

    def run(self, x):
        self.tape = Tape()
        self.joint = Ellipsoids(self.block_size)
        self.lengths = Lengths(self.module.graph.nodes, self.mutated)
        return super().run(x)

    def run_node(self, n):
        self.site = n.name
        result = super().run_node(n)
        return self.lengths.refine(self, n, result, _Operand)

    def reverse(self, output):
        sources = elementwise(lambda v: v.slot if isinstance(v, _Cell) else v, output)
        return self.tape.reverse(sources)

    def _record(self, value, nominal, residual, sources, *, error=None, depth=1, difference=None):
        value = array(value)
        if not value.size:
            return value
        # Each execution is enclosed by J*deviation + a local residual.
        # Only the rounded execution pays the rounding term. Subtracting
        # the two expansions cancels the (possibly inexact) common centre.
        if error is None:
            error = elementwise(self.error_budget(depth), value)
        intervals = elementwise(lambda v, e: arb(v) if e.is_zero() else v+arb(0, e), value, error)
        return self.support(intervals, nominal, residual, sources, error, difference=difference)

    def support(self, intervals, nominal, residual, sources, error, *, difference=None):
        residual = np.broadcast_to(array(residual), intervals.shape)
        nominal = np.broadcast_to(array(nominal), intervals.shape)
        # A known range for a residual can have a smaller diameter than
        # twice its absolute bound, e.g. for convex functions.
        if difference is None:
            difference = 2*residual
        local = elementwise(lambda d, e: (d.abs_upper()+e).upper(), difference, error)
        indices = self.tape.record(self.site, local, sources)
        slots = elementwise(lambda i, v, c: Slot(i, v, c.mid(), None), indices, intervals, nominal)
        # Ellipsoids also charge recentering via the radius of nominal.
        self.joint.refine(slots, residual+error, nominal, sources)
        return elementwise(_wrap, slots)

    def add(self, x, y, *, subtract=False):
        a, b = _Operand(x), _Operand(y)
        op = np.subtract if subtract else np.add
        return self._record(op(a.x, b.x), op(a.centre, b.centre), a.gap+b.gap,
                            a.source()+b.source(-1 if subtract else 1))

    def negative(self, x):
        a = _Operand(x)
        return self._record(-a.x, -a.centre, a.gap, a.source(-1), depth=0)

    def narrow(self, x):
        a = _Operand(x)
        return self._record(a.x, a.centre, a.gap, a.source())

    def _root_map(self, x, floor, inverse):
        """Keep the signed dependence on a shared moment, including its VJP."""
        a = _Operand(x)
        value = self._root_values(a.x, floor, inverse=inverse)
        depth = self.units if inverse else 1
        if any(not v > 0 for v in a.centre.flat):
            return self.rounded(value, depth=depth)
        lower = elementwise(lambda v: max(floor.lower(), v.lower()).sqrt(), a.x)
        centre = elementwise(lambda v: v.sqrt(), a.centre)
        # Put h = sqrt(t), c = sqrt(t0). The root remainder is
        # -(t-t0)^2/[2c(h+c)^2]. The inverse root remainder has
        # the opposite sign and an additional (h+2c)/(h c^2).
        residual = (a.dev/(lower+centre))**2/(2*centre)
        if inverse:
            nominal = 1/centre
            slope = -nominal/(2*a.centre)
            residual *= (1+2*centre/lower)/a.centre
        else:
            nominal, slope = centre, 1/(2*centre)
        gap = abs(slope)*a.gap
        # Both exact remainders are on the same side of zero.
        return self._record(value, nominal, residual+gap, a.source(slope), depth=depth,
                            difference=residual+2*gap)

    def root(self, x, floor):
        return self._root_map(x, floor, False)

    def inverse_deviation(self, x, floor=None):
        return self._root_map(x, floor if floor is not None and floor > 0 else _ZERO, True)

    def mul(self, x, y):
        a, b = _Operand(x), _Operand(y)
        residual = a.gap*abs(b.centre) + b.gap*abs(a.centre) + a.dev*b.dev
        return self._record(a.x*b.x, a.centre*b.centre, residual, a.source(b.centre)+b.source(a.centre))

    def divide(self, x, y):
        a, b = _Operand(x), _Operand(y)
        if any(v.contains(0) for v in b.centre.flat):
            return super().divide(x, y)
        q = array(a.centre/b.centre)
        u, v = elementwise(lambda c: 1/c, b.centre), array(-q/b.centre)
        # For x/y expanded at (a,b), L = (dx - (a/b)dy)/b.
        # The exact remainder is -(dy/y)L.
        residual = a.gap*abs(u) + b.gap*abs(v) + abs(b.dev/b.x)*(a.dev*abs(u)+b.dev*abs(v))
        return self._record(a.x/b.x, q, residual, a.source(u)+b.source(v))

    def matmul(self, x, y, bias=None):
        a, b = _Operand(x), _Operand(y)
        n = a.x.shape[-1]
        if not n:
            raise ValueError("Empty dot product.")
        value = contract(a.x, b.x)
        scale = contract(abs(a.x), abs(b.x))
        nominal = value if a.exact and b.exact else contract(a.centre, b.centre)
        residual = np.full(value.shape, _ZERO)
        if not a.exact:
            residual += contract(a.gap, abs(b.centre))
        if not b.exact:
            residual += contract(abs(a.centre), b.gap)
        if not a.exact and not b.exact:
            residual += contract(a.dev, b.dev)
        sources = a.source(b.centre, "right") + b.source(a.centre, "left")
        extra = int(bias is not None)
        if extra:
            c = _Operand(bias)
            value, nominal = value+c.x, nominal+c.centre
            scale += abs(c.x)
            residual += c.gap
            sources += c.source()
        error = self.tree_errors(value, scale, n-1+extra, products=n)
        return self._record(value, nominal, residual, sources, error=error)

    def reduce(self, x, dims, keep=False, *, mean=False):
        axes = tuple(dims) if dims else tuple(range(x.ndim))
        size = prod(x.shape[i] for i in axes)
        if not size:
            return super().reduce(x, dims, keep, mean=mean)
        a = _Operand(x)

        def total(values):
            return array(array(values).sum(axis=axes, keepdims=keep))

        sums = total(a.x)
        targets = np.arange(sums.size).reshape(sums.shape)
        if not keep:
            targets = np.expand_dims(targets, axes)
        error = self.tree_errors(sums, total(abs(a.x)), size-1)
        result = self._record(sums, total(a.centre), total(a.gaps()), a.source(1, targets), error=error)
        return self.divide(result, arb(size)) if mean else result

    def accumulate(self, dest, index, values):
        a, b = _Operand(dest), _Operand(values)
        targets = np.arange(dest.size).reshape(dest.shape)[index]
        scale, counts = abs(dest), np.zeros(dest.shape, dtype=np.intp)
        nominal, residual, output = a.centre.copy(), a.gaps().copy(), dest.copy()
        np.add.at(counts, index, 1)
        np.add.at(scale, index, abs(b.x))
        np.add.at(nominal, index, b.centre)
        np.add.at(residual, index, b.gaps())
        np.add.at(output, index, b.x)
        sources = a.source()+b.source(1, targets)
        error = np.full(output.shape, _ZERO)
        for n in np.unique(counts):
            if n:
                mask = counts == n
                error[mask] = self.tree_errors(output[mask], scale[mask], int(n))
        dest[...] = self._record(output, nominal, residual, sources, error=error)
        return dest

    def _slope(self, a, value, nominal, slope, *, jump=_ZERO, depth=1):
        # Keep the slope midpoint in the map. An interval matrix repeated
        # across many layers would amplify even small slope uncertainties.
        mid = elementwise(lambda t: t.mid(), slope)
        width = elementwise(lambda t: t.rad(), slope)
        residual = abs(mid)*a.gap + width*a.dev + jump
        return self._record(value, nominal, residual, a.source(mid), depth=depth)

    def fn(self, x, function):
        if function is not _sigmoid:
            return super().fn(x, function)
        a = _Operand(x)
        value = elementwise(_sigmoid, a.x)
        nominal = elementwise(_sigmoid, a.centre)
        # The entire segment between the centre and each possible input
        # is needed for the mean value theorem.
        s = elementwise(lambda t, c: t.union(c), value, nominal)
        return self._slope(a, value, nominal, s*(1-s), depth=self.units)

    def activate(self, op, args):
        if op in ("silu_backward", "sigmoid_backward"):
            grad, x = args
            if op == "sigmoid_backward":
                return self.mul(grad, self.mul(x, self.add(_ONE, x, subtract=True)))
            s = self.fn(x, _sigmoid)
            factor = self.add(_ONE, self.mul(x, self.add(_ONE, s, subtract=True)))
            return self.mul(grad, self.mul(s, factor))
        if op not in ("softplus", "softplus_backward"):
            return super().activate(op, args)
        backward = op.endswith("_backward")
        if len(args) > 1+backward and args[1+backward] != 1:
            return super().activate(op, args)
        cut = self.scalar(args[2+backward] if len(args) > 2+backward else 20)
        a = _Operand(args[int(backward)])
        # Relative to the smooth extension, the largest omitted tail
        # past T is log1p(exp(-T)), or sigmoid(-T) in the pullback.
        correction = _sigmoid(-cut) if backward else (-cut).exp().log1p()

        def f(t):
            if backward:
                return _sigmoid(t)
            return t+(-t).exp().log1p() if t > 0 else t.exp().log1p()

        def branch(t, c):
            segment = t.union(c)
            if segment > cut:
                return (_ONE, _ONE, _ZERO, _ZERO) if backward else (t, c, _ONE, _ZERO)
            s = _sigmoid(segment.lower()).union(_sigmoid(segment.upper()))
            slope = s*(1-s) if backward else s
            if t > cut:
                value = _ONE if backward else t
            elif t <= cut:
                value = f(t.lower()).union(f(t.upper()))
            else:
                self.softplus_hulls += 1
                smooth = f(t.lower()).union(f(cut))
                value = smooth.union(_ONE if backward else cut.union(t.upper()))
            return value, f(c), slope, _ZERO if segment <= cut else correction

        val, nominal, slope, jump = map(array, np.frompyfunc(branch, 2, 4)(a.x, a.centre))
        factor = self._slope(a, val, nominal, slope, jump=jump, depth=self.units)
        return self.mul(args[0], factor) if backward else factor
