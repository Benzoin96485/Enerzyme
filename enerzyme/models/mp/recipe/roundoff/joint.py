"""Directional rounding enclosures through a forward pass and its executed VJP.

Both ideal and rounded values share the same binary expansion point at
each primitive. Propagate their individual deviations in short ellipsoids.
Pull back their difference with signs through the same linear maps. This
pass needs neither saved numerical operands nor observed adjoint caps.
"""

from flint import arb
import numpy as np

from .arithmetic import _sigmoid, array, elementwise
from .ellipsoids import Ellipsoids
from .lengths import Lengths
from .linearized import Linearized, _Operand, _wrap
from .norms import Slot
from .tape import Tape

_ZERO = arb(0)
_ONE = arb(1)


class Joint(Linearized):
    """Propagate conditional rounding uncertainty across the complete trace."""

    def __init__(self, graph, dtype, units, block_size):
        if not units:
            raise ValueError("Joint bounds require a rounding model.")
        super().__init__(graph, dtype, units)
        self.block_size = block_size

    def run(self, x):
        self.tape = Tape()
        self.joint = Ellipsoids(self.block_size, whole_axes=True)
        self.lengths = Lengths(self.module.graph.nodes, self.mutated)
        return super().run(x)

    def run_node(self, n):
        self.site = n.name
        result = super().run_node(n)
        return self.lengths.refine(self, n, result, _Operand)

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
        self.tape.enclose_difference(slots)
        return elementwise(_wrap, slots)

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
