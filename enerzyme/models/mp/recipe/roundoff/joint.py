"""Directional rounding enclosures through a forward pass and its executed VJP.

Both ideal and rounded values share the same binary expansion point at
each primitive. Propagate their individual deviations in short ellipsoids.
Pull back their difference with signs through the same linear maps. This
pass needs neither saved numerical operands nor observed adjoint caps.
"""

from flint import arb
import numpy as np
import torch

from .arithmetic import _sigmoid, array, elementwise
from .ellipsoids import Ellipsoids
from .fx import _shifted_exp
from .groups import mask_limits, selection_comparisons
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
        self.selections = selection_comparisons(self.module.graph.nodes, self.mutated)
        self.possible = {}
        self.selection_hulls = []
        self.joint = Ellipsoids(self.block_size, whole_axes=True)
        self.lengths = Lengths(self.module.graph.nodes, self.mutated)
        return super().run(x)

    def run_node(self, n):
        self.site = n.name
        self.node = n
        result = super().run_node(n)
        return self.lengths.refine(self, n, result, _Operand)

    def call_function(self, target, args, kwargs):
        n = self.node
        if n in self.selections:
            op = target._schema.name.split("::")[1]
            x, threshold = self.initialized_args(op, args)
            lower, upper = mask_limits(op, x, self.scalar(threshold))
            if not np.array_equal(lower, upper):
                self.possible[n] = upper
            return lower
        if target == torch.ops.aten.logical_and_.default:
            a, b = n.args
            if a in self.possible or b in self.possible:
                # Save the possible truths before the base interpreter
                # intersects the two lower masks in place.
                self.possible[n] = self.possible.get(a, args[0]) & self.possible.get(b, args[1])
        if target == torch.ops.aten.where.self and n.args[0] in self.possible:
            lower, a, b = self.initialized_args("where", args)
            upper = self.possible[n.args[0]]
            if not np.array_equal(lower, upper):
                self.selection_hulls.append(n.name)

                def choose(lo, hi, left, right):
                    # Only a definite choice retains a signed source.
                    value = left if lo else right if not hi else left.union(right)
                    if not value.is_finite():
                        raise ValueError("Nonfinite masked value selected.")
                    return value

                return elementwise(choose, lower, upper, a, b)
        return super().call_function(target, args, kwargs)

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
        self.tape.enclose_difference(slots, limit_residual=True)
        return elementwise(_wrap, slots)

    def mul(self, x, y):
        # Repeated operands have the same perturbation. Equal centres
        # or overlapping intervals alone cannot establish that fact.
        if x is not y or not isinstance(x, np.ndarray):
            return super().mul(x, y)
        a = _Operand(x)
        value = elementwise(lambda t: (t.abs_lower()**2).union(t.abs_upper()**2), a.x)
        slope = 2*a.centre
        gap = abs(slope)*a.gap
        # (x-c)^2 is nonnegative in both executions. Its diameter is
        # bounded by dev^2 even if the interval straddles the origin.
        residual = a.dev**2
        return self._record(value, a.centre*a.centre, gap+residual, a.source(slope),
                            difference=2*gap+residual)

    def winner_ratio(self, x, y, quotients, floor):
        # The numerator may share a source with the gathered sum. Retain
        # that map even when the interval denominator includes zero.
        b = _Operand(y)
        if any(not c > 0 for c in b.centre.flat):
            return self.rounded(quotients)
        lower = elementwise(lambda v: max(floor, v.lower()), b.x)
        return self._ratio(_Operand(x), b, quotients, b.dev/lower)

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
        if function is _shifted_exp and all(t.is_finite() for t in x.flat):
            a = _Operand(x)
            value = elementwise(function, a.x)
            # x <= 0 on the verified scatter/gather path. Projecting
            # the Taylor point p onto this half-line can only decrease
            # |x-p|. Re-express the tangent using the common centre c.
            p = elementwise(lambda c: min(_ZERO, c), a.centre)
            slope = elementwise(lambda t: t.exp(), p)
            nominal = slope*(1+(a.centre-p))
            peak = elementwise(lambda t, s: max(t.upper(), s.upper()), value, slope)
            gap = slope*a.gap
            residual = peak*a.dev**2/2
            return self._record(value, nominal, gap+residual, a.source(slope), depth=self.units,
                                difference=2*gap+residual)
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
