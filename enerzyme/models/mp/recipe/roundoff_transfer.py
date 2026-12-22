"""Output-directed rounding bounds for a coordinate VJP with saved operands.

A slot stores the ordinary enclosure of an active adjoint. Its integer label
survives views, gathers, padding and writes. For a local arithmetic step we
record a *signed* linear map A and an enclosure of the fresh error d in

    rounded - real = A (rounded_inputs - real_inputs) + d.

Pull back each force component through all A's before taking absolute
values. Repeated uses thus see the same adjoint perturbation. All bounds
are conditional on the same saved forward as the ordinary interval VJP.
"""

import math

from flint import arb
import numpy as np
import torch

from .roundoff_arithmetic import array, elementwise
from .roundoff_fx import Interpreter
from .roundoff_norms import Slot, centres, enclose, norm, operator_norm


def _result(t):
    # Input VJP of native_layer_norm is the first of a tuple.
    return t[0] if isinstance(t, tuple) and t else t


class AdjointCaps:
    """Optional posterior hypothesis on internal ATen output magnitudes.

    Record only exposed arithmetic, never uninitialized buffers or internal
    temporaries of a composite operation. Cover *both* the observed FP run
    and the exact saved-operand replay. No condition on the final output.
    """

    def __init__(self, graph):
        self.outputs = set(list(graph.graph.nodes)[-1].args[0])
        self.measured = {}
        self.bounds = {}
        self.applied = {}

    def observe(self, n, result):
        if (n in self.outputs or n.op != "call_function" or not isinstance(n.target, torch._ops.OpOverload)
                or n.target._schema.name.split("::")[1] not in {
                    "add", "add_", "sub", "rsub", "mul", "div", "neg", "sum", "mean", "mm", "bmm",
                    "index_add", "index_add_", "index_put", "index_put_", "scatter_add", "scatter_add_", "linalg_cross",
                    "native_layer_norm_backward", "_softmax_backward_data", "silu_backward", "tanh_backward",
                    "softplus_backward", "sigmoid_backward"}):
            return
        t = _result(result)
        if torch.is_tensor(t) and t.is_floating_point() and t.numel():
            peak = float(t.detach().abs().max())
            if math.isfinite(peak):
                self.measured[n] = peak

    def replay(self, graph, dtype, saved):
        from .roundoff import _upper

        class Reference(Interpreter):
            def run_node(engine, n):
                result = super().run_node(n)
                if n in self.measured:
                    t = _result(result)
                    if isinstance(t, np.ndarray) and t.dtype == object:
                        peak = max(u.abs_upper() for u in t.flat)
                        self.bounds[n] = max(self.measured[n], _upper(peak))
                return result

        return Reference(graph, dtype, None).run(initial_env=saved.copy())

    def apply(self, n, result, start):
        if n not in self.bounds:
            return
        peak = self.bounds[n]
        if not math.isfinite(peak):
            raise ValueError("Nonfinite observed adjoint.")
        cap = arb(0, peak)
        for v in _result(result).flat:
            if isinstance(v, Slot) and v.index >= start and not cap.contains(v.ball):
                v.ball = v.ball.intersection(cap)
                self.applied[n.name] = peak


def _active(x):
    return isinstance(x, Slot) or (isinstance(x, np.ndarray) and x.dtype == object
                                  and any(isinstance(t, Slot) for t in x.flat))


def _operands(x):
    """Index 0 denotes an inactive coefficient, with its own possible gap."""
    def unpack(t):
        if isinstance(t, Slot):
            return t.index, t.ball, arb(0)
        return 0, t, 2*t.rad()

    indices, values, gaps = np.frompyfunc(unpack, 1, 3)(x)
    return np.asarray(indices, dtype=np.intp), array(values), array(gaps)


def _push(pending, indices, weights):
    # The same slot may occur many times, including within an expanded view.
    # Accumulate *with signs*. Zero is a sink, never a source of error.
    np.add.at(pending, indices, weights)


def _linear(x, coefficient, *, left=False, dot=False):
    """Apply a frozen map and bound perturbations of its coefficients.

    C0 = mid(C) and M >= |rounded_x|, |real_x|. The two evaluations of
    C*x differ by C0*delta_x plus a residual bounded by 2 rad(C) M.
    Charging both terms avoids assuming a midpoint is an exact coefficient.
    """
    indices, values, gaps = _operands(x)
    centre = elementwise(lambda x: x.mid(), coefficient)
    radius = elementwise(lambda x: x.rad(), coefficient)
    if not dot:
        ids = np.broadcast_to(indices, np.broadcast_shapes(indices.shape, centre.shape))
        fresh = abs(centre)*gaps + 2*radius*elementwise(lambda x: x.abs_upper(), values)
        nominal = np.multiply(centre, centres(x))
        inherited = norm(x, centre)

        def pull(pending, dual):
            _push(pending, ids, dual*centre)

    else:
        def product(matrix, vector):
            return matrix @ vector if left else vector @ matrix

        fresh = product(abs(centre), gaps)
        nominal = product(centre, centres(x))
        inherited = operator_norm(centre)*norm(x)
        if any(not t.is_zero() for t in radius.flat):
            fresh += 2*product(radius, elementwise(lambda x: x.abs_upper(), values))
        transpose = centre.swapaxes(-2, -1)

        def pull(pending, dual):
            _push(pending, indices, product(transpose, dual))

    target = ("left" if left else "right") if dot else None
    return values, fresh, pull, nominal, inherited, ((x, centre, target),)


class Transfer(Interpreter):
    """Trace the linear part of the executed VJP. Unsupported cases fail closed."""

    def __init__(self, graph, dtype, units, *, caps=None, block_size=None):
        from .roundoff_ellipsoids import Ellipsoids

        if not units:
            raise ValueError("Adjoint transfer needs a rounding model.")
        super().__init__(graph, dtype, units)
        self.caps = caps
        self.joint = Ellipsoids(block_size) if block_size else None
        self.tape = []
        self.size = 1

    def run(self, *, initial_env):
        remaining = (node for node in self.module.graph.nodes if node not in initial_env)
        self.seed = next(remaining, None)
        if self.seed is None or self.seed.target != torch.ops.aten.ones_like.default:
            raise ValueError("The transfer requires a saved-forward cut at the VJP seed.")
        self.tape.clear()
        self.size = 1
        self.refinements = 0
        return super().run(initial_env=initial_env)

    def run_node(self, n):
        self.site = n
        start = self.size
        result = super().run_node(n)
        if n is self.seed:
            return self._record(result, np.full(result.shape, arb(0)), None, result, arb(0))
        if self.caps is not None and self.size > start:
            self.caps.apply(n, result, start)
        return result

    def _record(self, value, local, pull, nominal, inherited, sources=()):
        value = array(value)
        start = self.size
        self.size += value.size
        indices = np.arange(start, self.size).reshape(value.shape)
        self.tape.append((slice(start, self.size), array(local).reshape(value.shape), pull, self.site.name))
        slots, count = enclose(indices, value, local, nominal, inherited)
        self.refinements += count
        if self.joint is not None:
            if not sources and self.site is not self.seed:
                raise ValueError("Missing linear source map for a live adjoint.")
            self.joint.refine(slots, local, nominal, sources)
        return slots

    def _round(self, value, fresh, pull, nominal, inherited, sources, *, scale=None, depth=1, count=None):
        error = elementwise(self.error_budget(depth, count), value if scale is None else scale)
        total = elementwise(lambda x, e: x if e.is_zero() else x + arb(0, e), value, error)
        return self._record(total, fresh + error, pull, nominal, inherited, sources)

    def add(self, x, y, *, subtract=False):
        if not (_active(x) or _active(y)):
            return super().add(x, y, subtract=subtract)
        i, a, ga = _operands(x)
        j, b, gb = _operands(y)
        i, j = np.broadcast_arrays(i, j)

        def pull(pending, dual):
            _push(pending, i, dual)
            _push(pending, j, -dual if subtract else dual)

        nominal = (np.subtract if subtract else np.add)(centres(x), centres(y))
        inherited = norm(np.broadcast_to(x, i.shape)) + norm(np.broadcast_to(y, j.shape))
        return self._round(a-b if subtract else a+b, ga+gb, pull, nominal, inherited,
                           ((x, 1, None), (y, -1 if subtract else 1, None)))

    def negative(self, x):
        if not _active(x):
            return super().negative(x)
        i, a, gap = _operands(x)

        def pull(pending, dual):
            _push(pending, i, -dual)

        return self._record(-a, gap, pull, -centres(x), norm(x), ((x, -1, None),))

    def narrow(self, x):
        if not _active(x):
            return super().narrow(x)
        i, a, gap = _operands(x)

        def pull(pending, dual):
            _push(pending, i, dual)

        return self._round(a, gap, pull, centres(x), norm(x), ((x, 1, None),))

    def mul(self, x, y):
        if not _active(x):
            if not _active(y):
                return super().mul(x, y)
            x, y = y, x
        if _active(y):
            raise ValueError("Nonlinear product of two live adjoints.")
        a, *params = _linear(x, y)
        return self._round(np.multiply(a, y), *params)

    def divide(self, x, y):
        if _active(y):
            raise ValueError("An adjoint-dependent denominator is unsupported.")
        if not _active(x):
            return super().divide(x, y)
        a, *params = _linear(x, np.divide(arb(1), y))
        return self._round(np.divide(a, y), *params)

    def matmul(self, a, b, bias=None):
        left, right = _active(b), _active(a)
        if not (left or right or _active(bias)):
            return super().matmul(a, b, bias)
        n = a.shape[-1]
        if not n or bias is not None or (left and right):
            raise ValueError("Expected an unbiased dot product with one active operand.")
        values, *params = _linear(b if left else a, a if left else b, left=left, dot=True)
        if left:
            b = values
        else:
            a = values
        return self._round(a @ b, *params, scale=abs(a) @ abs(b), depth=n, count=2*n-1)

    def reduce(self, x, dims, keep=False, *, mean=False):
        if not _active(x):
            return super().reduce(x, dims, keep, mean=mean)
        ids, values, gaps = _operands(x)
        axes = tuple(dims) if dims else tuple(range(x.ndim))
        size = math.prod(x.shape[k] for k in axes)
        if not size:
            raise ValueError("Empty reduction in adjoint transfer.")

        def pull(pending, dual):
            _push(pending, ids, dual if keep else np.expand_dims(dual, axes))

        def total(t):
            return array(t.sum(axis=axes, keepdims=keep))

        sums = total(values)
        targets = None
        if self.joint is not None:
            targets = np.arange(sums.size).reshape(sums.shape)
            if not keep:
                targets = np.expand_dims(targets, axes)
        result = self._round(sums, total(gaps), pull, total(centres(x)), arb(size).sqrt()*norm(x),
                             ((x, 1, targets),), scale=total(abs(values)), depth=size-1)
        return self.divide(result, arb(size)) if mean else result

    def accumulate(self, dest, index, values):
        if not (_active(dest) or _active(values)):
            return super().accumulate(dest, index, values)
        i, out, fresh = _operands(dest)
        j, data, gaps = _operands(values)
        targets = np.arange(dest.size).reshape(dest.shape)[index]
        j = np.broadcast_to(j, targets.shape)

        def pull(pending, dual):
            _push(pending, i, dual)
            _push(pending, j, np.take(dual, targets))

        scale = abs(out)
        counts = np.zeros(out.shape, dtype=np.intp)
        np.add.at(counts, index, 1)
        np.add.at(out, index, data)
        np.add.at(fresh, index, gaps)
        np.add.at(scale, index, abs(data))
        nominal = centres(dest)
        np.add.at(nominal, index, centres(values))
        inherited = norm(dest) + arb(int(counts.max(initial=0))).sqrt()*norm(np.broadcast_to(values, targets.shape))
        for n in np.unique(counts):
            if n:
                mask = counts == n
                error = elementwise(self.error_budget(int(n)), scale[mask])
                fresh[mask] += error
                out[mask] += elementwise(lambda e: arb(0, e), error)
        dest[...] = self._record(out, fresh, pull, nominal, inherited,
                                 ((dest, 1, None), (values, 1, targets)))
        return dest

    def reverse(self, outputs):
        """Return component bounds and the largest accumulated contributions."""
        ids, intervals, gaps = _operands(outputs)
        charges = {}
        bounds = []
        pending = np.empty(self.size, dtype=object)
        zero = arb(0)
        for idx, gap in zip(ids.flat, gaps.flat, strict=True):
            if not idx:
                bounds.append(gap)
                continue
            pending.fill(zero)
            pending[idx] = arb(1)
            bound = arb(0)
            for section, local, pull, site in reversed(self.tape):
                dual = pending[section].reshape(local.shape)
                if not any(not v.is_zero() for v in dual.flat):
                    continue
                cost = (abs(dual)*local).sum() if dual.ndim else abs(dual.item())*local.item()
                charges[site] = charges.get(site, zero) + cost
                bound += cost
                if pull is not None:
                    pull(pending, dual)
            bounds.append(bound)
        return intervals, array(bounds).reshape(outputs.shape), charges
