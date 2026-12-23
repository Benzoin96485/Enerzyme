"""Outward scalar enclosures for fixed-format arithmetic on real balls."""

import math

from flint import arb, arb_mat
import numpy as np
import torch


def array(value):
    return np.asarray(value, dtype=object)


def elementwise(fn, *args):
    return array(np.frompyfunc(fn, len(args), 1)(*args))


def contract(a, b):
    """Use native Arb dot products for substantial matrix contractions.

    This changes only the interval calculation. Each simulated floating
    point kernel still pays its own product and reduction budget.
    """
    # Leave broadcasting, scalars, and small contractions with NumPy.
    if (a.ndim != b.ndim or a.ndim < 2 or a.shape[:-2] != b.shape[:-2]
            or not a.size or not b.size or a.shape[-1] < 8
            or a.shape[-2] * a.shape[-1] * b.shape[-1] < 2048):
        return a @ b
    if a.ndim == 2:
        return array((arb_mat(a.tolist()) * arb_mat(b.tolist())).tolist())
    out = np.empty((*a.shape[:-1], b.shape[-1]), dtype=object)
    for key in np.ndindex(a.shape[:-2]):
        out[key] = (arb_mat(a[key].tolist()) * arb_mat(b[key].tolist())).tolist()
    return out


def balls(x):
    if x.is_complex():
        from .complex import pack

        if x.dtype not in (torch.complex64, torch.complex128):
            raise ValueError("Expected real components in FP32 or FP64.")
        x = x.detach().resolve_conj()
        return pack(balls(x.real), balls(x.imag))
    if not x.is_floating_point():
        return x.detach().cpu().resolve_neg().numpy().copy()
    if x.dtype not in (torch.float32, torch.float64) or not torch.isfinite(x).all():
        raise ValueError("Expected finite real FP32 or FP64 tensors.")
    return elementwise(arb, x.detach().cpu().resolve_neg().numpy())


def definite(a, b, predicate):
    """Never select the complement merely because a predicate is undecided."""
    def check(x, y):
        if predicate(x, y):
            return True
        if x == y or not x.overlaps(y):
            return False
        raise ValueError("Undecided interval guard.")
    return elementwise(check, a, b).astype(bool)


def _max(a, b):
    return elementwise(lambda u, v: u.max(v), a, b)


def _sigmoid(x):
    # A wide exponential hull can include -1 despite strict positivity.
    # Evaluate the monotone endpoints with nonpositive exponents.
    def endpoint(t):
        if t < 0:
            e = t.exp()
            return e / (1 + e)
        return 1 / (1 + (-t).exp())

    return endpoint(x.lower()).union(endpoint(x.upper()))


class Arithmetic:
    """Ideal when units is None, otherwise add local rounding radii."""

    def __init__(self, dtype, units):
        self.units = units
        self.softplus_hulls = 0
        self.storage_dtype = dtype
        self.set_format(dtype)

    def set_format(self, dtype):
        """Use the active instruction format for scalars and local budgets."""
        self.dtype = dtype
        self.u = arb(2) ** (-24 if dtype == torch.float32 else -53)
        self.tiny = self.u * arb(torch.finfo(dtype).tiny)
        self.limit = arb(torch.finfo(dtype).max)

    def narrow(self, x):
        """An explicit binary64 to binary32 conversion in a binary32 trace."""
        return self.rounded(x).copy()

    def scalar(self, x):
        if isinstance(x, np.ndarray):
            # ATen promotes a mask before arithmetic with a floating tensor.
            # Never pass a bool or integer as the receiver of a Cython arb method.
            if x.dtype.kind in "iub":
                return balls(torch.from_numpy(x.copy()).to(self.dtype))
            return x
        if self.dtype == torch.float32:
            x = float(np.float32(x))
        if not math.isfinite(x):
            raise ValueError("Nonfinite scalar operand.")
        return arb(x)

    def error_budget(self, depth, count=None):
        """Fresh local radius, independent of the uncertainty at the inputs."""
        if depth*self.u >= 1:
            raise ValueError("Rounding budget exceeds the small-error regime.")
        # Cover a path of depth d in a tree with m arithmetic steps.
        # For a single rounded result the slightly larger gamma_1 is safe.
        den = 1 - depth*self.u
        gamma = depth*self.u / den
        offset = (depth if count is None else count)*self.tiny / den

        def radius(magnitude):
            peak = magnitude.abs_upper()
            if not peak.is_finite():
                raise ValueError("Unbounded operand or singular denominator.")
            if peak.is_zero():
                return arb(0)
            error = gamma*peak + offset
            if not (peak + error <= self.limit):
                raise ValueError("Possible overflow in rounding model.")
            return error.upper()

        return radius

    def tree_errors(self, totals, scales, additions, *, products=0, squares=None):
        """Bound any binary reduction using its total, absolute sum and second moment.

        Each proper subtree sums a subset, with magnitude at most the
        larger of the total positive and total negative masses. The root
        has the magnitude of the actual sum. Charge products separately
        and amplify all local errors by a common upper bound for rounding
        on the path to the root. A fused multiply-add removes a charge.
        """
        depth = additions + int(products > 0)
        if depth*self.u >= 1:
            raise ValueError("Rounding budget exceeds the small-error regime.")
        denominator = 1 - depth*self.u
        tiny = (additions + products)*self.tiny

        n = int(additions)+1
        moments = squares is not None and n >= 3
        if moments:
            # Bound the mean and squared variation of the signed paths
            # from leaves to root. See the any-tree proof in the guide.
            mean = arb((n-1)*(n+2))/(2*n)
            variation = arb((n-1)*(n-2)*(n*n+7*n-12))/(12*n)

        def radius(total, scale, square=None):
            peak = scale.abs_upper()
            if not peak.is_finite() or not total.is_finite():
                raise ValueError("Unbounded operand or singular denominator.")
            if peak.is_zero():
                return arb(0)
            cost = peak if products else arb(0)
            if additions:
                root = min(peak, total.abs_upper())
                subtotal = root + (additions-1)*(peak+root)/2
                if moments and square.is_finite():
                    centred = (square.abs_upper() - total.abs_lower()**2/n).upper().max(arb(0))
                    subtotal = subtotal.min(mean*root + (variation*centred).sqrt())
                cost += subtotal
            error = (self.u*cost+tiny)/denominator
            # Retain a check for the largest possible intermediate, even
            # when a final cancellation makes the sum itself tiny.
            if not (peak + error <= self.limit):
                raise ValueError("Possible overflow in rounding model.")
            return error.upper()

        if moments:
            return elementwise(radius, totals, scales, squares)
        return elementwise(radius, totals, scales)

    def sum_errors(self, values, total, axes, keep, size):
        scale = array(abs(values)).sum(axis=axes, keepdims=keep)
        squares = (values*values).sum(axis=axes, keepdims=keep) if size >= 3 else None
        return self.tree_errors(total, scale, size-1, squares=squares)

    def dot_errors(self, a, b, total, bias=None):
        """Compute the second moment without expanding individual product leaves."""
        n = a.shape[-1]
        extra = int(bias is not None)
        scale = contract(abs(a), abs(b))
        squares = contract(a*a, b*b) if n+extra >= 3 else None
        if extra:
            scale = scale + abs(bias)
            if squares is not None:
                squares = squares + bias*bias
        return self.tree_errors(total, scale, n-1+extra, products=n, squares=squares)

    def scatter_errors(self, dest, index, values, total):
        """Include the original destination once in each independent sum."""
        counts = np.zeros(dest.shape, dtype=np.intp)
        np.add.at(counts, index, 1)
        scale = array(abs(dest))
        np.add.at(scale, index, abs(values))
        squares = None
        if counts.max(initial=0) >= 2:
            squares = array(dest*dest)
            np.add.at(squares, index, values*values)
        errors = np.full(dest.shape, arb(0))
        for n in np.unique(counts):
            if n:
                mask = counts == n
                q = squares[mask] if n >= 2 else None
                errors[mask] = self.tree_errors(total[mask], scale[mask], int(n), squares=q)
        return errors, int(counts.max(initial=0))

    @staticmethod
    def apply_errors(totals, errors):
        return elementwise(lambda x, e: x if e.is_zero() else x + arb(0, e), totals, errors)

    def rounded(self, value, *, scale=None, depth=1, count=None):
        if self.units is None:
            return array(value)
        budget = self.error_budget(depth, count)

        def enclose(x, magnitude):
            error = budget(magnitude)
            return x if error.is_zero() else x + arb(0, error)

        return elementwise(enclose, value, value if scale is None else scale)

    def fn(self, x, function):
        # Explicitly charge a user-supplied elementary-function error.
        return self.rounded(elementwise(function, x), depth=self.units or 1)

    @staticmethod
    def _root_values(x, floor, *, inverse):
        """A nonnegative moment can have a slightly negative Arb lower endpoint."""
        def evaluate(t):
            if inverse and floor <= 0 and not t > 0:
                raise ValueError("Inverse square root needs a strictly positive interval.")
            if not t.is_finite() or t.upper() < floor:
                raise ValueError("Invalid second moment enclosure.")
            if t >= floor:
                return 1/t.sqrt() if inverse else t.sqrt()
            if inverse:
                # Do not invert a hull of [eps, 1e9] that includes zero.
                return (1/t.upper().sqrt()).union(1/floor.sqrt())
            return floor.sqrt().union(t.upper().sqrt())

        return elementwise(evaluate, x)

    def root(self, x, floor):
        return self.rounded(self._root_values(x, floor, inverse=False))

    def inverse_deviation(self, x, floor=None):
        """A separately proved floor can be lost in a wide symmetric Arb ball."""
        bound = floor if floor is not None and floor > 0 else arb(0)
        return self.rounded(self._root_values(x, bound, inverse=True), depth=self.units or 1)

    def add(self, x, y, *, subtract=False):
        return self.rounded(np.subtract(x, y) if subtract else np.add(x, y))

    def negative(self, x):
        return -x

    def mul(self, x, y):
        return self.rounded(np.multiply(x, y))

    def divide(self, x, y):
        return self.rounded(np.divide(x, y))

    def reduce(self, x, dims, keep=False, *, mean=False):
        axes = tuple(dims) if dims else tuple(range(x.ndim))
        size = math.prod(x.shape[d] for d in axes)
        if not size:
            if mean:
                raise ValueError("Undefined empty mean.")
            shape = np.sum(np.empty(x.shape), axis=axes, keepdims=keep).shape
            return np.full(shape, arb(0), dtype=object)
        value = x.sum(axis=axes, keepdims=keep)
        if self.units and size > 1:
            value = self.apply_errors(value, self.sum_errors(x, value, axes, keep, size))
        return self.divide(value, arb(size)) if mean else array(value)

    def matmul(self, a, b, bias=None):
        n = a.shape[-1]
        if n == 0:
            raise ValueError("Empty dot product.")
        value = contract(a, b)
        if bias is not None:
            value += bias
        if self.units is None:
            return value
        return self.apply_errors(value, self.dot_errors(a, b, value, bias))

    def accumulate(self, dest, index, values):
        # Scatter with arbitrary binary addition order per output component.
        if self.units is None:
            np.add.at(dest, index, values)
        else:
            total = dest.copy()
            np.add.at(total, index, values)
            errors, _ = self.scatter_errors(dest, index, values, total)
            dest[...] = self.apply_errors(total, errors)
        return dest

    def activate(self, op, args):
        x = args[1] if op.endswith("_backward") else args[0]
        if op.startswith("softplus"):
            beta = args[2] if op.endswith("_backward") else (args[1] if len(args) > 1 else 1)
            threshold = args[3] if op.endswith("_backward") else (args[2] if len(args) > 2 else 20)
            if type(beta) not in (int, float) or not self.scalar(beta) > 0:
                raise ValueError("Expected positive softplus beta.")
            cut = self.scalar(threshold)
            backward = op == "softplus_backward"

            def branch(t):
                if t > cut:
                    return arb(1) if backward else t
                # Both arms are monotone separately. The implementation can
                # jump at the threshold, so include both one-sided limits.
                mixed = not t <= cut
                if mixed and self.units is None:
                    raise ValueError("Undecided real softplus guard.")
                lo, hi = t.lower(), cut if mixed else t.upper()
                f = _sigmoid if backward else lambda z: z.exp().log1p()
                smooth = self.rounded(f(lo).union(f(hi)), depth=self.units or 1).item()
                if mixed:
                    self.softplus_hulls += 1
                    return smooth.union(arb(1) if backward else cut.union(t.upper()))
                return smooth

            scaled = x if beta == 1 else self.mul(x, self.scalar(beta))
            result = elementwise(branch, scaled)
            if backward:
                return self.mul(args[0], result)
            return result if beta == 1 else self.divide(result, self.scalar(beta))
        if op in ("gelu", "gelu_backward"):
            # Bound the CDF and slope as complete elementary functions.
            # A relative budget on erf alone would miss cancellation in 1+erf.
            root = arb(2).sqrt()
            scale = (2*arb.pi()).sqrt()
            backward = op == "gelu_backward"

            def coefficient(t):
                cdf = (1 + (t / root).erf()) / 2
                return cdf + t*(-t*t/2).exp()/scale if backward else cdf

            factor = elementwise(coefficient, x)
            factor = self.rounded(factor, scale=arb(2 if backward else 1), depth=self.units or 1)
            return self.mul(args[0], factor)
        if op == "sigmoid_backward":
            return self.mul(args[0], self.mul(x, self.rounded(1 - x)))
        s = self.fn(x, _sigmoid)
        if op == "sigmoid":
            return s
        if op == "silu":
            return self.mul(x, s)
        slope = self.mul(s, self.rounded(1 + self.mul(x, self.rounded(1 - s))))
        return self.mul(args[0], slope)

    def softmax(self, op, args):
        if op == "_softmax_backward_data":
            grad, out, axis, _ = args
            average = self.reduce(self.mul(grad, out), [axis], True)
            return self.mul(out, self.add(grad, average, subtract=True))
        x, axis, half = args
        if half:
            raise ValueError("Mixed softmax precision.")
        shift = np.frompyfunc(lambda a, b: a.max(b), 2, 1).reduce(x, axis=axis, keepdims=True)
        numer = self.fn(self.rounded(x - shift), lambda t: t.exp())
        return self.mul(numer, self.divide(arb(1), self.reduce(numer, [axis], True)))

    def normalized_cap(self, x, eps, *, weights=None):
        """Bound |x_i| times its rounded inverse deviation before affine gain."""
        if not self.units or not x.size:
            return None
        width = x.shape[-1]
        rows = 0 if weights is None else weights.size
        if max(width, rows, self.units)*self.u >= arb(1)/2:
            return None

        def lower(coef, loss, depth, count=None):
            # If a nonnegative sum is >= coef*x_i^2 - loss, charge its
            # entire path including the absolute gradual-underflow term.
            den = 1-depth*self.u
            factor = 1-depth*self.u/den
            return factor*coef, factor*loss + (depth if count is None else count)*self.tiny/den

        c, loss = lower(arb(1), arb(0), 1)
        c, loss = lower(c, loss, width-1)
        c, loss = lower(c/width, loss/width, 1)
        if weights is not None:
            w = min(t.lower() for t in weights.flat)
            if not w > 0:
                return None
            c, loss = lower(w*c, w*loss, rows, 2*rows-1)
        # Before the epsilon addition the moment is >= c*x_i^2 - loss.
        c, loss = lower(c, loss-eps, 1)
        if not (c > 0 and loss <= 0):
            return None
        peak = max(v.abs_upper() for v in x.flat)
        # |x_i|/sqrt(moment + eps) <= 1/sqrt(c). The elementary
        # error and the optional affine gain precede the final multiply.
        return ((1/c.sqrt() + self.units*self.tiny*peak)/(1-self.units*self.u)).upper()

    def cap_normalized(self, result, x, eps, *, weights=None, gain=None):
        """Keep x_i in its own weighted mean of squares, even on wide balls."""
        cap = self.normalized_cap(x, eps, weights=weights)
        if cap is None:
            return result
        if gain is not None:
            peak = max(v.abs_upper() for v in x.flat)
            cap = (cap*max(t.abs_upper() for t in gain.flat)+self.tiny*peak)/(1-self.u)
        cap = (cap+self.tiny)/(1-self.u)
        bound = arb(0, cap.upper())
        return elementwise(lambda t: t if t.abs_upper() <= cap else t.intersection(bound), result)

    def normalize(self, op, args, *, saved_cap=None):
        if op == "native_layer_norm_backward":
            grad, x, shape, mean, inv, weight, bias, mask = args
            if list(mask) != [True, False, False] or len(shape) != 1:
                raise ValueError("Expected a one-axis layer-norm input VJP.")
            z = self.mul(self.add(x, mean, subtract=True), inv)
            if saved_cap is not None:
                # Two evaluations of x-mean can round independently. If
                # c_f and c_b use the same operands, |c_b| is bounded by
                # (|c_f| + 2*tiny)/(1-2*u). Charge the final multiply too.
                peak = max(t.abs_upper() for t in inv.flat)
                magnitude = (saved_cap+2*self.tiny*peak)/(1-2*self.u)
                cap = ((magnitude+self.tiny)/(1-self.u)).upper()
                bound = arb(0, cap)
                z = elementwise(lambda t: t if t.abs_upper() <= cap else t.intersection(bound), z)
            g = self.mul(grad, weight) if weight is not None else grad
            a = self.reduce(g, [-1], True, mean=True)
            b = self.reduce(self.mul(g, z), [-1], True, mean=True)
            residual = self.add(self.add(g, a, subtract=True), self.mul(z, b), subtract=True)
            return self.mul(inv, residual), None, None
        x, shape, weight, bias, eps = args
        if len(shape) != 1:
            raise ValueError("Expected a one-axis layer norm.")
        mean = self.reduce(x, [-1], True, mean=True)
        centered = self.add(x, mean, subtract=True)
        variance = self.reduce(self.mul(centered, centered), [-1], True, mean=True)
        eps = self.scalar(eps)
        inv = self.inverse_deviation(self.add(variance, eps), eps)
        y = self.cap_normalized(self.mul(centered, inv), centered, eps)
        if weight is not None:
            y = self.mul(y, weight)
        return (self.add(y, bias) if bias is not None else y), mean, inv
