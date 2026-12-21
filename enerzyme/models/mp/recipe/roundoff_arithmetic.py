"""Outward scalar enclosures for fixed-format arithmetic on real balls."""

import math

from flint import arb
import numpy as np
import torch


def array(value):
    return np.asarray(value, dtype=object)


def elementwise(fn, *args):
    return array(np.frompyfunc(fn, len(args), 1)(*args))


def balls(x):
    if not x.is_floating_point():
        return x.detach().cpu().numpy().copy()
    if x.dtype not in (torch.float32, torch.float64) or not torch.isfinite(x).all():
        raise ValueError("Expected finite real FP32 or FP64 tensors.")
    return elementwise(arb, x.detach().cpu().numpy())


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
    return elementwise(arb.max, a, b)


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
        self.dtype = dtype
        self.u = arb(2) ** (-24 if dtype == torch.float32 else -53)
        self.tiny = self.u * arb(torch.finfo(dtype).tiny)
        self.limit = arb(torch.finfo(dtype).max)

    def scalar(self, x):
        if isinstance(x, np.ndarray):
            return x
        if self.dtype == torch.float32:
            x = float(np.float32(x))
        if not math.isfinite(x):
            raise ValueError("Nonfinite scalar operand.")
        return arb(x)

    def rounded(self, value, *, scale=None, depth=1, count=None):
        if self.units is None:
            return array(value)
        if depth*self.u >= 1:
            raise ValueError("Rounding budget exceeds the small-error regime.")
        # Cover a path of depth d in a tree with m arithmetic steps.
        # For a single rounded result the slightly larger gamma_1 is safe.
        den = 1 - depth*self.u
        gamma = depth*self.u / den
        offset = (depth if count is None else count)*self.tiny / den

        def enclose(x, magnitude):
            peak = magnitude.abs_upper()
            if not peak.is_finite():
                raise ValueError("Unbounded operand or singular denominator.")
            if peak.is_zero():
                return x
            error = gamma*peak + offset
            if not (peak + error <= self.limit):
                raise ValueError("Possible overflow in rounding model.")
            return x + arb(0, error.upper())

        return elementwise(enclose, value, value if scale is None else scale)

    def fn(self, x, function):
        # Explicitly charge a user-supplied elementary-function error.
        return self.rounded(elementwise(function, x), depth=self.units or 1)

    def inverse_deviation(self, x, floor=None):
        """A separately proved floor can be lost in a wide symmetric Arb ball."""
        def inverse(t):
            if floor is None or not floor > 0:
                if not t > 0:
                    raise ValueError("Inverse square root needs a strictly positive interval.")
                return 1 / t.sqrt()
            # Evaluate monotone endpoints before forming the output hull.
            # A hull of [eps, 1e9] may itself contain zero.
            if not t.is_finite() or t.upper() < floor:
                raise ValueError("Invalid second moment enclosure.")
            if t > floor:
                return 1 / t.sqrt()
            return (1 / t.upper().sqrt()).union(1 / floor.sqrt())

        return self.fn(x, inverse)

    def mul(self, x, y):
        return self.rounded(np.multiply(x, y))

    def divide(self, x, y):
        return self.rounded(np.divide(x, y))

    def reduce(self, x, dims, keep=False, *, mean=False):
        axes = tuple(dims) if dims else tuple(range(x.ndim))
        size = math.prod(x.shape[d] for d in axes)
        if not size:
            raise ValueError("Empty reduction in rounding analysis.")
        value = x.sum(axis=axes, keepdims=keep)
        if self.units and size > 1:
            scale = abs(x).sum(axis=axes, keepdims=keep)
            value = self.rounded(value, scale=scale, depth=size-1)
        return self.divide(value, arb(size)) if mean else array(value)

    def matmul(self, a, b, bias=None):
        n = a.shape[-1]
        if n == 0:
            raise ValueError("Empty dot product.")
        value = a @ b
        if bias is not None:
            value += bias
        if self.units is None:
            return value
        scale = abs(a) @ abs(b)
        extra = int(bias is not None)
        if bias is not None:
            scale += abs(bias)
        return self.rounded(value, scale=scale, depth=n+extra, count=2*n-1+extra)

    def accumulate(self, dest, index, values):
        # Scatter with arbitrary binary addition order per output component.
        scale = abs(dest)
        np.add.at(dest, index, values)
        if self.units is not None:
            counts = np.zeros(dest.shape, dtype=np.int64)
            np.add.at(counts, index, 1)
            np.add.at(scale, index, abs(values))
            for n in np.unique(counts):
                if n:
                    mask = counts == n
                    dest[mask] = self.rounded(dest[mask], scale=scale[mask], depth=int(n))
        return dest

    def activate(self, op, args):
        x = args[1] if op.endswith("_backward") else args[0]
        if op.startswith("softplus"):
            beta = args[2] if op.endswith("_backward") else (args[1] if len(args) > 1 else 1)
            threshold = args[3] if op.endswith("_backward") else (args[2] if len(args) > 2 else 20)
            if beta != 1:
                raise ValueError("Expected unit softplus beta.")
            linear = definite(x, self.scalar(threshold), lambda a, b: a > b)
            if op == "softplus":
                return np.where(linear, x, self.fn(x, lambda t: t.exp().log1p()))
            return self.mul(args[0], np.where(linear, arb(1), self.fn(x, _sigmoid)))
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
            return self.mul(out, self.rounded(grad - average))
        x, axis, half = args
        if half:
            raise ValueError("Mixed softmax precision.")
        shift = np.frompyfunc(arb.max, 2, 1).reduce(x, axis=axis, keepdims=True)
        numer = self.fn(self.rounded(x - shift), arb.exp)
        return self.mul(numer, self.divide(arb(1), self.reduce(numer, [axis], True)))

    def normalize(self, op, args):
        if op == "native_layer_norm_backward":
            grad, x, shape, mean, inv, weight, bias, mask = args
            if list(mask) != [True, False, False] or len(shape) != 1:
                raise ValueError("Expected a one-axis layer-norm input VJP.")
            z = self.mul(self.rounded(x - mean), inv)
            g = self.mul(grad, weight) if weight is not None else grad
            a = self.reduce(g, [-1], True, mean=True)
            b = self.reduce(self.mul(g, z), [-1], True, mean=True)
            return self.mul(inv, self.rounded(self.rounded(g - a) - self.mul(z, b))), None, None
        x, shape, weight, bias, eps = args
        if len(shape) != 1:
            raise ValueError("Expected a one-axis layer norm.")
        mean = self.reduce(x, [-1], True, mean=True)
        centered = self.rounded(x - mean)
        variance = self.reduce(self.mul(centered, centered), [-1], True, mean=True)
        eps = self.scalar(eps)
        inv = self.inverse_deviation(self.rounded(variance + eps), eps)
        y = self.mul(centered, inv)
        if weight is not None:
            y = self.mul(y, weight)
        return (self.rounded(y + bias) if bias is not None else y), mean, inv
