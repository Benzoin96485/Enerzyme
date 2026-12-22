"""Complex intermediate values carried as pairs of real enclosures.

The same pair can hold two active adjoints. Never pass an active slot
through an untracked complex arithmetic operation. Views that participate
in writes require a dedicated alias proof and are rejected.
"""

from dataclasses import dataclass
import operator

from flint import acb, arb
import numpy as np
import torch

from .roundoff_arithmetic import array, definite, elementwise


@dataclass(frozen=True, slots=True)
class Pair:
    real: object
    imag: object


def pack(real, imag):
    return elementwise(Pair, real, imag)


def _split(v):
    if isinstance(v, Pair):
        return v.real, v.imag
    return v, arb(0)


def _parts(t):
    return tuple(map(array, np.frompyfunc(_split, 1, 2)(t)))


def _scalar(engine, t):
    if isinstance(t, complex):
        return array(Pair(engine.scalar(t.real), engine.scalar(t.imag)))
    return array(engine.scalar(t))


def _angle(t):
    if t.imag.contains(0) and not t.real > 0:
        # atan2 distinguishes signed zero on the negative real axis.
        raise ValueError("Unresolved complex phase at the origin or the principal branch cut.")
    return t.arg()


def _box(x, y):
    if not isinstance(x, arb) or not isinstance(y, arb):
        raise ValueError("A nonlinear complex operation on a live adjoint is unsupported.")
    return acb(x, y)


def _magnitude(engine, real, imag):
    return engine.fn(elementwise(_box, real, imag), abs)


def _sign(engine, real, imag):
    magnitude = _magnitude(engine, real, imag)

    def divisor(t):
        if t.is_zero():
            return arb(1)
        if not t > 0:
            raise ValueError("Ambiguous zero in complex sign.")
        return t

    den = elementwise(divisor, magnitude)
    return pack(engine.divide(real, den), engine.divide(imag, den))


def complex_operation(engine, op, args, kwargs):
    """Supported real-kernel decomposition of ATen complex operations."""
    if op in ("view", "_unsafe_view", "transpose", "t", "squeeze", "unsqueeze", "permute",
              "detach", "alias", "clone", "slice", "expand", "repeat", "roll", "select",
              "unbind", "split", "split_with_sizes", "zeros", "ones", "new_zeros", "new_ones",
              "zeros_like", "ones_like", "constant_pad_nd"):
        return NotImplemented  # Exact layouts handled by the shared interpreter.
    if op == "complex":
        return pack(*args)
    if op == "view_as_complex":
        return pack(args[0][..., 0], args[0][..., 1])
    if op == "cat":
        values = [pack(*_parts(t)) for t in args[0]]
        return np.concatenate(values, axis=args[1] if len(args) > 1 else 0)
    if op == "where":
        mask, a, b = args
        return np.where(mask, pack(*_parts(a)), pack(*_parts(b)))
    a, b = _parts(_scalar(engine, args[0]))
    if op == "_to_copy":
        if engine.result_dtype not in (torch.complex64, torch.complex128):
            raise ValueError("Implicit discarding of the imaginary part.")
        return pack(a, b)
    if op == "view_as_real":
        return np.stack((a, b), axis=-1)
    if op == "_conj":
        return pack(a, engine.negative(b))
    if op in ("neg", "_neg_view"):
        return pack(engine.negative(a), engine.negative(b))
    if op == "abs":
        return _magnitude(engine, a, b)
    if op == "angle":
        return engine.fn(elementwise(_box, a, b), _angle)
    if op == "sgn":
        return _sign(engine, a, b)
    if op not in ("add", "sub", "mul", "div", "mm", "bmm", "eq", "ne"):
        raise ValueError(f"Unsupported complex operation {op}.")
    if kwargs.get("rounding_mode") is not None or kwargs.get("alpha", 1) != 1:
        raise ValueError("Unsupported complex scaling.")
    c, d = _parts(_scalar(engine, args[1]))
    if op in ("eq", "ne"):
        same = definite(elementwise(_box, a, b), elementwise(_box, c, d), operator.eq)
        return same if op == "eq" else ~same
    if op in ("add", "sub"):
        return pack(engine.add(a, c, subtract=op == "sub"), engine.add(b, d, subtract=op == "sub"))
    if op == "div":
        if not all(isinstance(t, arb) and t.is_zero() for t in d.flat):
            raise ValueError("Only real divisors are supported in complex arithmetic.")
        if any(not isinstance(t, arb) or t.contains(0) for t in c.flat):
            raise ValueError("Unresolved complex division by a real denominator.")
        return pack(engine.divide(a, c), engine.divide(b, c))
    product = engine.mul if op == "mul" else engine.matmul
    real = engine.add(product(a, c), product(b, d), subtract=True)
    imag = engine.add(product(a, d), product(b, c))
    return pack(real, imag)
