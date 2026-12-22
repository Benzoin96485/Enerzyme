"""Joint Euclidean envelopes for signed adjoint arithmetic.

Each arithmetic result is one block. Slices carry their original slot
identities. If the same entry occurs multiple times after a gather, its
squared gains add before a block radius is used. Different blocks can be
correlated. Only stack disjoint output components in quadrature.
"""

from dataclasses import dataclass
from math import prod

from flint import arb, arb_mat
import numpy as np

from .roundoff_arithmetic import array, elementwise


@dataclass(slots=True, eq=False)
class _Block:
    squared: arb


@dataclass(slots=True, eq=False)
class Slot:
    index: int
    ball: arb
    centre: arb
    block: _Block
    row: object = None


def centres(x):
    return elementwise(lambda t: t.centre if isinstance(t, Slot) else t.mid(), x)


def norm(x, weights=None):
    """Bound the norm of the live perturbation, including repeated entries."""
    # For an input from block b, sum_i |delta_i|^2 <= R_b^2. Each element
    # i has coefficient sum_{j using i} w_j^2 in the output squared norm.
    gains = {}
    if weights is None:
        for v in array(x).flat:
            if isinstance(v, Slot):
                gains[v] = gains.get(v, 0) + 1
    else:
        inputs, w = np.broadcast_arrays(x, weights)
        for v, c in zip(inputs.flat, w.flat, strict=True):
            if isinstance(v, Slot):
                gains[v] = gains.get(v, 0) + c*c
    peaks = {}
    for var, value in gains.items():
        peak = value if weights is None else value.upper()
        peaks[var.block] = max(peaks.get(var.block, 0), peak)
    return sum((b.squared*q for b, q in peaks.items()), arb(0)).sqrt().upper()


def _spectral(matrix):
    """Use ||(W.T W)^4||_inf^(1/8), enclosing the Gram powers in Arb."""
    m, n = matrix.shape
    if not m or not n:
        return arb(0)
    if min(m, n) == 1 or m*n*min(m, n) > 256**3:
        return sum((x*x for x in matrix.flat), arb(0)).sqrt().upper()
    w = arb_mat(matrix.tolist())
    gram = w*w.transpose() if m < n else w.transpose()*w
    squared = gram*gram
    fourth = squared*squared
    peak = max(sum(map(abs, row), arb(0)).upper() for row in fourth.tolist())
    return peak.sqrt().sqrt().sqrt().upper()


def operator_norm(weights):
    """A batched matmul is block diagonal for the stacked Euclidean norm."""
    m, n = weights.shape[-2:]
    blocks = weights.reshape(prod(weights.shape[:-2]), m, n)
    return max(map(_spectral, blocks), default=arb(0))


def enclose(indices, values, local, centre, inherited):
    """A new block around a chosen dyadic centre, including recentering costs."""
    # Inherited covers the signed linear map on the preceding balls.
    # Local covers both executions versus their unrounded centre too.
    centre = array(centre)
    shifts = elementwise(lambda x: x.rad(), centre)
    centre = elementwise(lambda x: x.mid(), centre)
    fresh = array(local + shifts)
    radius = (inherited + sum((x*x for x in fresh.flat), arb(0)).sqrt()).upper()
    count = 0

    def constrain(v, c):
        nonlocal count
        if v.rad() > radius:
            count += 1
            return v.intersection(c + arb(0, radius))
        return v

    values = elementwise(constrain, values, centre)
    # Scalar intervals can be sharper on this block than the joint norm.
    direct = sum((x*x for x in elementwise(lambda x: x.abs_upper(), values-centre).flat), arb(0))
    block = _Block(min(direct.upper(), (radius*radius).upper()))
    result = elementwise(lambda i, v, c: Slot(i, v, c, block), indices, values, centre)
    return result, count
