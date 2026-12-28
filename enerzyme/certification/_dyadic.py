"""Exact arithmetic on the binary values stored in model tensors."""

import math
from fractions import Fraction


DISTANCE_RULE = "aligned_dyadic_ceiling_binary64"


def upper_float(x, *, error=None):
    """Round an exact rational or Arb endpoint outwards, including subnormals."""
    try:
        y = float(x)
    except OverflowError as cause:
        if error is None:
            raise
        raise ValueError(error) from cause
    if y < x:
        y = math.nextafter(y, math.inf)
    if error is not None and not math.isfinite(y):
        raise ValueError(error)
    return y


def lower_float(x):
    """Round a nonnegative endpoint down toward zero."""
    y = float(x)
    return math.nextafter(y, 0.) if y > x else y


def integers(values):
    """Express a nonempty sequence over its largest power-of-two denominator."""
    pairs = [float(x).as_integer_ratio() for x in values]
    denominator = max(q for _, q in pairs)
    return [p * (denominator // q) for p, q in pairs], denominator


def _vector_block(x, y):
    """Exact sum of squares for long rows with a moderate exponent spread."""
    import numpy as np

    pair = np.asarray((x, y), dtype=np.float64)
    mantissa, exponent = np.frexp(pair)
    used = exponent[pair != 0.]
    if not used.size:
        return 0, 1
    high, low = int(used.max()), int(used.min())
    # Up to eight base-2**20 digits cover all 53 significant bits
    # and the shift to a common exponent. Wider rows use Python integers.
    count = (high - low + 53 + 19) // 20
    if count > 8:
        return None
    # Scaling and removing the integer part are exact. Scaling keeps
    # even the smallest nonzero entry normal in this representation.
    z = np.ldexp(mantissa, exponent - high)
    parts = np.empty((count, len(x)), dtype=np.int64)
    for row in parts:
        z *= 1 << 20
        digit = z.astype(np.int64)
        row[:] = digit[0] - digit[1]
        z -= digit
    # Each digit difference is below 2**21 in magnitude. Every dot
    # product and partial sum over <= 2**16 entries fits in signed int64.
    products = (parts @ parts.T).tolist()
    s = sum(v << (20*(2*count-2-i-j)) for i, row in enumerate(products) for j, v in enumerate(row))
    e = count*20 - high
    return s << max(0, -2*e), 1 << max(0, e)


def _scalar_blocks(x, y):
    for start in range(0, len(x), 64):
        left, right = list(x[start:start+64]), list(y[start:start+64])
        if left == right:
            continue
        values, d = integers(left + right)
        n = len(left)
        yield sum((a-b)**2 for a, b in zip(values[:n], values[n:], strict=True)), d


def _blocks(x, y):
    """Yield integer squared distances and their (unsquared) power-of-two scales."""
    if len(x) != len(y):
        raise ValueError("Expected matching vector lengths.")
    # Reject non-IEEE host arithmetic instead of silently losing small
    # stored coordinates or rounding a positive subnormal norm to zero.
    if not math.ldexp(1., -1074) > 0.:
        raise ValueError("Exact distances require host binary64 subnormals.")
    width = 1 << 16
    for start in range(0, len(x), width):
        left, right = x[start:start+width], y[start:start+width]
        block = _vector_block(left, right) if len(left) > 64 else None
        if block is None:
            yield from _scalar_blocks(left, right)
        else:
            yield block


def squared_gap_exceeds(x, y, limit):
    """Compare a squared Euclidean distance without rounding the gap or norm."""
    total = 0
    for s, d in _blocks(x, y):
        total += Fraction(s, d*d)
        if total > limit:
            return True
    return False


def distance_upper(x, y):
    """Least binary64 number above or equal to the norm of two stored rows.

    Thus comparison to a binary64 budget is exact, including equality.
    Only the distance is enclosed, not the model or the alignment.
    """
    s, scale = 0, 1
    for block, d in _blocks(x, y):
        # Bring both squared sums to the finer dyadic scale.
        base = max(d, scale)
        s = s * (base // scale)**2 + block * (base // d)**2
        scale = base
    if not s:
        return 0.
    # The exact norm is sqrt(s) * 2**(-e). Choose the binary64 spacing
    # at that exponent, down to the minimum subnormal. For positive
    # integers m, ceil(sqrt(m)) = 1 + isqrt(m-1), including perfect squares.
    e = scale.bit_length() - 1
    spacing = max((s.bit_length()-1)//2 - e - 52, -1074)
    shift = e + spacing
    if shift < 0:
        units = 1 + math.isqrt((s << (-2*shift)) - 1)
    else:
        units = 1 + (math.isqrt(s - 1) >> shift)
    try:
        return math.ldexp(units, spacing)
    except OverflowError:
        raise ValueError("Non-finite difference in precision report.") from None
