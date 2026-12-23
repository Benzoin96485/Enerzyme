"""Exact arithmetic on the binary values stored in model tensors."""

from fractions import Fraction


def integers(values):
    """Express a nonempty sequence over its largest power-of-two denominator."""
    pairs = [float(x).as_integer_ratio() for x in values]
    denominator = max(q for _, q in pairs)
    return [p * (denominator // q) for p, q in pairs], denominator


def squared_gap_exceeds(x, y, limit):
    """Compare a squared Euclidean distance without rounding the gap or norm."""
    if len(x) != len(y):
        raise ValueError("Expected matching vector lengths.")
    total = 0
    # Use one rational per block, retaining early exit on long force vectors.
    for start in range(0, len(x), 64):
        left = x[start:start+64]
        values, d = integers(left + y[start:start+64])
        n = len(left)
        total += Fraction(sum((a-b)**2 for a, b in zip(values[:n], values[n:], strict=True)), d*d)
        if total > limit:
            return True
    return False
