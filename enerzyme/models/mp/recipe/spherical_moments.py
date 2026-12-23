"""Enclose polynomial integration errors of the actual signed Lebedev data.

Use probability surface measure on the unit sphere. The packaged coordinates
and weights are dyadic inputs. Only the directions are normalized. No
exactness, positivity or exact cancellation between orbits is assumed.
"""

from functools import lru_cache
from math import factorial

from flint import acb, arb, ctx


def _directions(points, weights):
    for row, weight in zip(points, weights, strict=True):
        x, y, z = (arb(float(v)) for v in row)
        r = (x*x + y*y + z*z).sqrt()
        w = arb(float(weight))
        if not (r.is_finite() and r > 0 and w.is_finite()):
            raise ValueError("Expected finite weights and nonzero Lebedev directions.")
        yield x/r, y/r, z/r, w


def _residual(rule, degree):
    """Norm of the moment discrepancies in a probability-orthonormal basis.

    Compute (x+iy)^m P_l^(m)(z) by the associated Legendre recurrence
    without a polar denominator. Conjugate orders contribute equally.
    """
    sums = [[acb(0) for _ in range(ell+1)] for ell in range(degree+1)]
    sums[0][0] = acb(-1)
    for x, y, z, w in rule:
        transverse = acb(x, y)
        diagonal = acb(w)
        for m in range(degree+1):
            sums[m][m] += diagonal
            last, current = acb(0), diagonal
            for ell in range(m+1, degree+1):
                last, current = current, ((2*ell-1)*z*current - (ell+m-1)*last)/(ell-m)
                sums[ell][m] += current
            diagonal *= (2*m+1)*transverse

    square = arb(0)
    for ell, row in enumerate(sums):
        for m, value in enumerate(row):
            scale = (2*ell+1)*factorial(ell-m)*(2 if m else 1)
            square += abs(value).abs_upper()**2 * scale / factorial(ell+m)
    return square.sqrt().upper()


@lru_cache(maxsize=6)
def _enclose(count, bits):
    from ..equivariant.s2.lebedev import LEBEDEV_PRECISION_TO_NPOINTS, load_lebedev_rule

    orders = {n: t for t, n in LEBEDEV_PRECISION_TO_NPOINTS.items()}
    if count not in orders:
        raise ValueError("Unsupported Lebedev point count.")
    with ctx.workprec(bits):
        t = orders[count]
        rule = tuple(_directions(*load_lebedev_rule(t)))
        if len(rule) != count:
            raise ValueError("Unexpected Lebedev rule size.")
        mass = sum(abs(w) for *_, w in rule)
        negative = sum((-w for *_, w in rule if w < 0), arb(0))
        if not mass > 0:
            raise ValueError("Expected nonzero quadrature mass.")
        # A shorter comparator is still valid on denser rules. Computing
        # moments even through four handles the six-point rule too.
        limit = min(26, max(4, t-1))
        return rule, mass, negative, limit, _residual(rule, limit)


def comparison(count):
    """Return normalized nodes, variation, negative mass, degree and defect."""
    return _enclose(count, max(ctx.prec, 128))
