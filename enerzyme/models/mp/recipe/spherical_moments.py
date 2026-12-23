"""Enclose polynomial integration errors of signed Lebedev comparison rules.

Construct a comparator with exact signed-permutation symmetry when possible.
Its complete distance from both stored matrices is charged in spherical_silu.
No polynomial exactness, positivity or symmetry of stored data is assumed.
"""

from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from math import factorial, prod

from flint import acb, arb, ctx


def _directions(points, weights):
    for row, weight in zip(points, weights, strict=True):
        x, y, z = (arb(float(v)) for v in row)
        r = (x*x + y*y + z*z).sqrt()
        w = arb(float(weight))
        if not (r.is_finite() and r > 0 and w.is_finite()):
            raise ValueError("Expected finite weights and nonzero Lebedev directions.")
        yield x/r, y/r, z/r, w


def _full_moments(rule, degree):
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

    return _norms(sums)


def _norms(sums):
    square, result = arb(0), []
    shells = []
    for ell, row in enumerate(sums):
        band = arb(0)
        for m, value in enumerate(row):
            scale = (2*ell+1)*factorial(ell-m)*(2 if m else 1)
            band += abs(value).abs_upper()**2 * scale / factorial(ell+m)
        square += band
        shells.append(band.upper())
        result.append(square.sqrt().upper())
    return tuple(result), tuple(shells)


def residuals(rule, degree):
    return _full_moments(rule, degree)[0]


def _orbits(rule):
    """Reconstruct exact orbits in input order, with one weight per orbit.

    Rounding only proposes labels. Check a bijection with all signed
    permutations and average equal coordinates *before* normalization.
    Unrecognized layouts can always use the direct recurrence.
    """
    groups = defaultdict(list)
    for i, (x, y, z, w) in enumerate(rule):
        labels = tuple(round(float(v), 10) for v in (x, y, z))
        groups[tuple(sorted(map(abs, labels)))].append((i, labels))
    nodes, orbits = [None]*len(rule), []
    for key, rows in groups.items():
        counts = Counter(key)
        size = (2**(3-key.count(0)))*6 // prod(factorial(n) for n in counts.values())
        if not any(key) or len(rows) != size or len({q for _, q in rows}) != size:
            return None
        sums = dict.fromkeys(key, arb(0))
        mass = arb(0)
        for i, labels in rows:
            mass += rule[i][3]
            for j, label in enumerate(labels):
                sums[abs(label)] += abs(rule[i][j])
        a = {k: sums[k]/n if k else arb(0) for k, n in counts.items()}
        r = sum(a[k]**2 for k in key).sqrt()
        if not r > 0:
            return None
        a = {k: v/r for k, v in a.items()}
        orbits.append((*(a[k] for k in key), mass))
        for i, labels in rows:
            xyz = tuple(a[abs(k)] if k >= 0 else -a[-k] for k in labels)
            nodes[i] = (*xyz, mass/size)
    return tuple(nodes), orbits


def _symmetric_moments(orbits, degree):
    """One real recurrence per cyclic ordering, including repeated axes.

    Reflections remove imaginary parts and odd degrees. Quarter turns
    about z kill every order except multiples of four. The real moments
    left are invariant under x <-> y. Averaging the three choices of z
    therefore counts every signed permutation with equal multiplicity.
    """
    sums = [[arb(0) for _ in range(ell+1)] for ell in range(degree+1)]
    sums[0][0] = arb(-1)
    for a, b, c, mass in orbits:
        for x, y, z in ((a, b, c), (b, c, a), (c, a, b)):
            step = acb(x, y)**4
            diagonal = acb(mass/3)
            for m in range(0, degree+1, 4):
                last, current = arb(0), diagonal.real
                sums[m][m] += current
                for ell in range(m+1, degree+1):
                    last, current = current, ((2*ell-1)*z*current - (ell+m-1)*last)/(ell-m)
                    if ell % 2 == 0:
                        sums[ell][m] += current
                diagonal *= prod(range(2*m+1, 2*m+8, 2))*step
    return _norms(sums)


@dataclass(frozen=True)
class Rule:
    nodes: tuple
    mass: arb
    negative: arb
    residuals: tuple
    squares: tuple
    reference: str

    @property
    def degree(self):
        return len(self.residuals) - 1


@lru_cache(maxsize=6)
def _enclose(count, bits):
    from ..equivariant.s2.lebedev import LEBEDEV_PRECISION_TO_NPOINTS, load_lebedev_rule

    orders = {n: t for t, n in LEBEDEV_PRECISION_TO_NPOINTS.items()}
    if count not in orders:
        raise ValueError("Unsupported Lebedev point count.")
    # Projected degrees are even. The six-point rule still needs the
    # fourth moments for a linear comparison and the two Gram estimates.
    limit = max(4, orders[count]-1)
    # Guard the Legendre recurrence near the poles. The result remains
    # an enclosure even if cancellation consumes the extra precision.
    with ctx.workprec(max(bits, 128 + 2*limit)):
        rule = tuple(_directions(*load_lebedev_rule(orders[count])))
        if len(rule) != count:
            raise ValueError("Unexpected Lebedev rule size.")
        packed = _orbits(rule)
        if packed is None:
            errors, squares = _full_moments(rule, limit)
            reference = "normalized"
        else:
            rule, orbits = packed
            errors, squares = _symmetric_moments(orbits, limit)
            reference = "signed_permutations"
        mass = sum(abs(w) for *_, w in rule)
        negative = sum((-w for *_, w in rule if w < 0), arb(0))
        if not mass > 0:
            raise ValueError("Expected nonzero quadrature mass.")
        return Rule(rule, mass, negative, errors, squares, reference)


def comparison(count):
    """Enclose all relevant even degrees once per rule and precision."""
    return _enclose(count, max(ctx.prec, 128))
