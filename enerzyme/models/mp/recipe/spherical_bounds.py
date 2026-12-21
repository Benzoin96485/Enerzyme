"""Deterministic bounds for spherical products and quaternion frames.

Treat the stored dyadics as exact constants, independent of any ideal
quadrature rule. No bound here includes arithmetic in a forward or backward
kernel. See the recipe symmetry guide for the generator argument.
"""

from fractions import Fraction
from itertools import product
from math import inf, isfinite, isqrt, nextafter


def quaternion_frame_bound(min_length):
    """Cartesian frame residuals before the Wigner lift on one smooth branch.

    For either shipped quaternion chart with epsilon 1e-7, one or two
    squared length guards, and at most two quaternion normalizations after
    blending. The optional axial roll is fixed. Derivatives are with
    respect to the chart's input vector. See the guide for the proof.
    """
    if type(min_length) not in (float, int) or not 0 < min_length < inf:
        raise ValueError("Expected a finite positive minimum quaternion input length.")
    r = Fraction(min_length)
    e2 = Fraction(1, 10**14)  # also bounds the squared binary64 literal
    delta = min(1, e2 / r**2)

    def upward(x):
        try:
            value = float(x)
        except OverflowError as error:
            raise ValueError("Quaternion bound exceeds binary64 range.") from error
        if value < x:
            value = nextafter(value, inf)
        if not isfinite(value):
            raise ValueError("Quaternion bound exceeds binary64 range.")
        return value

    # The aligned blend has norm >= 1/3. For its normalized quaternion
    # q the axis intertwining residual is <= 30 delta, its scaled
    # derivative <= 2691 delta and 1-|q|^2 <= 10 epsilon^2.
    return dict(scope="cartesian_frame", min_length=min_length, epsilon=1e-7,
                alignment=upward(min(2, 30*delta + 20*e2)), orthogonality=upward(40*e2),
                alignment_jacobian=upward((4000*delta + 1500*e2)/r),
                orthogonality_jacobian=upward(10000*e2/r), frame_speed=upward(79/r))


def _integers(matrix):
    rows = [[float(v).as_integer_ratio() for v in row] for row in matrix.detach().cpu().tolist()]
    denominator = max(q for row in rows for _, q in row)
    return [[n * (denominator // q) for n, q in row] for row in rows], denominator


def _product(sampling, projection):
    # A_abc = sum_g P_ag S_gb S_gc. All denominators are powers of two.
    s, ds = _integers(sampling.T)
    p, dp = _integers(projection)
    d = len(s)
    tensor = [0] * (d**3)
    for b, row in enumerate(s):
        for c in range(b + 1):
            pair = [x * y for x, y in zip(row, s[c], strict=True)]
            for a, col in enumerate(p):
                v = sum(x * y for x, y in zip(col, pair, strict=True))
                tensor[(a * d + b) * d + c] = tensor[(a * d + c) * d + b] = v
    return tensor, dp * ds**2


_SCALE = 1 << 96


def _generators(lmax, mmax):
    """Sparse skew generators in real e3nn order. None selects a full world sphere."""
    local = mmax is not None
    if local:
        # CoefficientMappingModule.to_m stores each order's positive rows,
        # followed by its negative rows, with increasing degree in each group.
        layout = [(ell, k) for m in range(mmax + 1) for k in ((m, -m) if m else (0,)) for ell in range(m, lmax + 1)]
    else:
        layout = [(ell, m) for ell in range(lmax + 1) for m in range(-ell, ell + 1)]
    index = {key: i for i, key in enumerate(layout)}
    axes = [[[] for _ in layout] for _ in range(1 if local else 3)]

    def pair(axis, ell, dest, src, sign, square):
        # sign * sqrt(square) / 2, rounded toward zero with a one-unit
        # enclosure for irrational entries. Integral order pairs are exact.
        radicand = square * (_SCALE // 2)**2
        root = isqrt(radicand)
        err = int(root * root != radicand)
        i, j = index[ell, dest], index[ell, src]
        axes[axis][i].append((j, sign * root, err))
        axes[axis][j].append((i, -sign * root, err))

    for ell in range(1, lmax + 1):
        for m in range(1, (min(mmax, ell) if local else ell) + 1):
            pair(0, ell, -m, m, 1, 4 * m**2)  # y, the bond axis
        if local:
            continue
        # x and z from adjacent-order ladder coefficients in the real basis.
        pair(1, ell, 1, 0, 1, 2 * ell * (ell + 1))
        pair(2, ell, -1, 0, -1, 2 * ell * (ell + 1))
        for m in range(1, ell):
            square = (ell - m) * (ell + m + 1)
            for sign in (1, -1):
                pair(1, ell, sign * (m + 1), sign * m, 1, square)
                pair(2, ell, -sign * (m + 1), sign * m, -sign, square)
    return axes


def _generator(tensor, radii, axis):
    # Orthogonal input actions identify covectors with vectors. The generator
    # of the tensor action is the sum of the generators on its three legs.
    d = len(axis)
    strides = (d*d, d, 1)
    centers, errors = [], []
    for pos, indices in enumerate(product(range(d), repeat=3)):
        value = error = 0
        for index, stride in zip(indices, strides, strict=True):
            for j, factor, eps in axis[index]:
                k = pos + (j - index) * stride
                value += tensor[k] * factor
                error += abs(factor) * radii[k] + (abs(tensor[k]) + radii[k]) * eps
        center, remainder = divmod(value, _SCALE)
        centers.append(center)
        errors.append((error + remainder + _SCALE - 1) // _SCALE)
    return centers, errors


def _residual_squares(tensor, axes, degree):
    """Enclose the distance to the invariant subspace by a Casimir polynomial.

    On each nontrivial frequency j, -sum_i G_i^2 has eigenvalue j^2 on
    the circle and j(j+1) on the sphere. Acting on three legs adds at
    most their three bands. Each factor kills one nontrivial subspace.
    """
    start = [x * _SCALE for x in tensor]
    current, radii = start.copy(), [0] * len(start)
    for j in range(3 * degree, 0, -1):
        eigenvalue = j*j if len(axes) == 1 else j*(j+1)
        total, errors = [0] * len(start), [0] * len(start)
        for axis in axes:
            delta, uncertainty = _generator(*_generator(current, radii, axis), axis)
            for k in range(len(total)):
                total[k] += delta[k]
                errors[k] += uncertainty[k]
        # Apply I + sum_i G_i^2 / eigenvalue, enclosing division errors.
        for k in range(len(total)):
            center, remainder = divmod(total[k], eigenvalue)
            current[k] += center
            radii[k] += (errors[k] + remainder + eigenvalue - 1) // eigenvalue
    return [(abs(x - y) + e)**2 for x, y, e in zip(start, current, radii, strict=True)]


def _upper(numerator, denominator):
    # Outward-round the square root, then round the rational endpoint upward.
    root = isqrt(numerator)
    x = Fraction(root + (root * root != numerator), denominator)
    f = float(x)
    return nextafter(f, inf) if f < x else f


def _block_norms(squares, scale, sizes):
    # Each group is invariant under the action. Restricting the three legs
    # therefore commutes with Haar projection and with differentiation.
    groups = [k for k, n in enumerate(sizes) for _ in range(n)]
    indices = range(len(sizes))
    out = [[[0 for _ in indices] for _ in indices] for _ in indices]
    for (i, j, k), value in zip(product(groups, repeat=3), squares, strict=True):
        out[i][j][k] += value
    return [[[_upper(v*_SCALE**2, scale*_SCALE) for v in row] for row in plane] for plane in out]


def product_bound(sampling, projection, lmax, mmax=None, *, by_band=False):
    """Bound P((Sx)*(Sy)) for ||x||, ||y|| <= 1, before any learned channel maps."""
    axes = _generators(lmax, mmax)
    if sampling.ndim != 2 or projection.shape != sampling.T.shape or sampling.size(1) != len(axes[0]):
        raise ValueError("spherical product tables do not match the coefficient layout")
    tensor, denominator = _product(sampling, projection)
    errors = _residual_squares(tensor, axes, lmax if mmax is None else mmax)
    error2 = sum(errors)
    # Compare both orientations to the same exactly intertwining product.
    scale = denominator * _SCALE
    result = dict(scope="bilinear_product", group="SO(3)" if mmax is None else "SO(2)",
                  sampling_dtype=str(sampling.dtype), projection_dtype=str(projection.dtype),
                  unit_value_bound=_upper(4 * error2, scale), unit_jacobian_bound=_upper(8 * error2, scale))
    if mmax is None:
        # Natural world parity multiplies each tensor entry by (-1)^(la+lb+lc).
        # In a local frame inversion also acts on the transverse axes.
        parity = [isqrt(i) % 2 for i in range(len(axes[0]))]
        odd2 = sum(v*v for v, p in zip(tensor, product(parity, repeat=3), strict=True) if sum(p) % 2)
        result.update(unit_inversion_bound=_upper(4 * odd2, denominator),
                      unit_inversion_jacobian_bound=_upper(8 * odd2, denominator))
    else:
        # In a moving edge frame the relative SO(2) angle also depends on
        # positions. The speed of the tensor orbit is constant along the
        # circle. All order generators are integral, so this step is exact.
        tangent, _ = _generator(tensor, [0] * len(tensor), axes[0])
        speed2 = sum(v * v for v in tangent)
        result.update(unit_twist_bound=_upper(speed2 * _SCALE**2, scale))
    if by_band:
        if mmax is None:
            sizes = [2*i+1 for i in range(lmax+1)]
        else:
            sizes = [lmax+1] + [2*(lmax+1-i) for i in range(1, mmax+1)]
            result["twist_by_band"] = _block_norms([v*v for v in tangent], denominator, sizes)
        result["band_sizes"] = sizes
        result["value_by_band"] = _block_norms([4*v for v in errors], scale, sizes)
    return result
