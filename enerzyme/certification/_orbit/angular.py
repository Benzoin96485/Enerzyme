"""Amplitude-dependent bounds for a stored angular product."""

import numpy as np
from flint import arb

from .jets import (Jet, balls, bilinear_errors, dual_product, groups, hypot, matrix,
                   maximum, norm, spectral, tangent_sum)


def envelope(x, y, blocks, sizes):
    """Apply the three-index defect bound to norms per band and channel."""

    def radii(a):
        rows = np.split(a, np.cumsum(sizes)[:-1], axis=-2)
        return np.array([[norm(c) for c in row.reshape(-1, a.shape[-1]).T] for row in rows], dtype=object)

    a, b = radii(x), radii(y)
    return norm(((blocks @ b) * a).sum(axis=1))


def _circle(t):
    d = balls(np.eye(9))
    for i, j, m in ((3, 5, 1), (4, 6, 1), (7, 8, 2)):
        d[i, i] = d[j, j] = (m * t).cos_pi()
        d[i, j] = -(m * t).sin_pi()
        d[j, i] = -d[i, j]
    return d


class Fourier:
    """All nonconstant modes of a product with three legs of order <= 2."""

    def __init__(self, sampling, projection):
        # 13 points exactly resolve modes -6,...,+6. Arb encloses every
        # trigonometric constant and contraction, including the cancellation.
        ts = [arb(2 * k) / 13 for k in range(13)]
        basis = [[f(m * t) * 2 / 13 for t in ts] for m in range(1, 7) for f in (arb.cos_pi, arb.sin_pi)]
        tensors = []
        for t in ts:
            d = _circle(t)
            s, p = sampling @ d, d.T @ projection
            tensors.append(
                (matrix(p) * matrix((s[:, :, None] * s[:, None, :]).reshape(len(s), 81))).entries()
            )
        modes = matrix(np.array(basis, dtype=object)) * matrix(np.array(tensors, dtype=object))
        self.coefficients = matrix(np.array(modes.entries(), dtype=object).reshape(-1, 81))

    def bound(self, x, y, adjoint=None):
        pairs = x[:, :, None, :] * y[0, None, :, :]
        pairs[1:] += x[0, :, None, :] * y[1:, None, :, :]
        z = self.coefficients * matrix(pairs.transpose(1, 2, 0, 3).reshape(81, -1))
        modes = np.array(z.entries(), dtype=object).reshape(6, 2, 9, len(x), -1)
        if adjoint is not None:
            # Every channel of this edge sees one angle. Contract the
            # signed Fourier coefficients, including the moving adjoint.
            a = adjoint.transpose(1, 0, 2)
            terms = modes * a[:, :1]
            terms[:, :, :, 1:] += modes[:, :, :, :1] * a[:, 1:]
            modes = terms.sum(axis=(2, 4))[:, :, None, :, None]

        def relative(a):
            amplitudes = [hypot([norm(c), norm(s)]) for c, s in a]
            change = norm(a[:, 0].sum(axis=0)) + sum(amplitudes)
            return change, sum(k * b for k, b in enumerate(amplitudes, 1))

        radius, speed = relative(modes[:, :, :, 0])
        grad, _ = relative(modes[:, :, :, 1:])
        return radius, grad, speed


def _coefficient(z, x, y):
    """Cartesian jet of sum_c z_ic x_jc y_kc, with all signs retained."""
    pair = dual_product(x[:, :, None], y[:, None, :]).reshape(len(x), -1, x.shape[-1])
    value = matrix(z.reshape(-1, z.shape[-1])) * matrix(pair[0].T)
    a = np.array(value.entries(), dtype=object).reshape(len(x), 9, 81)
    j = matrix(pair[1:].reshape(-1, pair.shape[-1])) * matrix(z[0].T)
    a[1:] += np.array(j.entries(), dtype=object).reshape(-1, 81, 9).transpose(0, 2, 1)
    return a.reshape(len(x), 9, 9, 9)


def world_bound(terms, *, pair=False):
    """One tensor difference per distinct global table on the whole graph."""
    rows = (slice(1), slice(1, 4), slice(4, 9))
    r = g = arb(0)
    for blocks, a, _ in terms.values():
        parts = []
        for (i, j, k), size in np.ndenumerate(blocks):
            if j > k:
                continue
            b = a[:, rows[i], rows[j], rows[k]]
            if j != k:
                # Each product uses one sampling matrix on the two inputs.
                b = b + a[:, rows[i], rows[k], rows[j]].swapaxes(-1, -2)
                size = size.min(blocks[i, k, j])
            else:
                b = (b + b.swapaxes(-1, -2))/2
            r += size*norm(b[0])
            parts.append((size, b[1:]))
        g += tangent_sum(parts)
    if pair and (r != 0 or g != 0):
        from .euler import half_diameter

        joint = half_diameter(terms)
        if joint is not None:
            return r.min(joint[0]), g.min(joint[1])
    return r, g


def _moments(sizes, *tensors):
    """Per band and channel compute ||v||², ||v'||² and <v,v'>.

    Stacking both input factors uses their common perturbation ball.
    """
    groups = [np.split(t, np.cumsum(sizes)[:-1], axis=1) for t in tensors]
    rows = []
    for blocks in zip(*groups, strict=True):
        a = np.concatenate(blocks, axis=1)
        v, j = a[0], a[1:]
        rows.append(((v*v).sum(axis=0), (j*j).sum(axis=(0, 1)), (j*v).sum(axis=1).ravel()))
    return tuple(matrix(np.stack(series)) for series in zip(*rows, strict=True))


def _paired(z, inputs, sizes, blocks):
    """Gain of the mixed terms after pulling back the energy readout."""
    # For a channel, ||(z tensor v)'||² equals
    # ||z'||²||v||² + ||z||²||v'||² + 2 <z,z'>.<v,v'>.
    # Sum over channels with signs intact. Rows enumerate the output
    # band of z, columns the band of the fixed input factor.
    u, du, p = _moments(sizes, z)
    v, dv, q = inputs
    weights = blocks.transpose(1, 0, 2).reshape(len(sizes), -1)

    def gain(gram):
        # Sum over the two contracted bands. Stack disjoint free bands
        # in quadrature. The exchanged inputs have identical tensors.
        return norm(weights @ [x.abs_upper().sqrt() for x in gram.entries()])

    return gain(u*v), gain(du*v + u*dv + 2*(p*q))


class Product:
    """Channelwise bilinear product in the pulled-back coefficient basis."""

    def __init__(self, sampling, projection, bounds):
        self.s, self.p = matrix(sampling), matrix(projection)
        tensor = projection @ (sampling[:, :, None] * sampling[:, None, :]).reshape(len(sampling), -1)
        self.tensor = tensor.reshape(-1, sampling.shape[1])
        self.gain = spectral(matrix(tensor))
        self.scalar_gain = spectral(matrix(tensor[:, : sampling.shape[1]]))
        self.defect = arb(bounds["unit_value_bound"])
        self.speed = arb(bounds.get("unit_twist_bound", 0))
        self.series = Fourier(sampling, projection) if "unit_twist_bound" in bounds else None
        self.sizes = bounds["band_sizes"]
        self.blocks = balls(bounds["value_by_band"])
        self.table = None
        if self.series is None:
            entries = [*sampling.flat, *projection.flat]
            # Group only identical, exactly stored dyadics.
            self.table = (tuple(map(float, entries)) if all(v == arb(float(v)) for v in entries)
                          else object())

    def __call__(self, x, y, twist=None, *, fixed_pose=False, trace=False):
        return self._apply(x, y, twist, fixed_pose, trace, paired=False)

    def split(self, xy, twist=None, *, fixed_pose=False, trace=False):
        """Use the common Frobenius ball only for disjoint halves of one input."""
        if xy.v.ndim != 2 or xy.v.shape[0] != 9:
            raise ValueError("Expected nine spherical coefficients per channel.")
        width, odd = divmod(xy.v.shape[-1], 2)
        if not width or odd:
            raise ValueError("Expected an even nonempty pair of channel blocks.")
        x, y = xy.part(slice(width)), xy.part(slice(width, None))
        return self._apply(x, y, twist, fixed_pose, trace, paired=True)

    def _apply(self, x, y, twist, fixed_pose, trace, *, paired):
        if self.series is not None and twist is None:
            raise ValueError("a local product requires a frame speed")

        def transform(w, a):
            length, rows, channels = a.shape
            out = w * matrix(a.transpose(1, 0, 2).reshape(rows, -1))
            return np.array(out.entries(), dtype=object).reshape(-1, length, channels).transpose(1, 0, 2)

        u, v = transform(self.s, x.a), transform(self.s, y.a)
        a = u * v[:1]
        a[1:] += u[:1] * v[1:]
        channels = x.v.shape[-1]

        # The first coefficient is fixed by both actions. Keep its gain
        # separate, even when the rest of the features rotate.
        def fixed(b):
            return min(
                (self.gain * groups(b, channels)).upper(),
                (
                    self.scalar_gain * groups(b[..., :1, :], channels)
                    + self.gain * groups(b[..., 1:, :], channels)
                ).upper(),
            )

        u0, v0 = fixed(x.v), fixed(y.v)
        quad, dquad = x.r*y.r, x.g*y.r + x.r*y.g
        pair, tangent = bilinear_errors(x, y, groups(x.v, channels), groups(x.j, channels),
                                        groups(y.v, channels), groups(y.j, channels))
        if paired:
            # ||dx||^2+||dy||^2 <= r^2. Apply Cauchy-Schwarz also to
            # d(dx*dy) and to the two columns of the first variation.
            quad, dquad = x.r**2/2, x.r*x.g
            size = groups(np.stack([x.v, y.v]), channels)
            speed = groups(np.stack([x.j, y.j]), channels)
            pair, tangent = size*x.r + quad, size*x.g + speed*x.r + dquad
            # Symmetry in the input slots gives a 9 by 18 block per
            # channel. The rotated Jacobian also pays the table defect.
            blocks = np.concatenate([(self.tensor @ v).reshape(9, 9, -1) for v in (y.v, x.v)], 1)
            direct = maximum(spectral(matrix(b)) for b in blocks.transpose(2, 0, 1))
            first = hypot([u0, v0]).min(direct + self.defect*size)
            r = first*x.r + self.gain*quad
            g = first*x.g + hypot([fixed(x.j), fixed(y.j)])*x.r + self.gain*dquad
        else:
            r = u0*y.r + v0*x.r + self.gain*quad
            g = u0*y.g + v0*x.g + fixed(x.j)*y.r + fixed(y.j)*x.r + self.gain*dquad

        if fixed_pose:
            delta = extra = arb(0)
        elif self.series is not None:
            delta, extra, speed = self.series.bound(x.a, y.a)
            extra += twist * (speed + self.speed * pair)
        else:
            delta = envelope(x.v, y.v, self.blocks, self.sizes)
            extra = envelope(x.j, y.v, self.blocks, self.sizes) + envelope(x.v, y.j, self.blocks, self.sizes)
        gap = (u0 + self.gain * x.r) * y.gap + (v0 + self.gain * y.r) * x.gap
        out = Jet(transform(self.p, a), r + delta, g + extra, gap)
        if not trace or fixed_pose:
            return out

        def pullback(z):
            w = transform(self.p.transpose(), z)
            return tuple(transform(self.s.transpose(), dual_product(w, transform(self.s, t.a)))
                         for t in (y, x))

        def injection(z, shared):
            if self.series is not None:
                dv, dj, da = self.series.bound(x.a, y.a, z)
                return dv, dj + twist*da
            coeff = _coefficient(z, x.a, y.a)
            if self.table in shared:
                coeff += shared[self.table][1]
            shared[self.table] = self.blocks, coeff, self.tensor
            return arb(0), arb(0)

        # T_Q(x+dx,y+dy) - T(x,y). The linearization uses T at
        # the reference. Pay the change of tensor on all mixed terms.
        rv = self.gain*quad + self.defect*pair
        gv = self.gain*dquad + self.defect*tangent
        if self.series is not None:
            gv += twist*self.speed*pair
        kind = "local_grid" if self.series is not None else "world_grid"
        if not paired or (x.r == 0 and x.g == 0):
            return out.connect((x, y), pullback, (rv, gv), kind, injection)

        inputs = tuple(t.transpose() for t in _moments(self.sizes, y.a, x.a))

        def remainder(z):
            # Use the rotated product itself for the quadratic term.
            # A fixed orthogonal change of basis preserves its gain.
            slope, moving = _paired(z, inputs, self.sizes, self.blocks)
            a, b = groups(z[0], channels), groups(z[1:], channels)
            u = slope*x.r + self.gain*a*quad
            du = slope*x.g + moving*x.r + self.gain*(a*dquad+b*quad)
            if self.series is not None:
                du += twist*self.speed*pair*norm(z[0])
            t = norm(z[0])
            return u.min(t*rv), du.min(t*gv+norm(z[1:])*rv)

        return out.connect((x, y), pullback, remainder, kind, injection)
