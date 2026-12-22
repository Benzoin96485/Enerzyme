"""Amplitude-dependent bounds for a stored angular product."""

import numpy as np
from flint import arb

from .jets import Jet, balls, groups, hypot, matrix, norm, spectral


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

    def bound(self, x, y):
        pairs = x[:, :, None, :] * y[0, None, :, :]
        pairs[1:] += x[0, :, None, :] * y[1:, None, :, :]
        z = self.coefficients * matrix(pairs.transpose(1, 2, 0, 3).reshape(81, -1))
        modes = np.array(z.entries(), dtype=object).reshape(6, 2, 9, len(x), -1)

        def relative(a):
            amplitudes = [hypot([norm(c), norm(s)]) for c, s in a]
            change = norm(a[:, 0].sum(axis=0)) + sum(amplitudes)
            return change, sum(k * b for k, b in enumerate(amplitudes, 1))

        radius, speed = relative(modes[:, :, :, 0])
        grad, _ = relative(modes[:, :, :, 1:])
        return radius, grad, speed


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

    def __call__(self, x, y, twist=None, *, fixed_pose=False):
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
        r = u0 * y.r + v0 * x.r + self.gain * x.r * y.r
        g = u0 * y.g + v0 * x.g + fixed(x.j) * y.r + fixed(y.j) * x.r + self.gain * (x.g * y.r + x.r * y.g)

        if fixed_pose:
            delta = extra = arb(0)
        elif self.series is not None:
            delta, extra, speed = self.series.bound(x.a, y.a)
            pair_error = groups(x.v, channels) * y.r + groups(y.v, channels) * x.r + x.r * y.r
            extra += twist * (speed + self.speed * pair_error)
        else:
            delta = envelope(x.v, y.v, self.blocks, self.sizes)
            extra = envelope(x.j, y.v, self.blocks, self.sizes) + envelope(x.v, y.j, self.blocks, self.sizes)
        gap = (u0 + self.gain * x.r) * y.gap + (v0 + self.gain * y.r) * x.gap
        return Jet(transform(self.p, a), r + delta, g + extra, gap)
