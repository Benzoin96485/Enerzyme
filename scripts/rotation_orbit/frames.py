"""Pull all edge frames back to the reference pose, through degree two."""

import numpy as np
from flint import arb

from .jets import Jet, balls, norm, zeros


def _unit(x):
    u, j = x[0], x[1:]
    length = (u @ u).sqrt()
    v = u / length
    return np.vstack([v, (j - (j @ v)[:, None] * v) / length])


def _basis():
    # Frobenius-orthonormal symmetric traceless tensors in real e3nn order.
    t = zeros((5, 3, 3))
    for k, i, j in ((0, 0, 2), (1, 0, 1), (3, 1, 2)):
        t[k, i, j] = t[k, j, i] = arb(2).sqrt() / 2
    t[2] = np.diag(balls([-1, 2, -1])) / arb(6).sqrt()
    t[4] = np.diag(balls([-1, 0, 1])) / arb(2).sqrt()
    return t


def _degree_two(r, t):
    # T_i : R T_j R^T, differentiated by the product rule.
    b = r[0] @ t @ r[0].T
    j = r[1:, None] @ t @ r[0].T
    values = np.concatenate([b[None], j + j.swapaxes(-2, -1)])
    return t.reshape(5, 9) @ values.reshape(len(r), 5, 9).swapaxes(-2, -1)


def jd_residual(j1, j2):
    """Uniform spectral error of a JD product in either Euler chart."""
    if not np.array_equal(j1, [[0, -1, 0], [-1, 0, 0], [0, 0, 1]]):
        raise ValueError("unexpected degree-one chart transform")
    a = zeros((5, 5))
    a[0, 3] = a[3, 0] = arb(-1)
    a[1, 1] = arb(1)
    a[2, 2], a[4, 4] = -arb(1) / 2, arb(1) / 2
    a[2, 4] = a[4, 2] = -arb(3).sqrt() / 2
    delta = norm(balls(j2) - a)
    return 3 * delta * (1 + delta) ** 2


def _product(a, b):
    out = a*b[0]
    out[1:] += a[0]*b[1:]
    return out


def _z_block(degree, cos, sin):
    """Integer angle harmonics through degree two on a regular chart."""
    w = zeros((len(cos), 2*degree+1, 2*degree+1))
    w[0, degree, degree] = arb(1)
    for m in range(1, degree+1):
        if m == 2:
            cos, sin = _product(cos, cos)-_product(sin, sin), 2*_product(cos, sin)
        i, j = degree-m, degree+m
        w[:, i, i] = w[:, j, j] = cos
        w[:, i, j], w[:, j, i] = sin, -sin
    return w


def stored_wigner(r, tables):
    """Replay the stored J factors on a specified pose without inverse angles."""
    axis = abs(r[0, 1, 1])
    swapped = axis > arb(.95)
    if not swapped and not axis <= arb(.95):
        raise ValueError("Unable to decide the Wigner chart.")
    if swapped:
        r = np.stack([r[:, 1], r[:, 0], -r[:, 2]], axis=1)
    # Column one is already unit length, including the frame derivative.
    # alpha = atan2(x,z), beta = acos(y). Keep sine and cosine together.
    x, y, z = r[:, :, 1].T
    ca, sa = _unit(np.stack([z, x], axis=1)).T
    sb = _product(ca, z)+_product(sa, x)
    if not sb[0] > 0:
        raise ValueError("Singular Wigner chart.")
    cg, sg = [_product(ca, r[:, 0, j])-_product(sa, r[:, 2, j]) for j in (0, 2)]
    w = zeros((len(r), 9, 9))
    w[0, 0, 0] = arb(1)
    for ell in (1, 2):
        j = tables[ell-1]
        block = _z_block(ell, ca, sa)
        for c, s in ((y, sb), (cg, sg)):
            t = _z_block(ell, c, s)
            block = block @ j
            first = block[0] @ t[1:]
            block = block @ t[0]
            block[1:] += first
        if swapped:
            block = (-1)**ell * j @ block
        rows = slice(ell*ell, (ell+1)**2)
        w[:, rows, rows] = block
    return w


class Frame:
    """Reference rotation and uniform JD error in a common moving frame."""

    def __init__(self, v, residual, *, tables=None):
        length = (v[0] @ v[0]).sqrt()
        if not length > 1e-8:
            raise ValueError("edge is in the frame normalization clamp")
        axis = _unit(v)
        magnitudes = [abs(z) for z in v[0]]
        helper = min(range(3), key=lambda i: magnitudes[i].upper())
        if not all(i == helper or magnitudes[helper] <= t for i, t in enumerate(magnitudes)):
            raise ValueError("unable to certify the least aligned axis")
        h = balls(np.eye(3)[helper])
        first = _unit(np.cross(axis, h))
        third = np.cross(first, axis[0])
        third[1:] += np.cross(first[0], axis[1:])
        r = np.stack([first, axis, third], 1)
        if tables is None:
            w = zeros((len(v), 9, 9))
            w[0, 0, 0] = arb(1)
            w[:, 1:4, 1:4] = r
            w[:, 4:, 4:] = _degree_two(r, _basis())
        else:
            w = stored_wigner(r, tables)
            residual = arb(0)
        self.w = w[:, [0, 2, 6, 3, 7, 1, 5, 8, 4], :]
        self.error = residual
        # For a relative SO(2) action only the two spins around the edge
        # remain. Each spin has Cartesian gradient norm at most 1/r.
        self.twist = 2 / length
        self.speed = 2 * arb(5).sqrt() / length
        # The implementation switches charts at |cos(beta)| > .95,
        # so both outside angles have speed <= 4 times the frame speed.
        self.d_error = residual * (9 * self.speed + 2 * self.twist)

    def apply(self, x, *, inverse=False):
        w = self.w.swapaxes(-1, -2) if inverse else self.w
        a = w[0] @ x.a
        a[1:] += w[1:] @ x.v
        dr = self.error * (norm(x.v) + x.r)
        dg = self.error * (norm(x.j) + x.g) + self.d_error * (norm(x.v) + x.r)
        r = x.r + dr
        g = x.g + self.speed * x.r + dg
        # Frame derivatives cancel between programs at a common pose.
        def pullback(z):
            t = w.swapaxes(-1, -2)
            y = t[0] @ z
            y[1:] += t[1:] @ z[0]
            return (y,)

        return Jet(a, r, g, (1 + self.error) * x.gap).connect((x,), pullback, (dr, dg), "frame")
