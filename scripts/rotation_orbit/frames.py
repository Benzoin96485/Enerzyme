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


class Frame:
    """Reference rotation and uniform JD error in a common moving frame."""

    def __init__(self, v, residual):
        length = (v[0] @ v[0]).sqrt()
        if not length > 1e-8:
            raise ValueError("edge is in the frame normalization clamp")
        axis = _unit(v)
        magnitudes = [abs(z) for z in v[0]]
        helper = min(range(3), key=lambda i: magnitudes[i].upper())
        if not all(magnitudes[helper] <= t for t in magnitudes):
            raise ValueError("unable to certify the least aligned axis")
        h = balls(np.eye(3)[helper])
        first = _unit(np.cross(axis, h))
        third = np.cross(first, axis[0])
        third[1:] += np.cross(first[0], axis[1:])
        r = np.stack([first, axis, third], 1)
        w = zeros((len(v), 9, 9))
        w[0, 0, 0] = arb(1)
        w[:, 1:4, 1:4] = r
        w[:, 4:, 4:] = _degree_two(r, _basis())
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
        r = x.r + self.error * (norm(x.v) + x.r)
        g = x.g + self.speed * x.r + self.error * (norm(x.j) + x.g) + self.d_error * (norm(x.v) + x.r)
        # Frame derivatives cancel between programs at a common pose.
        return Jet(a, r, g, (1 + self.error) * x.gap)
