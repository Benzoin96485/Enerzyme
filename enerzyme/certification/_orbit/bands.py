"""Signed degree-wise transport of the perturbation of a normalized residual.

At the reference coordinates freeze one channel map per degree and one
vector h. Carry the same scalar beta = d/d_new - 1 across all branches.

    delta y    = A delta x    + h beta    + e
    delta y'   = A delta x'   + h beta'   + f

Primes denote *all* coordinate tangents. The bounds on e and f include
the drift of every frozen map. Matrices act on the right of row vectors.
The full signed tensor can thus pass through an FFN and reunite with
the residual without materializing a Cartesian-by-channel Jacobian.
"""

from dataclasses import dataclass

import numpy as np
from flint import arb

from .jets import hypot, matrix, maximum, norm, spectral, zeros


def _eye(n):
    m = zeros((n, n))
    np.fill_diagonal(m, arb(1))
    return m


def _apply(a, maps):
    if a.ndim == 1:
        return np.asarray((matrix(a[None, :])*maps[0]).entries(), dtype=object)
    return np.concatenate([
        np.asarray((matrix(a[k*k:(k+1)**2])*w).tolist(), dtype=object)
        for k, w in enumerate(maps)
    ])


@dataclass
class _Domain:
    x: object
    beta: arb
    tangent: arb
    ell: np.ndarray
    residual: arb
    drift: arb


@dataclass
class Bands:
    domain: _Domain
    maps: tuple
    h: np.ndarray
    r: arb
    g: arb
    gains: tuple

    @classmethod
    def build(cls, domain, maps, h, r, g):
        return cls(domain, maps, h, r.upper(), g.upper(), tuple(spectral(w) for w in maps))

    def bound(self, weights=None):
        x = self.domain.x
        if weights is None:
            op, hv, tail = maximum(self.gains), norm(self.h), arb(1)
            weighted = self.h
        else:
            scale = [w.sqrt() for w in weights[:, 0]]
            op = maximum(maximum(scale[k*k:(k+1)**2])*w for k, w in enumerate(self.gains))
            hv = norm(self.h*np.asarray(scale, dtype=object)[:, None])
            tail = maximum(scale)
            weighted = weights*self.h
        r = op*x.r + hv*self.domain.beta
        g = op*x.g + hv*self.domain.tangent
        if hv > 0 and (x.r > 0 or x.g > 0):
            # The common scalar is beta = -ell.T @ delta x + rem.
            # In the weighted Gram matrix this adds ell v.T + v ell.T,
            # v = ||h||_W^2 ell/2 - A.T W h. Its largest eigenvalue is
            # at most ell.T v + ||ell|| ||v||, including a rank drop.
            mu = _apply(weighted, tuple(a.transpose() for a in self.maps))
            if self.h.ndim == 1:
                full = zeros(x.v.shape)
                full[0] = mu
                mu = full
            ell = self.domain.ell
            v = ell*(hv**2/2) - mu
            correction = ((ell*v).sum()+norm(ell)*norm(v)).upper()
            gain = (op**2+correction).upper().sqrt()
            r = r.min(gain*x.r + hv*self.domain.residual)
            g = g.min(gain*x.g + hv*self.domain.drift)
            # Another bound keeps the cross term but uses the direct
            # projected estimates of beta and its coordinate derivative.
            cross = norm(mu)

            def combine(delta, b):
                return ((op*delta)**2 + 2*cross*delta*b + (hv*b)**2).upper().sqrt()

            r = r.min(combine(x.r, self.domain.beta))
            g = g.min(combine(x.g, self.domain.tangent))
        return (r+tail*self.r).upper(), (g+tail*self.g).upper()

    def attach(self, out):
        r, g = self.bound()
        out.r = out.r.min(r).upper()
        out.g = out.g.min(g).upper()
        out.bands = self
        return out

    def linear(self, maps, gain, extra_r=arb(0), extra_g=arb(0)):
        return Bands.build(self.domain, tuple(a*b for a, b in zip(self.maps, maps, strict=True)),
                           _apply(self.h, maps), gain*self.r + extra_r, gain*self.g + extra_g)

    def diagonal(self, slope, extra_r, extra_g):
        # A channel diagonal acts on each magnetic component in the same way.
        maps = tuple(matrix(np.asarray(a.tolist(), dtype=object)*slope) for a in self.maps)
        gain = maximum(slope)
        return Bands.build(self.domain, maps, self.h*slope, gain*self.r + extra_r, gain*self.g + extra_g)

    def scalar(self):
        return Bands(self.domain, self.maps[:1], self.h[0], self.r, self.g, self.gains[:1])

    def seed(self):
        h = zeros((9, self.h.size))
        h[0] = self.h
        zero = matrix(zeros((self.maps[0].nrows(), self.h.size)))
        return Bands(self.domain, self.maps+(zero, zero), h, self.r, self.g, self.gains+(arb(0), arb(0)))

    def replace_scalar(self, y):
        h = self.h.copy()
        h[0] = y.h
        return Bands(self.domain, y.maps+self.maps[1:], h, hypot([self.r, y.r]), hypot([self.g, y.g]),
                     y.gains+self.gains[1:])


def normalized(x, gain, d, inv_speed, unit, rv, gv, b, db, out, ell, c, dc):
    """Initialize at a degree-two normalization with centered scalar channels."""
    if (x.v.ndim != 2 or x.v.shape[0] != 9 or gain.shape != x.v.shape
            or any(not all(a == b for a, b in zip(row, gain[i], strict=True))
                   for i, j in ((1, 4), (4, 9)) for row in gain[i+1:j])):
        return out
    n = gain.shape[1]
    eye = _eye(n)
    maps = tuple(matrix(((eye - arb(1)/n) if i == 0 else eye)*gain[i]/d) for i in (0, 1, 4))
    gains = tuple(maximum(gain[i])/d for i in (0, 1, 4))
    cap = maximum(gain.flat)
    # eta = C delta x / d. The error in A delta x + h beta is
    # G eta beta. For its derivative add the two frozen-map drifts.
    r = cap*rv*b
    g = cap*(inv_speed*x.r + gv*b + rv*db) + norm(gain*unit[1:])*b
    domain = _Domain(x, b, db, ell[0], c, dc+norm(ell[1:])*x.r)
    return Bands(domain, maps, gain*unit[0], r, g, gains).attach(out)


def residual(x, y, out):
    """Match common inputs by identity. Fall back to an unstructured summand."""
    for a, b in ((x, y), (y, x)):
        t = a.bands
        if t is not None and t.domain.x is b:
            eye = matrix(_eye(b.v.shape[-1]))
            return Bands.build(t.domain, tuple(w+eye for w in t.maps), t.h, t.r, t.g).attach(out)
    u, v = x.bands, y.bands
    if u is not None and v is not None:
        if u.domain is v.domain:
            maps = tuple(a+b for a, b in zip(u.maps, v.maps, strict=True))
            return Bands.build(u.domain, maps, u.h+v.h, u.r+v.r, u.g+v.g).attach(out)
        return out
    t, other = (u, y) if u is not None else (v, x)
    return Bands(t.domain, t.maps, t.h, t.r+other.r, t.g+other.g, t.gains).attach(out)
