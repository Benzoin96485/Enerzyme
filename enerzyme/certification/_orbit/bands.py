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

from .jets import hypot, matrix, maximum, norm, spectral, tangent_gain, zeros


def _eye(n):
    m = zeros((n, n))
    np.fill_diagonal(m, arb(1))
    return m


def _rank_gain(a, b, maps, op, correction, weights):
    """Bound A^T A + a b^T + b a^T by three resolvent moments.

    For s > M >= ||A||^2 put R = (sI-A^T A)^-1. It suffices that
    a^T R b + sqrt((a^T R a)(b^T R b)) <= 1. The guide derives a
    positive polynomial majorant. A failed test keeps the previous
    upper bound, even if the scalar search never finds a better one.
    """
    limit = (op**2).upper()
    low, high = limit, (limit+correction).upper()
    if not (high > low and correction > limit/500):
        return high.sqrt()
    if weights is not None:
        scale = np.array([w.sqrt() for w in weights[:, 0]], dtype=object)[:, None]
    transposed = tuple(x.transpose() for x in maps)

    def advance(y, k):
        if k % 2 == 0:
            value = _apply(y, maps)
            return value if weights is None else value*scale
        return _apply(y if weights is None else y*scale, transposed)

    # G=A^T A. Alternating A and A^T gives the contractions of G^k
    # with a, b without materializing the magnetic component matrix.
    terms = [((a*a).sum(), (b*b).sum(), (a*b).sum())]
    for k in range(5):
        a, b = advance(a, k), advance(b, k)
        terms.append(((a*a).sum(), (b*b).sum(), (a*b).sum()))

    for _ in range(8):
        s = ((low+high)/2).upper()
        if not s > limit:
            break

        def majorant(moments):
            result = moments[-1]/(s-limit)
            for term in reversed(moments[:-1]):
                result = (term+result)/s
            return result

        aa, bb, ab = map(majorant, zip(*terms, strict=True))
        if ab + (aa.abs_upper()*bb.abs_upper()).sqrt() < 1:
            high = s
        else:
            low = s
    return high.sqrt()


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
class _Coupled:
    """Optional full signed map for a grid followed by residual additions.

    Each row is an input component. The ordinary degree maps remain
    available, including through operations that discard this refinement.
    """

    w: object
    h: np.ndarray
    r: arb
    g: arb

    def __add__(self, other):
        return _Coupled(self.w+other.w, self.h+other.h, self.r+other.r, self.g+other.g)

    def bound(self, domain, weights):
        # beta = -ell^T delta x + residual, with the motion of ell
        # already accounted for in domain.drift. Factor the full rank-one
        # update before taking the gain, including any output weights.
        mat = self.w - matrix(domain.ell.reshape(-1, 1))*matrix(self.h.reshape(1, -1))
        h, tail = self.h, arb(1)
        if weights is not None:
            scale = np.array([a.sqrt() for a in weights[:, 0]], dtype=object)
            h = scale[:, None]*h
            mat = matrix(np.array(mat.tolist(), dtype=object)*np.repeat(scale, h.shape[1]))
            tail = maximum(scale)
        gain, size, x = spectral(mat), norm(h), domain.x
        value = gain*x.r + size*domain.residual + tail*self.r
        speed = gain*x.g + size*domain.drift + tail*self.g
        return value, speed


@dataclass
class Bands:
    domain: _Domain
    maps: tuple
    h: np.ndarray
    r: arb
    g: arb
    gains: tuple
    coupled: _Coupled | None = None

    def _lift(self):
        if self.coupled is not None:
            return self.coupled
        m, n = self.maps[0].nrows(), self.maps[0].ncols()
        mat = zeros((9*m, 9*n))
        for k, w in enumerate(self.maps):
            for i in range(k*k, (k+1)**2):
                mat[i*m:(i+1)*m, i*n:(i+1)*n] = np.array(w.tolist(), dtype=object)
        return _Coupled(matrix(mat), self.h, self.r, self.g)

    def refine(self, source, jacobian, gain, extra_r, extra_g):
        """Keep the cross-degree terms in addition to the compact maps."""
        src, w = source._lift(), jacobian.transpose()
        hh = (matrix(src.h.reshape(1, -1))*w).entries()
        h = np.array(hh, dtype=object).reshape(self.h.shape)
        self.coupled = _Coupled(src.w*w, h, gain*src.r+extra_r, gain*src.g+extra_g)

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
            gain = _rank_gain(ell, v, self.maps, op, correction, weights)
            r = r.min(gain*x.r + hv*self.domain.residual)
            g = g.min(gain*x.g + hv*self.domain.drift)
            # Another bound keeps the cross term but uses the direct
            # projected estimates of beta and its coordinate derivative.
            cross = norm(mu)

            def combine(delta, b):
                return ((op*delta)**2 + 2*cross*delta*b + (hv*b)**2).upper().sqrt()

            r = r.min(combine(x.r, self.domain.beta))
            g = g.min(combine(x.g, self.domain.tangent))
        r, g = (r+tail*self.r).upper(), (g+tail*self.g).upper()
        if self.coupled is not None:
            value, speed = self.coupled.bound(self.domain, weights)
            r, g = r.min(value).upper(), g.min(speed).upper()
        return r, g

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
        slopes, multiplier = [slope]*len(self.maps), slope
        if slope.ndim == 2:
            slopes = slope
            multiplier = np.repeat(slope, [1, 3, 5], axis=0)
        maps = tuple(matrix(np.asarray(a.tolist(), dtype=object)*s)
                     for a, s in zip(self.maps, slopes, strict=True))
        gain = maximum(slope.flat)
        return Bands.build(self.domain, maps, self.h*multiplier, gain*self.r + extra_r, gain*self.g + extra_g)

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
    domain = _Domain(x, b, db, ell[0], c, dc+tangent_gain(ell[1:])*x.r)
    return Bands(domain, maps, gain*unit[0], r, g, gains).attach(out)


def residual(x, y, out):
    """Match common inputs by identity. Fall back to an unstructured summand."""
    for a, b in ((x, y), (y, x)):
        t = a.bands
        if t is not None and t.domain.x is b:
            eye = matrix(_eye(b.v.shape[-1]))
            joined = Bands.build(t.domain, tuple(w+eye for w in t.maps), t.h, t.r, t.g)
            if t.coupled is not None:
                c = t.coupled
                joined.coupled = _Coupled(c.w+matrix(_eye(b.v.size)), c.h, c.r, c.g)
            return joined.attach(out)
    u, v = x.bands, y.bands
    if u is not None and v is not None:
        if u.domain is v.domain:
            maps = tuple(a+b for a, b in zip(u.maps, v.maps, strict=True))
            joined = Bands.build(u.domain, maps, u.h+v.h, u.r+v.r, u.g+v.g)
            if u.coupled is not None or v.coupled is not None:
                joined.coupled = u._lift()+v._lift()
            return joined.attach(out)
        return out
    t, other = (u, y) if u is not None else (v, x)
    return Bands(t.domain, t.maps, t.h, t.r+other.r, t.g+other.g, t.gains).attach(out)
