"""Rotation defects of stored plane-wave tables and their position derivatives."""

from collections import defaultdict
from math import factorial

from flint import arb
import numpy as np

from .angular_output import Wave, reverse_remainder
from .jets import Jet, bilinear_errors, dual_product, groups, hypot, maximum, multiply, norm, transport_product, zeros
from .network import array, total


def _dyadic(values):
    pairs = [float(x).as_integer_ratio() for x in values]
    d = max(q for _, q in pairs)
    return [p * (d // q) for p, q in pairs], d


def moments(u, weights, order=26, *, angular=False, bands=None):
    """Exact integer Gram contractions of stored dyadics, then enclosed roots."""
    if order < 1 or u.shape != (weights.numel(), 3) or weights.ndim != 1 or not len(u):
        raise ValueError("Expected a nonempty 3D angular rule and positive expansion order.")
    points, scale = _dyadic(u.flatten().tolist())
    xyz = list(zip(*[iter(points)] * 3, strict=True))
    w, denominator = _dyadic(weights.tolist())
    dots = defaultdict(int)
    lengths = []
    for i, (x, y, z) in enumerate(xyz):
        lengths.append(x*x + y*y + z*z)
        for j in range(i+1):
            a, b, c = xyz[j]
            key = (x*a + y*b + z*c, lengths[i]*lengths[j] if angular else 0)
            dots[key] += w[i]*w[j]*(1 if i == j else 2)
    mass = arb(sum(map(abs, w))) / denominator
    radius = arb(max(lengths)).sqrt() / scale
    if angular:
        return _harmonics(dots, scale, denominator, order, bands), mass, radius
    delta = []
    for k in range(order+1):
        # The sphere moment vanishes at odd order. At even order
        # its contraction against v^k is ||v||^k/(k+1).
        d = denominator * scale**k
        num = sum(weight * dot**k for (dot, _), weight in dots.items())
        den = d*d
        if k % 2 == 0:
            cross = sum(v * r**(k//2) for v, r in zip(w, lengths, strict=True))
            num, den = (k+1)*num + d*(d-2*cross), (k+1)*den
        if num < 0:
            raise ArithmeticError("Negative squared moment distance.")
        delta.append((arb(num)/den).sqrt().upper())
    return delta, mass, radius


def _harmonics(dots, scale, denominator, order, bands):
    """Angular-only value and gradient factors for each homogeneous power.

    Retain the actual lengths of the stored vectors. For fixed k, degree ell
    carries weights w_i |u_i|^k. Its Gram sum uses P_l of unit directions,
    but all square roots cancel because k-ell is even. Include zero vectors.
    """
    gram = [[0]*(k+1) for k in range(order+1)]
    for (dot, radius2), weight in dots.items():
        # B_l = 2^ell R^ell P_l(dot/R), R = |u_i||u_j| in integer units.
        prev, term = 1, 2*dot
        for ell in range(1, order+1):
            value = weight*term
            for k in range(ell, order+1, 2):
                gram[k][ell] += value
                value *= radius2
            prev, term = term, (2*(2*ell+1)*dot*term - 4*ell*radius2*prev)//(ell+1)

    coeff = [arb(1)]
    factors = [(arb(0), arb(0))]
    for k in range(1, order+1):
        # Multiply the expansion of x^(k-1) by x in the Legendre basis.
        nxt = [arb(0)]*(k+1)
        for ell, c in enumerate(coeff):
            nxt[ell+1] += c*(ell+1)/(2*ell+1)
            if ell:
                nxt[ell-1] += c*ell/(2*ell+1)
        coeff = nxt
        value = slope = arb(0)
        for ell in range(1, k+1):
            if gram[k][ell] < 0:
                raise ArithmeticError("Negative squared harmonic norm.")
            amp = coeff[ell]*(arb(gram[k][ell])/(2**ell*(denominator*scale**k)**2)).sqrt()
            if bands is not None and not amp == 0:
                bands[k, ell] = amp.upper()
            value += amp
            # Radial and tangential differentials are orthogonal. A unit
            # tangent of normalized Y_l has squared norm P'_l(1).
            slope += amp*arb(k*k+ell*(ell+1)//2).sqrt()
        factors.append((value.upper(), slope.upper()))
    return factors


def _reference_polynomial(coeff, d, u, w, i, j):
    """Evaluate the nonconstant angular part at the actual reference pose."""
    dot = u @ d
    length2 = (u*u).sum(-1)
    rho2 = length2*(d @ d)
    out = zeros(next(iter(coeff.values())).shape)
    for n, a in coeff.items():
        value = w @ (dot**n)
        grad = (n*w*dot**(n-1)) @ u
        if n % 2 == 0:
            # Haar average of (u.Qd)^n, using the actual stored lengths.
            value -= (w @ (rho2**(n//2)))/(n+1)
            grad -= n*(w @ (length2*rho2**(n//2-1)))*d/(n+1)
        out += value*a
        out[1+3*i:4+3*i] -= a[0]*grad
        out[1+3*j:4+3*j] += a[0]*grad
    return abs(out[0]).upper(), norm(out[1:])


def _contracted(q, k, frequency, rule, d, u_grid, w_grid, i, j):
    """Sum signed channel coefficients *before* enclosing angular errors."""
    distance = norm(d)
    factors, mass, rho = rule
    order = len(factors)-1
    endpoint = arb(2).sqrt()
    x, y = (v.a.reshape(len(v.a), -1, 2) for v in (q, k))
    # q^T Rot(t) k = A cos(t) + B sin(t), including the q,k tangents.
    u = x * y[:1]
    u[1:] += x[:1]*y[1:]
    v = x * y[:1, :, ::-1]
    v[1:] += x[:1]*y[1:, :, ::-1]
    coeff = (u.sum(-1), v[..., 1]-v[..., 0])
    powers = frequency.copy()
    monomial = frequency.copy()
    signed = {}
    r = g = arb(0)
    for n, (val, jac) in enumerate(factors[1:], 1):
        if not (val == 0 and jac == 0):
            c = coeff[n % 2] @ powers
            signed[n] = (coeff[n % 2] @ monomial) * (-1 if n//2 % 2 else 1)
            r += val*distance*abs(c[0])
            g += val*distance*norm(c[1:]) + endpoint*jac*abs(c[0])
        powers *= frequency*distance/(n+1)
        monomial *= frequency/(n+1)

    # The complex Taylor remainder has modulus <= |t|^(K+1)/(K+1)!.
    # Its position derivative drops one order. Use each pair separately.
    tr = tg = arb(0)
    for h, omega in enumerate(frequency):
        z = abs(omega)*rho
        tail = mass*(z*distance)**order/factorial(order)
        a, b = norm(x[0, h]), norm(y[0, h])
        tr += tail*z*distance*a*b/(order+1)
        tg += tail*z*(endpoint*a*b + distance*(norm(x[1:, h])*b + a*norm(y[1:, h]))/(order+1))
    # Only one pose varies in the perturbation of a single score. The
    # output comparison still cancels the common reference polynomial.
    r0, g0 = _reference_polynomial(signed, d, u_grid, w_grid, i, j) if signed else (r, g)
    return r+r.min(r0)+2*tr, g+g.min(g0)+2*tg, signed, (2*tr, 2*tg)


def defects(rule, frequency, distance):
    """Complex modulus and spatial gradient, comparing arbitrary orientations."""
    delta, mass, rho = rule
    w = abs(frequency)
    z = w * distance
    order = len(delta)-1
    # The constant term cancels even for non-unit total weight.
    val = sum(delta[k] * z**k / factorial(k) for k in range(1, order+1))
    grad = sum(delta[k] * z**(k-1) / factorial(k-1) for k in range(1, order+1))
    val += mass * (rho*z)**(order+1) / factorial(order+1)
    grad += mass * rho * (rho*z)**order / factorial(order)
    return (2*val.min(mass)).upper(), (2*w*grad.min(mass*rho)).upper()


def head_dot(x, y, heads):
    """Contract independent heads, with Euclidean norms on both legs."""
    a, b = (v.a.reshape(len(v.a), heads, -1) for v in (x, y))
    z = a * b[:1]
    z[1:] += a[:1]*b[1:]
    u, v = groups(x.v, heads), groups(y.v, heads)
    sizes = u, groups(x.j, heads), v, groups(y.j, heads)
    r, g = bilinear_errors(x, y, *sizes)
    out = Jet(z.sum(axis=-1), r, g, (u+x.r)*y.gap + (v+y.r)*x.gap)
    def pullback(z):
        return (dual_product(z[..., None], b).reshape(x.a.shape),
                dual_product(z[..., None], a).reshape(y.a.shape))

    return transport_product(out, x, y, *sizes, lambda a, b: head_dot(Jet(a), Jet(b), heads).a, pullback)


def _mixed_phase(q, k, errors):
    """Bound all products between a phase defect and perturbed operands.

    One channel pair sees one complex multiplier. Use its individual
    defect on each reference leg and the largest one on the cross term.
    The derivative radii include both Cartesian endpoints.
    """
    r, g = (np.asarray(a, dtype=object)[:, None] for a in zip(*errors, strict=True))
    p, dp = maximum(r.flat), maximum(g.flat)
    value = p*q.r*k.r
    jac = dp*q.r*k.r + p*(q.g*k.r + q.r*k.g)
    for x, y in ((q, k), (k, q)):
        a = x.a.reshape(len(x.a), -1, 2)
        bound = norm(r*a[0])
        value += bound*y.r
        jac += bound*y.g + (norm(r*a[1:]) + norm(g*a[0]))*y.r
    return value, jac


def _rotate(phase, k):
    """One complex multiplier per pair, with position tangents on both endpoints."""
    a = k.a.reshape(len(k.a), -1, 2)
    # The operator norm is the largest complex modulus. A Frobenius
    # bound on all phase errors also bounds this maximum.
    b = np.stack([a[..., 0], -a[..., 1], a[..., 1], a[..., 0]], -1).reshape(*a.shape, 2)
    out = b @ phase.v[..., None]
    out[1:] += b[:1] @ phase.j[..., None]
    pairs = len(phase.v)
    pv = groups(phase.v.flatten(), pairs)
    pj = groups(phase.j.reshape(len(k.j), -1), pairs)
    kv = groups(k.v, pairs)
    r, g = bilinear_errors(phase, k, pv, pj, kv, groups(k.j, pairs))
    result = Jet(out.reshape(k.a.shape), r, g, (pv+phase.r)*k.gap)
    if not k.terms or not (phase.r == 0 and phase.g == 0):
        return result
    def pullback(z):
        conjugate = phase.a.copy()
        conjugate[..., 1] *= -1
        return (_rotate(Jet(conjugate), Jet(z)).a,)

    return result.track({s: _rotate(phase, Jet(a)).a for s, a in k.terms.items()},
                        pv*k.rem.r, pv*k.rem.g + pj*k.rem.r, parents=(k,), pullback=pullback)


def _scalar_remainder(x):
    """Re-evaluate a scalar bottleneck before it fans out to many channels."""
    if not x.terms:
        return x
    r, g = reverse_remainder(x)
    info = x.variation
    return x.track(x.terms, r.min(info.r), g.min(info.g), parents=info.parents,
                   pullback=info.pullback, local=info.local)


def _sinc_phase(positions, frequencies, i, j):
    """Replay the stored radial series and its actual derivative near zero."""
    from ...models.mp.basis.fourier_bessel import _series_coefficients

    delta = positions[j] - positions[i]
    square = delta @ delta
    a = zeros((1+positions.size, len(frequencies), 2))
    coefficients = list(map(arb, _series_coefficients(0, True)))
    for h, omega in enumerate(frequencies):
        z = square*omega*omega
        if z < 1:
            value, slope = coefficients[-1], arb(0)
            for c in reversed(coefficients[:-1]):
                slope, value = slope*z + value, value*z + c
        elif z > 1:
            t = z.sqrt()
            sine, cosine = t.sin_cos()
            value = sine/t
            slope = (cosine-value)/(2*z)
        else:
            raise ValueError("Undecided spherical Bessel evaluation branch.")
        a[0, h, 0] = value
        if i != j:
            derivative = delta*(2*omega*omega*slope)
            a[1+3*i:4+3*i, h, 0] = -derivative
            a[1+3*j:4+3*j, h, 0] = derivative
    return Jet(a)


class PlaneWaves:
    """Collapse ERoPE at i,j to its configured rule at R_j - R_i."""

    def __init__(self, positions, layer, *, fixed_pose=False):
        self.pos = positions
        self.fixed_pose = fixed_pose
        self.isotropic = layer.integration == "isotropic"
        if not self.isotropic and not fixed_pose:
            self.rule = moments(layer._grid_u, layer._grid_w)
            self.bands = {}
            self.angular = moments(layer._grid_u, layer._grid_w, angular=True, bands=self.bands)
            self.table = (tuple(layer._grid_u.flatten().tolist()), tuple(layer._grid_w.tolist()))
        if not self.isotropic:
            self.u, self.w = array(layer._grid_u), array(layer._grid_w)
        self.freq = array(layer.frequencies)
        if self.freq.shape != (layer.num_features_qk//2,):
            raise ValueError("Expected one frequency per channel pair.")
        self.cache = {}
        self.errors = {}

    def _score(self, i, j, q, k):
        phase = self.phase(i, j)
        base = head_dot(q, _rotate(phase, k), 1)
        if self.fixed_pose or self.isotropic:
            return base
        if i == j:
            return _scalar_remainder(base)
        d = self.pos[j]-self.pos[i]
        r, g, coeff, tail = _contracted(q, k, self.freq, self.angular, d, self.u, self.w, i, j)
        # For varying q,k the exact finite phase operator is block diagonal.
        # Bound its norm by absolute mass, independently of channel count.
        _, mass, rho = self.angular
        speed = arb(2).sqrt()*rho*mass*max(abs(w).upper() for w in self.freq)
        dr, dg = bilinear_errors(q, k, norm(q.v), norm(q.j), norm(k.v), norm(k.j))
        out = Jet(base.a, base.r.min(r + mass*dr), base.g.min(g + mass*dg + speed*dr), base.gap)
        # At fixed phase transport earlier score variations through the
        # exact reference map. A new scalar source accounts for the phase
        # change at fixed q,k. Their product stays in the remainder.
        static = head_dot(q, _rotate(Jet(phase.a), k), 1)
        terms = static.terms.copy()
        unit = zeros(out.a.shape)
        unit[0] = arb(1)
        terms[Wave(r, g, self.table, self.bands, i, j, d, coeff, tail)] = unit
        mixed = _mixed_phase(q, k, self.errors[tuple(sorted((i, j)))])
        static = _scalar_remainder(static)
        return out.track(terms, static.rem.r + mixed[0], static.rem.g + mixed[1],
                         parents=(static,), pullback=lambda z: (z,), local=mixed)

    def phase(self, i, j):
        if (i, j) in self.cache:
            return self.cache[i, j]
        if self.isotropic:
            key = min(i, j), max(i, j)
            if key not in self.cache:
                self.cache[key] = _sinc_phase(self.pos, self.freq, *key)
            return self.cache[key]
        if i > j:
            original = self.phase(j, i)
            a = original.a.copy()
            a[..., 1] *= -1
            return Jet(a, original.r, original.g)
        vec = self.pos[j] - self.pos[i]
        distance = norm(vec)
        dots = self.u @ vec
        a = zeros((1+self.pos.size, len(self.freq), 2))
        errors = []
        for h, omega in enumerate(self.freq):
            if i == j or omega == 0:
                a[0, h, 0] = self.w.sum()
                errors.append((arb(0), arb(0)))
                continue
            sin, cos = zip(*[(omega*d).sin_cos() for d in dots], strict=True)
            c, s = self.w * cos, self.w * sin
            a[0, h] = [c.sum(), s.sum()]
            derivative = omega * np.stack([-s @ self.u, c @ self.u], axis=1)
            a[1+3*i:4+3*i, h] = -derivative
            a[1+3*j:4+3*j, h] = derivative
            if not self.fixed_pose:
                errors.append(defects(self.rule, omega, distance))
        # Combine blocks and the two Cartesian endpoints in quadrature.
        value = hypot(v for v, _ in errors)
        gradient = arb(2).sqrt()*hypot(g for _, g in errors)
        if not self.fixed_pose:
            self.errors[i, j] = [(v, arb(2).sqrt()*g) for v, g in errors]
        self.cache[i, j] = Jet(a, value, gradient)
        return self.cache[i, j]

    def __call__(self, queries, keys, values):
        width = len(queries[0].v)
        if width != 2*len(self.freq) or not len(queries) == len(keys) == len(values) == len(self.pos):
            raise ValueError("Incompatible ERoPE feature or node count.")
        scale = 1 / arb(width**0.5)
        result = []
        for i, q in enumerate(queries):
            terms = []
            for j, (k, v) in enumerate(zip(keys, values, strict=True)):
                weight = self._score(i, j, q, k).scale(scale)
                terms.append(multiply(v, weight))
            result.append(total(terms))
        return result
