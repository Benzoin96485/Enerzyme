"""Rotation defects of stored plane-wave tables and their position derivatives."""

from collections import defaultdict
from math import factorial

from flint import arb
import numpy as np

from .jets import Jet, bilinear_errors, groups, hypot, multiply, norm, zeros
from .network import array, total


def _dyadic(values):
    pairs = [float(x).as_integer_ratio() for x in values]
    d = max(q for _, q in pairs)
    return [p * (d // q) for p, q in pairs], d


def moments(u, weights, order=26):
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
            dots[x*a + y*b + z*c] += w[i]*w[j]*(1 if i == j else 2)
    mass = arb(sum(map(abs, w))) / denominator
    radius = arb(max(lengths)).sqrt() / scale
    delta = []
    for k in range(order+1):
        # The sphere moment vanishes at odd order. At even order
        # its contraction against v^k is ||v||^k/(k+1).
        d = denominator * scale**k
        num = sum(weight * dot**k for dot, weight in dots.items())
        den = d*d
        if k % 2 == 0:
            cross = sum(v * r**(k//2) for v, r in zip(w, lengths, strict=True))
            num, den = (k+1)*num + d*(d-2*cross), (k+1)*den
        if num < 0:
            raise ArithmeticError("Negative squared moment distance.")
        delta.append((arb(num)/den).sqrt().upper())
    return delta, mass, radius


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
    r, g = bilinear_errors(x, y, u, groups(x.j, heads), v, groups(y.j, heads))
    return Jet(z.sum(axis=-1), r, g, (u+x.r)*y.gap + (v+y.r)*x.gap)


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
    return Jet(out.reshape(k.a.shape), r, g, (pv+phase.r)*k.gap)


class PlaneWaves:
    """Collapse ERoPE at i,j to the exact finite rule at R_j - R_i."""

    def __init__(self, positions, layer):
        self.pos = positions
        self.rule = moments(layer._grid_u, layer._grid_w)
        self.u, self.w = array(layer._grid_u), array(layer._grid_w)
        self.freq = array(layer.frequencies)
        if self.freq.shape != (layer.num_features_qk//2,):
            raise ValueError("Expected one frequency per channel pair.")
        self.cache = {}

    def phase(self, i, j):
        if (i, j) in self.cache:
            return self.cache[i, j]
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
                continue
            sin, cos = zip(*[(omega*d).sin_cos() for d in dots], strict=True)
            c, s = self.w * cos, self.w * sin
            a[0, h] = [c.sum(), s.sum()]
            derivative = omega * np.stack([-s @ self.u, c @ self.u], axis=1)
            a[1+3*i:4+3*i, h] = -derivative
            a[1+3*j:4+3*j, h] = derivative
            errors.append(defects(self.rule, omega, distance))
        # Combine blocks and the two Cartesian endpoints in quadrature.
        value = hypot(v for v, _ in errors)
        gradient = arb(2).sqrt()*hypot(g for _, g in errors)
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
                weight = head_dot(q, _rotate(self.phase(i, j), k), 1).scale(scale)
                terms.append(multiply(v, weight))
            result.append(total(terms))
        return result
