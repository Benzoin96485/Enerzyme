"""First-order reference evaluations with separate uniform perturbation bounds.

One Jet represents one node/edge, in a common frame. All tensor and Jacobian
norms are Frobenius. The leading slice is the value, followed by one slice
per Cartesian coordinate. Arb encloses the reference computation itself.
"""

from dataclasses import dataclass

import numpy as np
from flint import arb, arb_mat


def balls(values):
    return np.array([arb(float(x)) for x in np.ravel(values)], dtype=object).reshape(np.shape(values))


def zeros(shape):
    return np.full(shape, arb(0), dtype=object)


def maximum(values):
    return max((v.abs_upper() for v in values), default=arb(0))


def norm(x):
    return sum((v.abs_upper() ** 2 for v in x.flat), arb(0)).sqrt().upper()


def hypot(values):
    return sum((v**2 for v in values), arb(0)).sqrt().upper()


def groups(x, count):
    """Largest Frobenius norm of a group of contiguous channels."""
    by_group = x.reshape(-1, count, x.shape[-1] // count).transpose(1, 0, 2)
    return maximum(norm(g) for g in by_group)


def matrix(x):
    return arb_mat(*x.shape, x.ravel().tolist())


def spectral(w):
    """Schatten-16 bound. Form the smaller Gram matrix first."""
    if w.nrows() < w.ncols():
        w = w.transpose()
    g = w.transpose() * w
    g = g * g
    return norm(np.asarray((g * g).entries(), dtype=object)).sqrt().sqrt().sqrt().upper()


@dataclass
class Jet:
    a: np.ndarray
    r: arb = arb(0)
    g: arb = arb(0)
    # Same orientation, different reverse programs. Populated on the
    # total-derivative pass. Their primal values coincide everywhere.
    gap: arb = arb(0)

    @property
    def v(self):
        return self.a[0]

    @property
    def j(self):
        return self.a[1:]

    def view(self, *shape):
        return Jet(self.a.reshape(len(self.a), *shape), self.r, self.g, self.gap)

    def part(self, key):
        return Jet(self.a[..., key], self.r, self.g, self.gap)

    def __add__(self, other):
        if self.a.shape != other.a.shape:
            raise ValueError("residual shape mismatch")
        return Jet(self.a + other.a, self.r + other.r, self.g + other.g, self.gap + other.gap)

    def scale(self, factor):
        return Jet(self.a * factor, self.r * abs(factor), self.g * abs(factor), self.gap * abs(factor))


def constant(value, dim):
    a = zeros((dim + 1, *value.shape))
    a[0] = value
    return Jet(a)


def cat(xs, axis=-1):
    return Jet(np.concatenate([x.a for x in xs], axis), hypot(x.r for x in xs),
               hypot(x.g for x in xs), hypot(x.gap for x in xs))


class Linear:
    """Constant linear map on the last axis, optionally with affine offset."""

    def __init__(self, weight, bias=None):
        self.w = matrix(weight.T)
        self.bias = bias
        self.gain = spectral(self.w)

    def apply(self, a):
        if a.shape[-1] != self.w.nrows():
            raise ValueError("incompatible linear map")
        out = matrix(a.reshape(-1, a.shape[-1])) * self.w
        b = np.array(out.entries(), dtype=object).reshape(*a.shape[:-1], self.w.ncols())
        if self.bias is not None:
            b[0] += self.bias
        return b

    def __call__(self, x):
        return Jet(self.apply(x.a), self.gain * x.r, self.gain * x.g, self.gain * x.gap)


def _activation(v, *, sigmoid, slope):
    s = np.array([1 / (1 + (-a).exp()) for a in v.flat], dtype=object).reshape(v.shape)
    ds = s * (1 - s)
    if sigmoid:
        y, dy, h = s, ds, arb(1) / 4
    else:
        # Leaky blend of identity and SiLU. |SiLU''| <= 2s' + |x|s' <= 1.
        if not 0 <= slope <= 1:
            raise ValueError("expected a convex blend")
        # addcmul receives the already rounded Python coefficient.
        h = arb(1 - float(slope))
        y = v * (slope + h * s)
        dy = slope + h * (s + v * ds)
    return y, dy, h


def activate(x, *, sigmoid=False, slope=0):
    y, dy, h = _activation(x.v, sigmoid=sigmoid, slope=slope)
    # A global slope cap stays useful when the input enclosure is wide.
    cap = arb(1)/4 if sigmoid else arb(11)/8
    lip = cap.min(maximum(dy.flat) + h * x.r)
    return Jet(np.concatenate([y[None], dy * x.j]), lip * x.r,
               lip * x.g + h * x.r * groups(x.j, dy.size), lip * x.gap)


def normalized_scores(x, radial, projection, gain, bias, eps, slope, weights):
    """One edge. Compose the radial gate, projection, head norms and scores.

    The radial values are invariant but their Cartesian derivatives enter
    the first variation. The head gradients act on disjoint input slices.
    """
    if radial.r != 0 or radial.g != 0 or radial.gap != 0 or eps <= 0 or radial.a.shape != x.a.shape:
        raise ValueError("expected matching invariant radial gates and positive epsilon")
    heads, width = weights.shape
    a = projection.apply(multiply(x, radial).a).reshape(len(x.a), heads, width)
    centered = a[0] - a[0].sum(-1, keepdims=True) / width
    scale = np.array([((v @ v) / width + eps).sqrt() for v in centered], dtype=object)
    z = centered / scale[:, None]
    phi, dphi, curvature = _activation(gain * z + bias, sigmoid=False, slope=slope)
    # Pull the scalar score derivative through LayerNorm analytically.
    b = weights * gain * dphi
    gradient = (b - b.sum(-1, keepdims=True) / width - z * (z * b).sum(-1, keepdims=True) / width) / scale[
        :, None
    ]
    value = (weights * phi).sum(-1)
    jac = (a[1:] * gradient).sum(-1)

    raw = np.asarray(projection.w.tolist(), dtype=object)
    effective = (raw.reshape(x.v.size, heads, width) * gradient).sum(-1)
    k = spectral(matrix(effective * radial.v[:, None]))
    dk = spectral(matrix(effective)) * groups(radial.j, radial.v.size)
    # Bound the nonlinear remainder in pre-normalization coordinates.
    u = spectral(matrix(raw * radial.v[:, None]))
    ra = u * x.r
    ga = u * x.g + projection.gain * groups(radial.j, radial.v.size) * x.r
    root = arb(width).sqrt()
    hessians = []
    for i in range(heads):
        floor = max(arb(eps).sqrt().lower(), (scale[i] - ra / root).lower())
        h = curvature * maximum(weights[i] * gain**2)
        grad_bound = norm(b[i]) + h * ra / floor
        hessians.append((h + 3 * grad_bound / root) / floor**2)
    hessian = maximum(hessians)
    r = k * x.r + hessian * ra**2 / 2
    g = k * x.g + dk * x.r + hessian * ra * (ga + groups(a[1:].reshape(len(x.j), -1), heads))
    # A normalized head lies in the ball of radius sqrt(width) even
    # when the input ball meets the constant-vector subspace.
    slopes = [norm(row * gain) * 11 / 8 for row in weights]
    limit = maximum(slopes) / arb(eps).sqrt()
    r = r.min(2 * root * hypot(slopes))
    g = g.min(norm(jac) + limit * (norm(a[1:]) + ga))
    return Jet(np.vstack([value, jac]), r, g, (k + hessian * ra * u).min(limit*u) * x.gap)


def normalize(x, weights, gain, bias, eps, *, scalar_only=False):
    """One weighted RMS denominator. Center the last axis or just the l=0 row."""
    if not (min(w.lower() for w in weights.flat) > 0 and eps > 0):
        raise ValueError("nonpositive moment weight or epsilon")
    a = x.a.copy()
    centered = a[:, 0] if scalar_only else a
    centered -= centered.sum(axis=-1, keepdims=True) / centered.shape[-1]
    v, j = a[0], a[1:]
    d = ((v * v * weights).sum() + eps).sqrt()
    cross = (j * (weights * v)).reshape(len(j), -1).sum(-1).reshape(len(j), *([1] * v.ndim))
    a[1:] = (j - v * cross / d**2) * gain / d
    a[0] = v * gain / d + bias
    lo, hi = min(w.lower() for w in weights.flat), maximum(weights.flat)
    floor = max((d - hi.sqrt() * x.r).lower(), arb(eps).sqrt().lower())
    # The oblique projector and its complementary rank-one projector
    # have the same gain. Kantorovich bounds the latter, with the epsilon
    # term interpolating between this projector and the identity.
    scale = maximum(gain.flat) / floor
    lip = scale * (hi + lo) / (2 * (hi * lo).sqrt())
    curvature = 3 * scale * (hi / lo).sqrt() * hi.sqrt() / floor
    r = (lip*x.r).min(norm(a[0] - bias) + maximum(gain.flat) / lo.sqrt())
    g = (lip*x.g + curvature*x.r*norm(x.j)).min(norm(a[1:]) + lip*(norm(x.j) + x.g))
    return Jet(a, r, g, lip * x.gap)


def bilinear_errors(x, y, xv, xj, yv, yj):
    """Bounds for a norm-one bilinear map with one argument fixed at the center."""
    r = xv * y.r + yv * x.r + x.r * y.r
    g = xv * y.g + xj * y.r + yv * x.g + yj * x.r + x.g * y.r + x.r * y.g
    return r, g


def multiply(x, y):
    """Broadcast one scalar per channel group of x, e.g. a gate or head weight."""
    n = y.v.size
    shape = (len(x.a), -1, n, x.v.shape[-1] // n)
    u, v = x.a.reshape(shape), y.a.reshape(len(y.a), 1, n, 1)
    a = u * v[:1]
    a[1:] += u[:1] * v[1:]
    xv, yv = groups(x.v, n), maximum(y.v.flat)
    r, g = bilinear_errors(x, y, xv, groups(x.j, n), yv, groups(y.j, n))
    return Jet(a.reshape(x.a.shape), r, g, (xv + x.r) * y.gap + (yv + y.r) * x.gap)


def _restore_maximum(result, z, m, p0, null, gz, branches):
    """Add the omitted chain term for each possible maximizing branch."""
    dim, edges, heads = z.shape
    dm = zeros((dim, heads))
    for h, peak in enumerate(m):
        possible = [i for i in range(edges) if z[0, i, h].upper() >= peak.lower()]
        branches.append(len(possible))
        for j in range(1, dim):
            v = z[j, possible[0], h]
            for i in possible[1:]:
                v = v.union(z[j, i, h])
            dm[j, h] = v
    # dy_total = dy_frozen - y * p_null * dm, sharing one factor
    # across all value channels of a head. Never subtract 1-sum(p).
    correction = multiply(result, Jet(dm * p0)).j
    # Bound the correction at either orientation independently. Maximizers
    # can change after rotation even when the base winner is unique.
    slope = max(norm(z[1:, i, h]) for i in range(edges) for h in range(heads))
    moved = null * (slope + gz) * (norm(result.v) + result.r)
    result.a[1:] -= correction
    return Jet(result.a, result.r, result.g + norm(correction) + moved, result.gap + moved)


def graph_attention(logits, windows, eps, values, *, max_response=None):
    """One receiver. Pass a list to restore and record the maximum's response."""
    if any(w.r != 0 or w.g != 0 or w.gap != 0 or not w.v[0] > 0 for w in windows) or eps <= 0:
        raise ValueError("need strictly positive rotation-invariant windows and epsilon")
    z = np.stack([x.a for x in logits], 1)
    w = np.stack([x.a for x in windows], 1)
    # Enclose max even at ties. The backward program treats it as constant.
    m = [max(v.lower() for v in col).union(max(v.upper() for v in col)) for col in z[0].T]
    a = np.array([[v.exp() for v in row] for row in z[0] - m], dtype=object) * w[0]
    denominator = a.sum(axis=0) + eps
    p = a / denominator
    dz = z[1:] + w[1:] / w[:1]
    dp = p * (dz - (p * dz).sum(axis=1, keepdims=True))
    heads = p.shape[-1]
    us = [multiply(v, win) for v, win in zip(values, windows, strict=True)]
    weights = np.concatenate([p[None], dp], axis=0)
    out = sum(multiply(u, Jet(weights[:, i])).a for i, u in enumerate(us))
    rz, gz = hypot(z.r for z in logits), hypot(z.g for z in logits)
    # Add a null entry with logit log(eps)+max(z). Softmax has gain <= 1/2.
    null = eps / min(win.v[0].lower() for win in windows)

    def finish(result):
        if max_response is None:
            return result
        return _restore_maximum(result, z, m, eps / denominator, null, gz, max_response)

    if len(logits) == 1:
        # The primal is independent of the logit. The detached shift in
        # the backward program leaves a small epsilon-dependent factor.
        gain = maximum((p * (1 - p)).flat)
        return finish(multiply(us[0], Jet(weights[:, 0], arb(0), gain * gz, gain * logits[0].gap)))
    # The maximum shifts only the null logit. Its softmax column has
    # gain <= p_null on the real edges, even if the maximizer changes.
    dr = rz * min((1 / arb(2).sqrt()).upper(), (arb(1) / 2 + null).upper())
    dr = dr.min(arb(2*p.shape[-1]).sqrt())
    tangent = groups(dz, heads)
    # Delta J = diag(delta) - delta p^T - (p+delta) delta^T.
    centered = dz - (p * dz).sum(axis=1, keepdims=True)
    row = groups(centered.reshape(len(dz), -1), p.size)
    probability = min(arb(1), (groups(p, heads) + dr).upper())
    dg = gz / 2 + (dr * (row + probability * tangent)).min(norm(dz))
    # Sum the probability perturbations against centered messages. Their
    # sum over real edges is minus the variation of the tiny null mass.
    dr0 = 2 * null * rz
    dg0 = dr0 * tangent + null * (dr * tangent + gz)
    u = np.stack([v.a for v in us])
    center = u.sum(axis=0) / len(u)
    diff = u - center
    r = dr * groups(diff[:, 0], heads) + dr0 * groups(center[0], heads)
    g = (
        dg * groups(diff[:, 0], heads)
        + dr * groups(diff[:, 1:], heads)
        + dg0 * groups(center[0], heads)
        + dr0 * groups(center[1:], heads)
    )
    for i, v in enumerate(us):
        r += maximum(p[i]) * v.r
        g += maximum(p[i]) * v.g + groups(dp[:, i], heads) * v.r
    ru, gu = hypot(v.r for v in us), hypot(v.g for v in us)
    # Same probabilities in both passes. Each head's sum over edges
    # has norm <= 1, and the fixed-shift softmax Jacobian has norm <= 1/2.
    gap = hypot(v.gap for v in us) + (groups(u[:, 0], heads) + ru) * hypot(x.gap for x in logits) / 2
    return finish(Jet(out, r + dr * ru, g + dr * gu + dg * ru, gap))
