"""First-order reference evaluations with separate uniform perturbation bounds.

One Jet represents one node/edge, in a common frame. All tensor and Jacobian
norms are Frobenius. The leading slice is the value, followed by one slice
per Cartesian coordinate. Arb encloses the reference computation itself.
"""

from collections.abc import Callable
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


def channel_remainder(r, g, count):
    """Dual of a sum of disjoint channel norms.

    For quadratic errors the sum over channels is bounded by the
    product of the two input Frobenius radii (Cauchy-Schwarz).
    """
    def contract(z):
        a = groups(z[0], count)
        return a*r, a*g + groups(z[1:], count)*r

    return contract


def matrix(x):
    return arb_mat(*x.shape, x.ravel().tolist())


def spectral(w):
    """Schatten-16 bound. Form the smaller Gram matrix first."""
    if w.nrows() < w.ncols():
        w = w.transpose()
    g = w.transpose() * w
    g = g * g
    return norm(np.asarray((g * g).entries(), dtype=object)).sqrt().sqrt().sqrt().upper()


@dataclass(eq=False)
class Source:
    """One scalar perturbation shared across every consumer of this value."""

    r: arb
    g: arb


@dataclass
class Variation:
    """First variations, coordinate pullback and local remainder.

    Empty terms select a reverse-only tensor trace. A callable local
    bound takes the signed output adjoint and returns scalar radii.
    """

    terms: dict
    r: arb
    g: arb
    parents: tuple = ()
    pullback: Callable | None = None
    local: tuple | Callable = ()
    kind: str = "linear"
    injection: Callable | None = None
    affine: "Linear | None" = None


@dataclass
class Jet:
    a: np.ndarray
    r: arb = arb(0)
    g: arb = arb(0)
    # Same orientation, different reverse programs. Populated on the
    # total-derivative pass. Their primal values coincide everywhere.
    gap: arb = arb(0)
    variation: Variation | None = None
    bands: object = None

    @property
    def terms(self):
        return {} if self.variation is None else self.variation.terms

    @property
    def rem(self):
        return self if self.variation is None else self.variation

    @property
    def traced(self):
        # Grid perturbations are tensor-valued. Contract them in reverse
        # instead of allocating a forward coefficient per tensor entry.
        return self.variation is not None and not self.terms

    def connect(self, parents, pullback, local=(arb(0), arb(0)), kind="linear", injection=None):
        if injection is not None or any(x.traced for x in parents):
            self.variation = Variation({}, self.r, self.g, parents, pullback, local, kind, injection)
        return self

    def track(self, terms, r, g, *, parents=(), pullback=None, local=(arb(0), arb(0))):
        # Coefficients carry their own spatial derivatives. One source
        # may enter many paths. Sum its signed coefficients before norms.
        if not terms or len(terms) > 32:
            return self
        rv, gv = r, g
        for source, a in terms.items():
            gain = norm(a[0])
            rv += gain*source.r
            gv += gain*source.g + norm(a[1:])*source.r
        info = Variation(terms, r, g, parents, pullback, local)
        return Jet(self.a, self.r.min(rv).upper(), self.g.min(gv).upper(), self.gap, info)

    def transport(self, x, fn, gain, transpose):
        if not x.terms:
            return self.connect((x,), lambda z: (transpose(z),))
        return self.track({s: fn(a) for s, a in x.terms.items()}, gain*x.rem.r, gain*x.rem.g,
                          parents=(x,), pullback=lambda z: (transpose(z),))

    @property
    def v(self):
        return self.a[0]

    @property
    def j(self):
        return self.a[1:]

    def view(self, *shape):
        out = Jet(self.a.reshape(len(self.a), *shape), self.r, self.g, self.gap)
        return out.connect((self,), lambda z: (z.reshape(self.a.shape),))

    def part(self, key):
        def put(z):
            a = zeros(self.a.shape)
            a[..., key] = z
            return a

        return Jet(self.a[..., key], self.r, self.g, self.gap).transport(self, lambda a: a[..., key], 1, put)

    def __add__(self, other):
        if self.a.shape != other.a.shape:
            raise ValueError("residual shape mismatch")
        out = Jet(self.a + other.a, self.r + other.r, self.g + other.g, self.gap + other.gap)
        if not self.terms and not other.terms:
            out.connect((self, other), lambda z: (z, z))
            if self.bands is not None or other.bands is not None:
                from .bands import residual

                return residual(self, other, out)
            return out
        terms = self.terms.copy()
        for s, a in other.terms.items():
            terms[s] = terms.get(s, 0) + a
        return out.track(terms, self.rem.r + other.rem.r, self.rem.g + other.rem.g,
                         parents=(self, other), pullback=lambda z: (z, z))

    def scale(self, factor):
        out = Jet(self.a * factor, self.r * abs(factor), self.g * abs(factor), self.gap * abs(factor))
        return out.transport(self, lambda a: a*factor, abs(factor), lambda z: z*factor)


def constant(value, dim):
    a = zeros((dim + 1, *value.shape))
    a[0] = value
    return Jet(a)


def cat(xs, axis=-1):
    out = Jet(np.concatenate([x.a for x in xs], axis), hypot(x.r for x in xs),
              hypot(x.g for x in xs), hypot(x.gap for x in xs))
    if not any(x.variation is not None for x in xs):
        return out
    cuts = np.cumsum([x.a.shape[axis] for x in xs])[:-1]
    if any(x.traced for x in xs):
        return out.connect(tuple(xs), lambda z: np.split(z, cuts, axis=axis))
    keys = dict.fromkeys(s for x in xs for s in x.terms)
    terms = {s: np.concatenate([x.terms[s] if s in x.terms else zeros(x.a.shape) for x in xs], axis)
             for s in keys}
    return out.track(terms, hypot(x.rem.r for x in xs), hypot(x.rem.g for x in xs),
                     parents=tuple(xs), pullback=lambda z: np.split(z, cuts, axis=axis))


class Linear:
    """Constant linear map on the last axis, optionally with affine offset."""

    def __init__(self, weight, bias=None):
        self.w = matrix(weight.T)
        self.bias = bias
        self.gain = spectral(self.w)

    def apply(self, a, *, offset=True, transpose=False):
        w = self.w.transpose() if transpose else self.w
        if a.shape[-1] != w.nrows():
            raise ValueError("incompatible linear map")
        out = matrix(a.reshape(-1, a.shape[-1])) * w
        b = np.array(out.entries(), dtype=object).reshape(*a.shape[:-1], w.ncols())
        if offset and not transpose and self.bias is not None:
            b[0] += self.bias
        return b

    def __call__(self, x):
        out = Jet(self.apply(x.a), self.gain * x.r, self.gain * x.g, self.gain * x.gap)
        out = out.transport(x, lambda a: self.apply(a, offset=False), self.gain,
                            lambda z: self.apply(z, transpose=True))
        if out.traced and x.v.ndim == 1:
            out.variation.affine = self
            if x.bands is not None:
                x.bands.linear((self.w,), self.gain).attach(out)
        return out


def dual_product(a, b):
    """Multiply coordinate jets with broadcastable trailing axes."""
    v = a * b[:1]
    v[1:] += a[:1] * b[1:]
    return v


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
    curvature = h if sigmoid else h/2
    lip = cap.min(maximum(dy.flat) + curvature * x.r)
    out = Jet(np.concatenate([y[None], dy * x.j]), lip * x.r,
              lip * x.g + curvature * x.r * groups(x.j, dy.size), lip * x.gap)
    if x.variation is None:
        return out
    s, ds, _ = _activation(x.v, sigmoid=True, slope=0)
    d2 = ds*(1-2*s) if sigmoid else h*ds*(2+x.v*(1-2*s))
    slope_jet = np.concatenate([dy[None], d2*x.j])
    local = (curvature*x.r**2/2, curvature*x.r*x.g + 9*groups(x.j, dy.size)*x.r**2/16)

    # A large perturbation cannot keep increasing the slope. SiLU' lies
    # in [-3/8, 11/8], including a convex blend with the identity.
    width = arb(1)/4 if sigmoid else arb(7)/4
    change = width.min(curvature*x.r)
    sat_r = width*x.r
    sat_g = change*x.g + 2*curvature*x.r*groups(x.j, dy.size)

    joint = None
    if x.traced and x.variation.affine is not None and not sigmoid and slope == 0:
        from .affine import affine_silu, joint_remainder

        affine_silu(x, out, slope_jet)
        joint = joint_remainder(x, dy.size, gated=False)

    def remainder(z):
        # A quadratic bound uses the largest channel gain. A saturated
        # linear estimate needs the full dual norm instead.
        r, g = channel_remainder(*local, dy.size)(z.reshape(len(z), -1))
        if joint is not None:
            rv, gv = joint(z)
            r, g = r.min(rv), g.min(gv)
        gain = norm(z[0])
        return r.min(gain*sat_r), g.min(gain*sat_g + norm(z[1:])*sat_r)

    if x.traced:
        if x.bands is not None and x.v.ndim == 1:
            # Freeze the derivative at this coordinate. Its drift times
            # the input displacement is included in the tangent remainder.
            r = curvature*x.r**2/2
            g = curvature*x.r*(x.g+groups(x.j, dy.size))
            x.bands.diagonal(dy, r, g).attach(out)
        return out.connect((x,), lambda z: (dual_product(z, slope_jet),), remainder, "activation")
    terms = {}
    extent, speed = zeros(x.v.shape), zeros(x.v.shape)
    for key, a in x.terms.items():
        terms[key] = dy*a
        terms[key][1:] += d2*a[0]*x.j
        for idx in np.ndindex(x.v.shape):
            magnitude = a[0][idx].abs_upper()
            extent[idx] += magnitude*key.r
            speed[idx] += magnitude*key.g + norm(a[(slice(1, None), *idx)])*key.r
    # |SiLU'''| <= 9/8 and |sigmoid'''| <= 1. Bound the change
    # of the derivative along the full input displacement separately.
    r = lip*x.rem.r + local[0].min(sat_r)
    g = lip*x.rem.g + local[1].min(sat_g) + curvature*groups(x.j, dy.size)*x.rem.r
    # Alternatively take the Taylor step just on the affine part. Then
    # carry the remainder by global slope and curvature bounds. This
    # avoids charging the largest channel displacement on every path.
    full = arb(1)/4 if sigmoid else arb(11)/8
    square = extent*extent
    rv = full*x.rem.r + curvature*norm(square)/2
    gv = (full*x.rem.g + curvature*x.rem.r*(groups(x.j, dy.size)+maximum(speed.flat))
          + curvature*norm(extent*speed) + 9*norm(x.j*square)/16)
    # The reverse pass uses the Taylor remainder on the *whole*
    # perturbation. The forward channel-wise bound above is independent.
    return out.track(terms, r.min(rv), g.min(gv), parents=(x,),
                     pullback=lambda z: (dual_product(z, slope_jet),), local=remainder)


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
    out = Jet(np.vstack([value, jac]), r, g, (k + hessian * ra * u).min(limit*u) * x.gap)
    if x.traced:
        # Keep the fused forward enclosure. Factor its derivative and
        # higher-order terms into independently checked primitive transfers.
        pre = projection(multiply(x, radial))
        parts = []
        for i in range(heads):
            z = pre.part(slice(i*width, (i+1)*width))
            z = normalize(z, np.array([arb(1)/width], dtype=object), gain, bias, eps)
            parts.append(Linear(weights[i:i+1])(activate(z, slope=slope)))
        out.variation = cat(parts).variation
    return out


def _inverse_tail(s, radial, q, b, speed, motion):
    """Remainder of the shared inverse length and its coordinate derivative.

    In weighted coordinates let p be the reference direction, z the
    displacement, L=<p,z>, Q=||z||^2 and S^2=1+2L+Q. Use S>=s,
    |L|<=radial, Q<=q and |1/S-1|<=b. The two speed bounds enclose
    ||z'|| and ||<p',z>|| respectively.
    """
    # Convexity gives c = 1/S - 1 + L >= -Q/2. Since L^2 <= Q,
    # S >= 1+L. For L >= 0, c <= L^2/(1+L). For L < 0,
    # S*c = 1-(1-L)*S <= L^2. Cover both sides of zero.
    c = (radial**2/s.min(arb(1))).max(q/2)
    # The coefficient of z' is ((S^3-1)p-z)/S^3. Its squared norm
    # is <= Q/S^3 + (1/S-1)^2 (1+1/S+1/S^2) since ||p||<=1.
    factor = 1+1/s+1/s**2
    dc = (q/s**3+b**2*factor).upper().sqrt()*speed + b*factor*motion
    return c, dc


def normalize(x, weights, gain, bias, eps, *, scalar_only=False):
    """One weighted RMS denominator. Center the last axis or just the l=0 row."""
    if not (min(w.lower() for w in weights.flat) > 0 and eps > 0):
        raise ValueError("nonpositive moment weight or epsilon")
    a = x.a.copy()
    centered = a[:, 0] if scalar_only else a
    centered -= centered.sum(axis=-1, keepdims=True) / centered.shape[-1]
    v, j = a[0].copy(), a[1:].copy()
    d = ((v * v * weights).sum() + eps).sqrt()
    cross = (j * (weights * v)).reshape(len(j), -1).sum(-1).reshape(len(j), *([1] * v.ndim))
    a[1:] = (j - v * cross / d**2) * gain / d
    a[0] = v * gain / d + bias
    lo, hi = min(w.lower() for w in weights.flat), maximum(weights.flat)
    floor = max((d - hi.sqrt() * x.r).lower(), arb(eps).sqrt().lower())
    # d'^2 = d^2 + 2 <Wv,e> + <We,e>. Minimize this lower
    # quadratic over 0 <= ||e|| <= r. Retain the simpler floor too.
    u, w = norm(v), norm(weights*v)
    radius = x.r.min(w/lo)
    square = (d*d - 2*w*radius + lo*radius**2).lower()
    if square > 0:
        floor = max(floor, square.sqrt().lower())
    # The oblique projector and its complementary rank-one projector
    # have the same gain. Kantorovich bounds the latter, with the epsilon
    # term interpolating between this projector and the identity.
    scale = maximum(gain.flat) / floor
    uniform = (hi + lo) / (2 * (hi * lo).sqrt())
    # The identity contributes eps/d'^2 even if the other term has
    # norm below one. The sum is a convex combination before bounding.
    local = (eps + (u+x.r)*(w+hi*x.r))/floor**2
    lip = scale * uniform.min(local)
    curvature = 3 * scale * (hi / lo).sqrt() * hi.sqrt() / floor
    r = (lip*x.r).min(norm(a[0] - bias) + maximum(gain.flat) / lo.sqrt())
    g = (lip*x.g + curvature*x.r*norm(x.j)).min(norm(a[1:]) + lip*(norm(x.j) + x.g))
    # Apply the difference of the two normalization derivatives to
    # the reference tangent. Keep its actual contraction with Wv.
    delta = (hi.sqrt()*x.r).min((2*w*x.r+hi*x.r**2)/(floor+d))
    inv = delta/(d*floor)
    cube = inv*(1/floor**2 + 1/(d*floor) + 1/d**2)
    mixed = x.r*(norm(cross)+(u+x.r)*norm(j*weights))/floor**3
    change = norm(j)*inv + u*norm(cross)*cube + mixed
    g = g.min(lip*x.g + maximum(gain.flat)*change)
    out = Jet(a, r, g, lip * x.gap)
    if not x.traced:
        return out

    shape = (len(a),) + (1,)*v.ndim
    inv_d = np.concatenate(([1/d], -cross.reshape(-1)/d**3)).reshape(shape)
    base = np.concatenate([v[None], j])
    unit = dual_product(base, inv_d)

    def center(y):
        part = y[:, 0] if scalar_only else y
        part -= part.sum(axis=-1, keepdims=True)/part.shape[-1]
        return y

    def pullback(z):
        w = dual_product(z*gain, inv_d)
        inner = dual_product(w, unit).reshape(len(z), -1).sum(axis=1).reshape(shape)
        return (center(w - dual_product(unit*weights, inner)),)

    # eta is the centered input displacement divided by the reference d.
    # The new denominator divided by d is sqrt(1+t), where
    # t = 2 <W unit, eta> + q, q = <W eta, eta>.
    rv, gv = x.r/d, x.g/d + x.r*norm(inv_d[1:])
    q, weighted_speed = hi*rv**2, hi.sqrt()*gv
    if scalar_only and x.bands is not None and weights.shape == (9, 1):
        # The scalar centering commutes with these per-row weights.
        value, speed = x.bands.bound(weights)
        eta = value/d
        q = q.min(eta**2)
        weighted_speed = weighted_speed.min(speed/d + value*norm(inv_d[1:]))
    extent = q.upper().sqrt()
    dq = 2*extent*weighted_speed
    wx = norm(weights*unit[0])
    radial = (wx*rv).min(extent)
    motion = norm(weights*unit[1:])*rv
    d_radial = motion + (wx*gv).min(weighted_speed)
    if scalar_only:
        from .angular_output import projected_error

        # Both directions depend on the same centered tensor. Transport
        # each functional back to the preceding branch boundary, keeping
        # all paths into that tensor together before charging its radius.
        def project(w):
            return projected_error(x, center(dual_product(w, inv_d)))

        pr, pg = project(weights*unit)
        radial, d_radial = radial.min(pr), d_radial.min(pg)
    t, dt = 2*radial + q, 2*d_radial + dq
    # Enclose f(t)-1 and f(t)-1+(t-q)/2 separately, f(t)=1/sqrt(1+t).
    # The factored forms avoid subtracting nearly equal quantities.
    s = (floor/d).max(1-radial)
    b, db = t/(s*(1+s)), dt/(2*s**3)
    # Separate shortening and lengthening. The latter uses the
    # largest possible S. For the derivative use ||p+z|| <= S.
    high = (1+t).sqrt()
    b = b.min((1/s-1).max(t/(high*(high+1))))
    db = db.min(weighted_speed/s**2 + motion/s**3)
    c, correlated = _inverse_tail(s, radial, q, b, weighted_speed, motion)
    dc = (t*dt*(1+s+s*s)/(2*s**3*(1+s)) + dq/2).min(correlated)

    def remainder(z):
        # Contract before charging the scalar change of denominator.
        w = z*gain
        dot = dual_product(w, unit).reshape(len(z), -1).sum(axis=1)
        u = norm(w[0])*rv
        du = norm(w[1:])*rv + norm(w[0])*gv
        if scalar_only:
            pr, pg = project(w)
            u, du = u.min(pr), du.min(pg)
        return u*b + abs(dot[0])*c, du*b + u*db + norm(dot[1:])*c + abs(dot[0])*dc

    out.connect((x,), pullback, remainder, "normalization")
    if scalar_only:
        from .bands import normalized

        # beta = -<ell, delta x> + residual, |residual| <= c.
        # Store the reference derivative of ell for the same coordinate
        # tangent budget used in the pullback above.
        ell = center(dual_product(weights*unit, inv_d))
        normalized(x, gain, d, norm(inv_d[1:]), unit, rv, gv, b, db, out, ell, c, dc)
    return out


def bilinear_errors(x, y, xv, xj, yv, yj):
    """Bounds for a norm-one bilinear map with one argument fixed at the center."""
    r = xv * y.r + yv * x.r + x.r * y.r
    g = xv * y.g + xj * y.r + yv * x.g + yj * x.r + x.g * y.r + x.r * y.g
    return r, g


def transport_product(out, x, y, xv, xj, yv, yj, product, pullback, gain=1):
    """First variation of a bilinear map. Keep all mixed terms in the remainder."""
    if not x.terms and not y.terms:
        return out.connect((x, y), pullback, (gain*x.r*y.r, gain*(x.g*y.r+x.r*y.g)), "product")
    terms = {s: product(a, y.a) for s, a in x.terms.items()}
    for s, b in y.terms.items():
        terms[s] = terms.get(s, 0) + product(x.a, b)
    r = xv*y.rem.r + yv*x.rem.r + x.r*y.r
    g = xv*y.rem.g + xj*y.rem.r + yv*x.rem.g + yj*x.rem.r + x.g*y.r + x.r*y.g
    return out.track(terms, gain*r, gain*g, parents=(x, y), pullback=pullback,
                     local=(gain*x.r*y.r, gain*(x.g*y.r + x.r*y.g)))


def multiply(x, y):
    """Broadcast one scalar per channel group of x, e.g. a gate or head weight."""
    n = y.v.size
    shape = (len(x.a), -1, n, x.v.shape[-1] // n)
    u, v = x.a.reshape(shape), y.a.reshape(len(y.a), 1, n, 1)
    a = u * v[:1]
    a[1:] += u[:1] * v[1:]
    xv, yv = groups(x.v, n), maximum(y.v.flat)
    sizes = xv, groups(x.j, n), yv, groups(y.j, n)
    r, g = bilinear_errors(x, y, *sizes)
    out = Jet(a.reshape(x.a.shape), r, g, (xv + x.r) * y.gap + (yv + y.r) * x.gap)
    def pullback(z):
        z = z.reshape(shape)
        return (dual_product(z, v).reshape(x.a.shape),
                dual_product(z, u).sum(axis=(1, 3)).reshape(y.a.shape))

    if x.traced or y.traced:
        local = channel_remainder(x.r*y.r, x.g*y.r + x.r*y.g, n)
        return out.connect((x, y), pullback, local, "product")
    return transport_product(out, x, y, *sizes, lambda a, b: multiply(Jet(a), Jet(b)).a, pullback)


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
    result = Jet(out, r + dr * ru, g + dr * gu + dg * ru, gap)
    if not any(v.traced for v in (*logits, *us)):
        return finish(result)

    # J(p) = diag(p) - pp^T on the real edges. At fixed shift ||J|| <= 1/2,
    # ||J(p')-J(p)|| <= 3 ||p'-p||. Changing the detached maximum moves
    # only the null logit, with real-column norm at most 'null'.
    rp = 3*rz**2/4 + null*rz
    gp = 3*dr*gz + (3*rp + dr**2)*tangent
    uv, uj = groups(u[:, 0], heads), groups(u[:, 1:], heads)
    local = (rp*uv + dr*ru, gp*uv + rp*uj + dg*ru + dr*gu)

    def pullback(z):
        vec = z.reshape(len(z), -1, heads, z.shape[-1]//heads)
        scores, messages = [], []
        for i, v in enumerate(us):
            direction = dual_product(vec, (v.a-out).reshape(vec.shape)).sum(axis=(1, 3))
            scores.append(dual_product(direction, weights[:, i]))
            messages.append(dual_product(vec, weights[:, i, None, :, None]).reshape(z.shape))
        return (*scores, *messages)

    return finish(result.connect((*logits, *us), pullback, local, "attention"))
