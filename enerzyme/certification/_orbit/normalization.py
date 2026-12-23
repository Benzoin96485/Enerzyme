"""Weighted normalization with a signed radial and tangent decomposition."""

import numpy as np
from flint import arb

from .jets import Jet, dual_product, hypot, maximum, norm, tangent_gain


def _support(first, second, plus, minus):
    """Joint Euclidean or operator bound from four scalar projections.

    The closest tested line is at most pi/8 from any maximizing direction,
    including a left singular vector of the two-row Jacobian.
    """
    diagonal = plus.max(minus)/arb(2).sqrt()
    return first.max(second).max(diagonal)/(arb(1)/8).cos_pi()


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
    motion = tangent_gain(weights*unit[1:])*rv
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

    # Augment W^1/2 u by sqrt(eps)/d, so that p has norm one.
    # For z=W^1/2 eta and L=<p,z>, split z = L p + z_perp.
    # The normalized remainder is beta z_perp - D p.
    cosine_drop = (q/(2*s)).min(arb(2))
    if q < 1:
        cosine_drop = cosine_drop.min(q/(1+(1-q).sqrt()))
    drift_drop = extent*weighted_speed/s**2 + ((radial+q)/s).min(extent)*motion/s**2
    roots = np.frompyfunc(lambda a: a.sqrt(), 1, 1)(weights)
    oscale = maximum((gain/roots).flat)
    pgrad = hypot([norm(unit[1:]*roots), arb(eps).sqrt()*norm(inv_d[1:])])
    out.r = out.r.min(oscale*(2*cosine_drop).sqrt()).upper()
    out.g = out.g.min(oscale*(weighted_speed/s + hypot([b*pgrad, motion/s]))).upper()

    def remainder(z):
        # Contract before charging the scalar change of denominator.
        w = z*gain
        dot = dual_product(w, unit).reshape(len(z), -1).sum(axis=1)
        u = norm(w[0])*rv
        du = tangent_gain(w[1:])*rv + norm(w[0])*gv
        # Project the force functional perpendicular to the reference
        # direction while preserving its coordinate derivative.
        perp = w - dual_product(weights*unit, dot.reshape(shape))
        r_perp = norm(perp[0])*rv
        d_perp = norm(perp[0])*gv + tangent_gain(perp[1:])*rv
        if scalar_only:
            pr, pg = project(perp)
            r_perp, d_perp = r_perp.min(pr), d_perp.min(pg)
            u = u.min(pr + abs(dot[0])*radial)
            du = du.min(pg + abs(dot[0])*d_radial + norm(dot[1:])*radial)
        # Intersect the two identities for the same remainder.
        old_r = u*b + abs(dot[0])*c
        old_g = du*b + u*db + norm(dot[1:])*c + abs(dot[0])*dc
        new_r = r_perp*b + abs(dot[0])*cosine_drop
        new_g = d_perp*b + r_perp*db + norm(dot[1:])*cosine_drop + abs(dot[0])*drift_drop
        # The leading product in beta*e is -L*e. The two projections
        # share the same perturbation. Bound their scaled 2-vector
        # and its coordinate Jacobian in four directions on a half-circle.
        if scalar_only and radial > 0 and r_perp > 0:
            scale = (r_perp/radial).upper()
            q1, a1 = project(perp + scale*weights*unit)
            q2, a2 = project(perp - scale*weights*unit)
            radius = _support(r_perp, scale*radial, q1, q2)
            speed = _support(d_perp, scale*d_radial, a1, a2)
            prod_r = radius**2/(2*scale)
            prod_g = radius*speed/scale
            new_r = new_r.min(prod_r + c*r_perp + abs(dot[0])*cosine_drop)
            new_g = new_g.min(prod_g + c*d_perp + dc*r_perp
                              + norm(dot[1:])*cosine_drop + abs(dot[0])*drift_drop)
        return old_r.min(new_r), old_g.min(new_g)

    out.connect((x,), pullback, remainder, "normalization")
    if scalar_only:
        from .bands import normalized

        # beta = -<ell, delta x> + residual, |residual| <= c.
        # Store the reference derivative of ell for the same coordinate
        # tangent budget used in the pullback above.
        ell = center(dual_product(weights*unit, inv_d))
        normalized(x, gain, d, norm(inv_d[1:]), unit, rv, gv, b, db, out, ell, c, dc)
    return out
