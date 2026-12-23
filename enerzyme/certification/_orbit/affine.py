"""Taylor bounds for SiLU and SwiGLU fed by a shared affine input."""

import numpy as np

from .jets import groups, matrix, maximum, norm, spectral


def _block(a, b):
    """Operator norm of a nonnegative two by two block with a zero lower diagonal."""
    return (a + (a*a + 4*b*b).sqrt())/2


def _rows(w):
    return np.array([norm(row) for row in w], dtype=object)


def _derivatives(u):
    s = np.array([1/(1+(-t).exp()) for t in u], dtype=object)
    p = s*(1-s)
    return s+u*p, p*(2+u*(1-2*s)), p*(3*(1-2*s)+u*(1-6*p))


def _gain(weight, rows):
    return spectral(matrix(rows[:, None]*weight))


def _quadratic(weight, diagonal):
    # For a coordinate-valued Hessian K_i, bound ||sum K_i e_i^2||
    # by sum ||K_i|| e_i^2 before pulling back through the common input.
    return spectral(matrix(weight.T) * matrix(diagonal[:, None]*weight))


def affine_silu(x, out, derivative):
    """Intersect with a bound on the full SiLU(Wx+b) vector perturbation."""
    layer = x.variation.affine
    source, = x.variation.parents
    w = np.array(layer.w.transpose().tolist(), dtype=object)
    r, g = source.r, source.g
    # sum_i (w_i e)^4 <= max_i ||w_i||^2 ||W||^2 ||e||^4
    pair = maximum(_rows(w))*layer.gain
    first = _gain(w, derivative[0])
    tangent = _gain(w, _rows(derivative[1:].T))
    change = pair*r/2
    curvature = 9*pair*groups(x.j, len(w))/8
    out.r = out.r.min((first+change/2)*r).upper()
    out.g = out.g.min((first+change)*g + tangent*r + curvature*r*r/2).upper()


def _gate_hessian(p, q, u, v, r):
    """Coefficients of pp^T and pq^T+qp^T and their variation.

    The last two pairs bound the change of each coefficient and
    its reference tangent at x + t e, divided by t, for ||e|| <= r.
    """
    first, second, third = _derivatives(u[0])
    du, dv = _rows(p)*r, _rows(q)*r
    su, sv = _rows(u[1:].T), _rows(v[1:].T)
    a, b = second*v[0], first
    da, db = third*v[0]*u[1:] + second*v[1:], second*u[1:]
    ca, cb = 9*du*abs(v[0])/8 + dv/2, du/2
    ea = (2*du*abs(v[0]) + 9*dv/8)*su + 9*du*sv/8
    eb = 9*du*su/8
    return (a, b), (da, db), (ca, cb), (ea, eb)


def joint_remainder(x, width, *, gated):
    """Bound a scalar functional on the input ball before channel expansion.

    The preactivation is (u, v) = (P, Q) y + b. With no gate use v=1.
    Pull the *signed* reference Hessian through (P, Q) before taking
    any norms. Along y+t e, bound its change by t times a positive
    quadratic form. Retain the derivative of the output adjoint too.
    """
    if not x.traced or x.variation.affine is None or x.v.ndim != 1:
        return None
    source, = x.variation.parents
    layer = x.variation.affine
    if source.v.size > width or source.r == 0:
        # A tall Hessian pullback is useful on expanding projections.
        # For compressions keep the original independent block bound.
        return None
    w = np.array(layer.w.transpose().tolist(), dtype=object)
    p = w[:width]
    r, g = source.r, source.g
    # |SiLU''| <= 1/2, |SiLU'''| <= 9/8 and |SiLU''''| <= 2.
    # For the last inequality write s=sigmoid, p=s(1-s). Then
    # SiLU'''' = p[4(1-6p) + u(1-2s)(1-12p)], |u|p <= 1/e.
    if gated:
        q = w[width:2*width]
        data = _gate_hessian(p, q, x.a[:, :width], x.a[:, width:2*width], r)
        (a, b), (da, db), (change_a, change_b), (speed_a, speed_b) = data
    else:
        u, uj = x.v[:width], x.j[:, :width]
        _, second, third = _derivatives(u)
        du, speed = _rows(p)*r, _rows(uj.T)
        a, da = second, third*uj
        change_a, speed_a = 9*du/8, 2*du*speed

    def shifted(weights):
        effective = weights[:, None]*p
        if not gated:
            return _quadratic(p, weights)
        return spectral(matrix(p.T)*matrix(effective) + matrix(q.T)*matrix(weights[:, None]*q))

    def contracted(diagonal, off=None):
        h = matrix(p.T)*matrix(diagonal[:, None]*p)
        if gated:
            cross = matrix(p.T)*matrix(off[:, None]*q)
            h += cross + cross.transpose()
        return h

    def bound(z):
        # The value Hessian is sum_i z_i [a_i p_i p_i^T +
        # b_i (p_i q_i^T + q_i p_i^T)]. The other output channels
        # possibly produced by the same affine map play no part here.
        h0 = spectral(contracted(a*z[0], b*z[0] if gated else None))
        az = abs(z[0])
        dz = _rows(z[1:].T)
        change = az*change_a
        diagonal = a*z[1:]+da*z[0]
        drift = _rows(diagonal.T)
        extra = dz*change_a + az*speed_a
        if gated:
            off = b*z[1:]+db*z[0]
            drift = np.array([_block(t, s) for t, s in zip(drift, _rows(off.T), strict=True)], dtype=object)
            extra = np.array([_block(t, s) for t, s in zip(extra, dz*change_b + az*speed_b, strict=True)], dtype=object)
            change = np.array([_block(t, s) for t, s in zip(change, az*change_b, strict=True)], dtype=object)
        h1 = shifted(change)
        tangent = shifted(drift+extra/3)
        # Form one signed Hessian per coordinate only when the tangent
        # term could contribute appreciably. Cauchy-Schwarz gives
        # sum_j (e^T A_j e)^2 <= ||e||^2 e^T (sum_j A_j^T A_j) e.
        if len(z) > 1 and tangent*r > (h0+h1/2)*g/8:
            gram = None
            for i, row in enumerate(diagonal):
                h = contracted(row, off[i] if gated else None)
                square = h.transpose()*h
                gram = square if gram is None else gram+square
            tangent = tangent.min(spectral(gram).sqrt()+shifted(extra)/3)
        # Differentiating with respect to e gives an integral of H with
        # weight 1. For the reference path and z the weight is (1-t).
        return (h0+h1/3)*r*r/2, (h0+h1/2)*r*g + tangent*r*r/2

    return bound


def gate_variation(p, q, u, v, r, g, down):
    """Vector Taylor remainder after the signed channel readout."""
    (a, b), (da, db), change, dchange = _gate_hessian(p, q, u, v, r)
    pn, qn = _rows(p), _rows(q)
    pt, qt = matrix(p.T), matrix(q.T)

    # For a signed readout D the Gram of the stack of D(A P+B Q)
    # across tangents is a sum with the pair weights D^T D.
    d = np.array((down.w*down.w.transpose()).tolist(), dtype=object)
    pp = np.array((pt.transpose()*pt).tolist(), dtype=object)
    qq = np.array((qt.transpose()*qt).tolist(), dtype=object)
    pq = np.array((pt.transpose()*qt).tolist(), dtype=object)

    def gram(x, y, *, hessian=False):
        def dot(a, b):
            return np.array((matrix(a.T)*matrix(b)).tolist(), dtype=object)

        xx, xy, yy = dot(x, x), dot(x, y), dot(y, y)
        if hessian:
            # The rows of H_i have coefficients (x_i p_i+y_i q_i, y_i p_i).
            xx = xx*pp + xy*pq + (xy*pq).T + yy*qq
            xy = xy*pp + yy*pq.T
            yy = yy*pp
        cross = pt*matrix(d*xy)*qt.transpose()
        m = pt*matrix(d*xx)*pt.transpose() + qt*matrix(d*yy)*qt.transpose()
        return spectral(m+cross+cross.transpose()).sqrt()

    def drift(x, y):
        # Weighted Cauchy-Schwarz for left*|p e| + right*|q e|.
        left, right = pn*x + qn*y, pn*y
        z = pt*matrix(((left+right)*left)[:, None]*p) + qt*matrix(((left+right)*right)[:, None]*q)
        return spectral(z).sqrt()*down.gain

    speed = gram(a*u[1:] + b*v[1:], b*u[1:])
    h = gram(a[None, :], b[None, :], hessian=True)
    dh = gram(da, db, hessian=True)
    th = drift(*change)
    tdh = drift(*dchange)
    return (h+th/3)*r*r/2, speed*r + (h+th/2)*r*g + (dh+tdh/3)*r*r/2
