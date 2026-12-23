"""Spherical attention scores with a shared radial modulation and per-head LayerNorm."""

import numpy as np
from flint import arb

from .jets import Jet, _activation, dual_product, groups, hypot, matrix, maximum, multiply, norm, spectral


def _mean(x):
    return x.sum(axis=-1, keepdims=True) / x.shape[-1]


def _derivatives(a, gain, bias, eps, slope, weights):
    """Score, gradient with respect to a head and its Cartesian derivative."""
    width = a.shape[-1]
    centered = a[0] - _mean(a[0])
    scale = np.array([((v @ v)/width + eps).sqrt() for v in centered], dtype=object)
    s = scale[:, None]
    z = centered/s
    arg = gain*z + bias
    phi, dphi, blend = _activation(arg, sigmoid=False, slope=slope)
    sig, dsig, _ = _activation(arg, sigmoid=True, slope=0)
    d2phi = blend*dsig*(2+arg*(1-2*sig))
    b = weights*gain*dphi
    gradient = (b-_mean(b)-z*_mean(z*b))/s
    value = (weights*phi).sum(-1)
    jac = (a[1:]*gradient).sum(-1)

    # Follow the reference tangent through both maps. In particular
    # the denominator also moves when a radial feature changes.
    velocity = a[1:]-_mean(a[1:])
    relative = _mean(velocity*z)/s
    dz = velocity/s - z*relative
    db = weights*gain**2*d2phi*dz
    dg = (db-_mean(db)-z*_mean(db*z+dz*b)-dz*_mean(z*b))/s - gradient*relative
    return np.vstack([value, jac]), gradient, dg, velocity, scale, b-_mean(b), blend


def _curvatures(scale, radii, gradients, gain, blend, weights, eps):
    """Head-wise upper bounds for the second and third derivatives.

    Center first. The normalization is a restriction of the unit-vector
    map in one extra dimension, scaled by sqrt(width). Its second and
    third derivative gains are bounded by 2/sqrt(3) and 3 on the unit
    sphere. The guide derives the bounds and the chain rule below.
    """
    width = weights.shape[1]
    root, denom = arb(width).sqrt(), arb(3*width).sqrt()
    hessians, thirds = [], []
    for row, d, r, b in zip(weights, scale, radii, gradients, strict=True):
        floor = max(arb(eps).sqrt().lower(), (d-r/root).lower())
        h = blend*maximum(row*gain**2)/2
        t = 9*blend*maximum(row*gain**3)/8
        grad = norm(b) + h*r/floor
        hessians.append((h+2*grad/denom)/floor**2)
        thirds.append((t+6*h/denom+3*grad/width)/floor**3)
    return hessians, thirds


def _moving_gain(grouped, radial, effective, dg):
    """Stack the signed coordinate derivatives of all score rows."""
    rows = []
    for h in range(grouped.shape[1]):
        change = matrix(dg[:, h])*matrix(grouped[:, h].T)
        rows.append(np.array(change.tolist(), dtype=object)*radial.v + radial.j*effective[:, h])
    return spectral(matrix(np.concatenate(rows)))


def _weighted_gain(modulated, coefficients, width):
    """Enclose sum_i c_i ||M_i e||^2 by one squared spectral gain."""
    diagonal = np.repeat([c.abs_upper().sqrt() for c in coefficients], width)
    return spectral(matrix(modulated*diagonal))


def normalized_scores(x, radial, projection, gain, bias, eps, slope, weights):
    """Compose the radial gate, projection, head norms and score on one edge."""
    if radial.r != 0 or radial.g != 0 or radial.gap != 0 or eps <= 0 or radial.a.shape != x.a.shape:
        raise ValueError("Expected matching invariant radial gates and positive epsilon.")
    heads, width = weights.shape
    a = projection.apply(multiply(x, radial).a).reshape(len(x.a), heads, width)
    score, gradient, dg, velocity, scale, b, blend = _derivatives(a, gain, bias, eps, slope, weights)

    # A constant shift of any head has no effect. Bound its centred
    # displacement and the joint norm on the stacked disjoint slices.
    raw = np.asarray(projection.w.tolist(), dtype=object)
    grouped = raw.reshape(x.v.size, heads, width)
    grouped = grouped-_mean(grouped)
    modulated = grouped.reshape(raw.shape)*radial.v[:, None]
    effective = (grouped*gradient).sum(-1)
    k = spectral(matrix(effective*radial.v[:, None]))
    u = spectral(matrix(modulated))
    dr = groups(radial.j, radial.v.size)
    ra = u*x.r
    gate_speed = projection.gain.min(spectral(matrix(grouped.reshape(raw.shape))))*dr
    ga = u*x.g + gate_speed*x.r
    radii = [spectral(matrix(modulated[:, i*width:(i+1)*width])).min(u)*x.r for i in range(heads)]
    speed = [norm(velocity[:, i]) for i in range(heads)]
    hessians, thirds = _curvatures(scale, radii, b, gain, blend, weights, eps)

    # For example, sum_i H_i^2 ||e_i||^4 <= max_i (H_i r_i)^2 ||e||^2.
    h = [coeff*r for coeff, r in zip(hessians, radii, strict=True)]
    t = [coeff*r*v for coeff, r, v in zip(thirds, radii, speed, strict=True)]
    peak = maximum(h)
    r = k*x.r + peak*ra/2
    separate = spectral(matrix(effective))*dr*x.r
    mixed = separate + groups(dg.reshape(len(x.j), -1), heads)*ra
    mixed = mixed.min(_moving_gain(grouped, radial, effective, dg)*x.r)
    # For the first-order fallback, sum over all head velocities.
    # A head radius and the maximum velocity can peak on different rows.
    direct = maximum(c*v for c, v in zip(hessians, speed, strict=True))*ra
    direct = direct.min(peak*norm(velocity))
    g = k*x.g + peak*ga + (mixed+maximum(t)*ra/2).min(separate+direct)

    # The global slope bound remains useful near the constant subspace.
    slopes = [norm(row*gain)*11/8 for row in weights]
    limit = maximum(slopes)/arb(eps).sqrt()
    r = r.min(2*arb(width).sqrt()*hypot(slopes))
    g = g.min(norm(score[1:])+limit*(norm(velocity)+ga))
    out = Jet(score, r.upper(), g.upper(), (k+peak*u).min(limit*u)*x.gap)
    if not x.traced:
        return out
    grad = np.concatenate([gradient[None], dg])

    def pullback(z):
        adjoint = dual_product(z[:, :, None], grad).reshape(len(z), -1)
        return (dual_product(projection.apply(adjoint, transpose=True), radial.a),)

    def remainder(z):
        # The same Taylor remainder is contracted once, including
        # the motion of the output adjoint and the head activations.
        c = [abs(z[0, i])*hessians[i] for i in range(heads)]
        dc = [norm(z[1:, i])*hessians[i] + abs(z[0, i])*thirds[i]*speed[i] for i in range(heads)]
        # The projection can send one displacement into several heads.
        # Contract the full weighted sum before taking a norm.
        w = _weighted_gain(modulated, c, width)
        dw = _weighted_gain(modulated, dc, width)
        dv = (w*x.g + maximum(c).sqrt()*gate_speed*x.r).min(maximum(c).sqrt()*ga)
        return (w*x.r)**2/2, w*x.r*dv + (dw*x.r)**2/2

    return out.connect((x,), pullback, remainder, "normalized_scores")
