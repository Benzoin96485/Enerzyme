"""Shared linear, geometric and nonlinear enclosures for the rotation interpreter."""

from contextlib import contextmanager
from functools import lru_cache

import numpy as np
from flint import arb

from enerzyme.models.mp.recipe.spherical_bounds import product_bound

from .frames import Frame
from .angular import Product
from .jets import (
    Jet,
    Linear,
    activate,
    balls,
    dual_product,
    groups,
    matrix,
    maximum,
    multiply,
    norm,
    spectral,
    zeros,
)
from .normalization import normalize


def array(t):
    return balls(t.detach().cpu().numpy())


@lru_cache(maxsize=64)
def linear(mod):
    return Linear(array(mod.weight), None if mod.bias is None else array(mod.bias))


@lru_cache(maxsize=16)
def degree_maps(mod):
    return [Linear(w) for w in array(mod.weight)]


def degree_linear(x, mod, layers=None, *, folded_bias=False):
    if layers is None:
        layers = degree_maps(mod)
    a = np.concatenate([layer.apply(x.a[:, k * k : (k + 1) ** 2]) for k, layer in enumerate(layers)], 1)
    if not folded_bias and mod.bias is not None and mod.bias.count_nonzero().item():
        a[0, 0] += array(mod.bias).flatten()
    gain = maximum(layer.gain for layer in layers)
    out = Jet(a, gain * x.r, gain * x.g, gain * x.gap)

    def pullback(z):
        return (np.concatenate([layer.apply(z[:, k*k:(k+1)**2], transpose=True)
                                for k, layer in enumerate(layers)], 1),)

    if x.bands is not None:
        x.bands.linear(tuple(layer.w for layer in layers), gain).attach(out)
    return out.connect((x,), pullback)


@lru_cache(maxsize=8)
def order_maps(mod):
    extra = mod.extra_m0_out_channels or 0
    weight, bias = array(mod.fc_m0.weight), array(mod.fc_m0.bias)
    layers = [Linear(weight[extra:], bias[extra:])]
    for pair in mod.so2_m_linear:
        u, v = np.split(array(pair.fc.weight), 2)
        layers.append(Linear(np.block([[u, -v], [v, u]])))
    return layers


def order_linear(x, mod):
    layers = order_maps(mod)
    n = len(x.a)
    parts = [layers[0].apply(x.a[:, :3].reshape(n, -1))]
    for layer, row in zip(layers[1:], (slice(3, 7), slice(7, 9)), strict=True):
        parts.append(layer.apply(x.a[:, row].reshape(n, -1)))
    gain = maximum(layer.gain for layer in layers)
    out = Jet(np.concatenate(parts, 1).reshape(n, 9, -1), gain * x.r, gain * x.g, gain * x.gap)

    def pullback(z):
        rows = (slice(3), slice(3, 7), slice(7, 9))
        a = [layer.apply(z[:, row].reshape(n, -1), transpose=True)
             for layer, row in zip(layers, rows, strict=True)]
        return (np.concatenate(a, 1).reshape(x.a.shape),)

    return out.connect((x,), pullback)


@lru_cache(maxsize=8)
def extra_maps(layer, widths):
    # The zero-order map packs scores, scalar gates and spherical features.
    if sum(widths) != (layer.extra_m0_out_channels or 0):
        raise ValueError("inconsistent zero-order slices")
    rows = []
    start = 0
    for width in widths:
        span = slice(start, start + width)
        rows.append(Linear(array(layer.fc_m0.weight[span]), array(layer.fc_m0.bias[span])))
        start += width
    return rows


def layer_norm(x, mod):
    return normalize(
        x, np.array([arb(1) / x.v.size], dtype=object), array(mod.weight), array(mod.bias), mod.eps
    )


def sphere_norm(x, mod):
    idx = mod.expand_index.tolist()
    weight = array(mod.balance_degree_weight).reshape(-1, 1) / mod.num_channels
    if not all(all(w == row[0] for w in row) for row in np.split(weight.flatten(), [1, 4])):
        raise ValueError("moment is anisotropic")
    bias = zeros(x.v.shape)
    bias[0] = array(mod.affine_bias)
    return normalize(x, weight, array(mod.affine_weight)[idx], bias, mod.eps, scalar_only=True)


def seed(x):
    a = zeros((len(x.a), 9, x.v.size))
    a[:, 0] = x.a
    out = Jet(a, x.r, x.g, x.gap).connect((x,), lambda z: (z[:, 0],))
    return x.bands.seed().attach(out) if x.bands is not None else out


def scalar(x):
    def pullback(z):
        a = zeros(x.a.shape)
        a[:, 0] = z
        return (a,)

    out = Jet(x.a[:, 0], x.r, x.g, x.gap).connect((x,), pullback)
    return x.bands.scalar().attach(out) if x.bands is not None else out


def swiglu(x, width):
    if x.v.ndim != 1 or width <= 0 or x.v.size < 2 * width:
        raise ValueError("Expected two disjoint channel slices.")
    u, v = x.part(slice(width)), x.part(slice(width, 2 * width))
    phi = activate(u)
    out = multiply(phi, v)
    # Both legs are slices of one perturbation ball. The Hessian of
    # phi(u)*v has blocks [[phi''(u)*v, phi'(u)], [phi'(u), 0]].
    # Contract each block with its own output weight before maximizing.
    sig = np.array([1/(1+(-t).exp()) for t in u.v], dtype=object)
    slope = sig + u.v*sig*(1-sig)
    slope_j = sig*(1-sig)*(2+u.v*(1-2*sig))*u.j
    first = dual_product(np.vstack([slope, slope_j]), v.a)

    def pullback(z):
        grad = zeros(x.a.shape)
        grad[:, :width] = dual_product(z, first)
        grad[:, width:2*width] = dual_product(z, phi.a)
        return (grad,)

    def block(a, b):
        return (a+(a*a+4*b*b).sqrt())/2

    sizes = []
    for i in range(width):
        m = v.v[i].abs_upper()+x.r
        p = (slope[i].abs_upper()+x.r/2).min(arb(11)/8)
        du, dv = norm(u.j[:, i]), norm(v.j[:, i])
        sizes.append((block(m/2, p), block(dv/2 + 9*m*du/8, du/2)))

    # The shared input also tightens the forward radius. A row of the
    # derivative uses just the corresponding pair of channels.
    rows = np.stack([first, phi.a], axis=1)
    gain = groups(rows[0], width)
    tangent = groups(rows[1:], width)
    h = maximum(pair[0] for pair in sizes)
    dh = maximum(pair[1] for pair in sizes)
    out.r = out.r.min(gain*x.r + h*x.r**2/2).upper()
    out.g = out.g.min(gain*x.g + tangent*x.r + h*x.r*x.g + dh*x.r**2/2).upper()
    if not x.traced:
        return out

    from .affine import joint_remainder

    joint = joint_remainder(x, width, gated=True)

    def remainder(z):
        h = maximum(z[0, i]*bound for i, (bound, _) in enumerate(sizes))
        dh = maximum(norm(z[1:, i])*bound + abs(z[0, i])*tangent
                     for i, (bound, tangent) in enumerate(sizes))
        r, g = h*x.r**2/2, h*x.r*x.g + dh*x.r**2/2
        if joint is not None:
            rv, gv = joint(z)
            r, g = r.min(rv), g.min(gv)
        return r, g

    return out.connect((x,), pullback, remainder, "gated_product")


def geometry(pos, offset, i, j, basis, jd, *, edge_sign, cutoff=5, power=5, tables=None):
    n = pos.size
    vec = zeros((n + 1, 3))
    vec[0] = pos[j] + offset - pos[i]
    vec[1 + 3 * i : 4 + 3 * i] = -balls(np.eye(3))
    vec[1 + 3 * j : 4 + 3 * j] = balls(np.eye(3))
    r = (vec[0] @ vec[0] + arb(3e-30)).sqrt()
    if not r < cutoff:
        raise ValueError("expected an interior short-range edge")
    dr = vec[1:] @ (vec[0] / r)
    dx = r - array(basis.center)
    c = arb(basis.coeff.item())
    rb = np.array([(c * z * z).exp() for z in dx], dtype=object)
    rbf = Jet(np.vstack([rb, dr[:, None] * (2 * c * dx * rb)]))
    # Swapping endpoints negates the vector before applying the frame sign.
    # Flip its Cartesian derivatives together with the value and image offset.
    frame = Frame(-vec if edge_sign == 1 else vec, jd, tables=tables)
    if power is None:
        # The source program does not consume a radial window.
        return frame, None, rbf
    t = r / cutoff
    a, b, c = (power + 1) * (power + 2) // 2, power * (power + 2), power * (power + 1) // 2
    w = 1 - t**power * (a - b * t + c * t * t)
    dw = -(arb(power * a) / cutoff) * t**(power - 1) * (1 - t) ** 2 * dr
    return frame, Jet(np.hstack(([w], dw)).reshape(n + 1, 1)), rbf


def product(s, p, local=False):
    return Product(array(s), array(p), product_bound(s, p, 2, 2 if local else None, by_band=True))


@lru_cache(maxsize=4)
def grid_maps(expansion, contraction, grid_in, grid_out):
    if grid_in.bias is not None or grid_out.bias is not None:
        raise ValueError("grid maps must be homogeneous")
    left = matrix(array(grid_in.weight))
    right = matrix(array(grid_out.weight))

    def joined(a, b, bias=None):
        return Linear(np.array((a * b).tolist(), dtype=object), bias)

    # A trained expansion bias belongs to degree zero. Transform it by
    # the input channel map before sampling. The output bias is added once.
    bias = None
    if expansion.bias is not None and expansion.bias.count_nonzero().item():
        bias = np.asarray((left * matrix(array(expansion.bias).reshape(-1, 1))).entries(), dtype=object)
    up = [joined(left, matrix(w), bias if k == 0 else None) for k, w in enumerate(array(expansion.weight))]
    down = [joined(matrix(w), right) for w in array(contraction.weight)]
    return up, down


def scalar_branch(layer, contraction, x):
    # Contract the complete first variation of D (SiLU(Ux+a) * (Vx+b)).
    # Independent bounds on the two paths lose the signs of the weights.
    down = degree_maps(contraction)[0]
    z = linear(layer)(x)
    u, v = np.split(z.a, 2, axis=1)
    s = np.array([1 / (1 + (-a).exp()) for a in u[0]], dtype=object)
    phi, slope = u[0] * s, s + u[0] * s * (1 - s)
    out = v * phi
    out[1:] += u[1:] * slope * v[0]
    p, q = np.split(array(layer.weight), 2)
    derivative = matrix((slope * v[0])[:, None] * p + phi[:, None] * q)
    lip = spectral(derivative.transpose() * down.w)
    # |SiLU''| <= 1. Bound the change of its derivative times the nominal
    # coordinate tangent, using a separate maximum per channel.
    gain = linear(layer).gain
    vmax = maximum(v[0]) + z.r
    dmax = maximum(slope) + z.r
    variation = down.gain * gain * z.r * (vmax + dmax)
    tangent = down.gain * z.r * ((vmax + dmax) * groups(u[1:], len(s)) + dmax * groups(v[1:], len(s)))
    result = Jet(down.apply(out), (lip + variation / 2) * x.r, (lip + variation) * x.g + tangent,
                 (lip + variation) * x.gap)
    if x.traced:
        result.variation = down(swiglu(z, len(s))).variation
        error_r, error_g = variation*x.r/2, variation*x.g+tangent
        # The signed Gram matrices use quadratic space in the gate
        # width. Keep the block enclosure for wide projections.
        if x.r > 0 and len(s) <= 128:
            from .affine import gate_variation

            vr, vg = gate_variation(p, q, u, v, x.r, x.g, down)
            error_r, error_g = error_r.min(vr), error_g.min(vg)
            result.r = (lip*x.r + error_r).upper()
            result.g = (lip*x.g + error_g).upper()
        if x.bands is not None:
            maps = (derivative.transpose()*down.w,)
            x.bands.linear(maps, lip, error_r, error_g).attach(result)
    return result


def total(xs):
    return sum(xs[1:], xs[0])


@contextmanager
def fresh_maps():
    """Do not reuse a module's converted weights after a checkpoint or precision change."""
    caches = linear, degree_maps, order_maps, extra_maps, grid_maps
    for cache in caches:
        cache.cache_clear()
    try:
        yield
    finally:
        for cache in caches:
            cache.cache_clear()
