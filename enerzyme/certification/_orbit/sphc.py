"""Local transfers on degree 1, 2, 3 spherical coordinate blocks."""

import math

from flint import arb
import numpy as np
import torch

from enerzyme.models.mp.basis.angular import RealSphericalHarmonics
from enerzyme.models.mp.basis.envelope import Envelope
from enerzyme.models.mp.recipe.geometry import Geometry

from .inputs import require
from .jets import (
    Jet, Linear, balls, bilinear_errors, cat, constant, dual_product, maximum, multiply,
    norm, transport_product, zeros,
)
from .network import array

SIZES = (3, 5, 7)
SLICES = (slice(0, 3), slice(3, 8), slice(8, 15))


def _harmonics(vec, distance):
    """Integral tesseral polynomials with the actual Python coefficients."""
    u = vec[0] / distance
    du = (vec[1:] - (vec[1:] @ u)[:, None] * u) / distance
    x, y, z = [Jet(col[:, None]) for col in np.vstack([u, du]).T]
    one = constant(balls([1]), len(du))
    xx, yy, zz = (multiply(t, t) for t in (x, y, z))
    xy, yz, xz = multiply(x, y), multiply(y, z), multiply(x, z)
    q = xx + yy.scale(-1)
    p = zz.scale(5) + one.scale(-1)
    a, b, c, d = [arb(math.sqrt(f)) for f in (3, 5/8, 15, 3/8)]
    blocks = [
        cat([y, z, x]),
        cat([xy.scale(a), yz.scale(a), (zz.scale(3) + one.scale(-1)).scale(arb(1)/2),
             xz.scale(a), q.scale(a/2)]),
        cat([multiply(y, xx.scale(3) + yy.scale(-1)).scale(b), multiply(xy, z).scale(c),
             multiply(y, p).scale(d), multiply(z, zz.scale(5) + one.scale(-3)).scale(arb(1)/2),
             multiply(x, p).scale(d), multiply(z, q).scale(c/2),
             multiply(x, xx + yy.scale(-3)).scale(b)]),
    ]
    # The stored square roots multiply individual components. The common
    # degree scale may be rounded without breaking the transformation law.
    residuals = [arb(0), abs(a/arb(3).sqrt()-1),
                 maximum([b/(arb(5)/8).sqrt()-1, c/arb(15).sqrt()-1, d/(arb(3)/8).sqrt()-1])]
    result = []
    for degree, (block, delta) in enumerate(zip(blocks, residuals, strict=True), 1):
        scale = arb(math.sqrt((2*degree+1)/(4*math.pi)))
        r = 2*scale*delta
        # Addition theorem for the unit-norm degree block and its
        # spherical gradient. Both endpoints contribute to the Jacobian.
        g = r * arb(2*degree*(degree+1)).sqrt() / distance
        result.append(Jet(block.a*scale, r, g))
    return cat(result)


def _edge(pos, offset, i, j, basis):
    vec = zeros((pos.size+1, 3))
    vec[0] = pos[j] + offset - pos[i]
    vec[1+3*i:4+3*i] = -balls(np.eye(3))
    vec[1+3*j:4+3*j] = balls(np.eye(3))
    squared = vec[0] @ vec[0]
    distance = squared.sqrt()
    r = (squared + arb(3e-30)).sqrt()
    require(distance > 1e-12 and r < basis.cutoff_sr, "Expected interior edges above the unit-vector clamp.")
    sh = _harmonics(-vec, distance)
    x = r / basis.cutoff_sr
    dx = (vec[1:] @ (vec[0]/r)) / basis.cutoff_sr
    angle = arb(math.pi)*x
    window = Jet(np.concatenate([[(1+angle.cos())/2], -arb(math.pi)*angle.sin()/2 * dx])[:, None])
    n, v = array(basis.n), array(basis.v)
    rb = np.array([(c + a*x.log() + b*(1-x).log()).exp()
                   for c, a, b in zip(array(basis.logc), n, v, strict=True)], dtype=object)
    basis_jet = Jet(np.vstack([rb, dx[:, None]*rb*(n/x - v/(1-x))]))
    return sh, window, multiply(basis_jet, window)


def coordinate_inputs(graph, model, basis, offsets):
    geo = model.embed.geometry
    require(model.recipe_spec["edge_convention"] == model.requires.edge_convention == "receiver_i"
            and model.embed.window is None and type(geo) is Geometry and geo.edge_sign == -1
            and type(geo.harmonics) is RealSphericalHarmonics and geo.harmonics.degrees == [1, 2, 3],
            "Unexpected spherical coordinate source.")
    for block in model.blocks:
        w = block.window
        require(not block.needs_window or (type(w) is Envelope and w.kind == "cosine" and w.cuton == 0
                and w.cutoff == basis.cutoff_sr and w.c3 is None), "Expected matching cosine envelopes.")
    graph.initial["chi"] = [constant(zeros((15,)), graph.dim) for _ in graph.species]
    graph.fixed["sh"] = []
    for k, (i, j, off) in enumerate(zip(graph.receivers, graph.senders, offsets, strict=True)):
        require(i != j, "Self edges are outside the unit-vector domain.")
        sh, window, rbf = _edge(graph.pos, off, i, j, basis)
        graph.incoming[i].append(k)
        graph.fixed["sh"].append(Jet(sh.a) if graph.fixed_pose else sh)
        graph.windows.append(window)
        graph.rbfs.append(rbf)
    require(all(graph.incoming), "Each receiver must have a nonempty neighborhood.")


def head_maps(layer, rows):
    maps = [Linear(w.T) for w in array(layer.weight)]
    gain = maximum(m.gain for m in maps)

    def apply(a, transpose=False):
        slices = np.split(a, layer.heads, axis=-1)
        return np.concatenate([m.apply(s, transpose=transpose) for m, s in zip(maps, slices, strict=True)], axis=-1)

    result = []
    for x in rows:
        out = Jet(apply(x.a), gain*x.r, gain*x.g, gain*x.gap)
        result.append(out.transport(x, apply, gain, lambda z: apply(z, True)))
    return result


def _blocks(a):
    return maximum(norm(a[..., s]) for s in SLICES)


def gate(x, y):
    b = np.repeat(y.a, SIZES, axis=-1)
    a = x.a*b[:1]
    a[1:] += x.v*b[1:]
    u, v = _blocks(x.v), maximum(y.v)
    sizes = u, _blocks(x.j), v, maximum(norm(col) for col in y.j.T)
    r, g = bilinear_errors(x, y, *sizes)
    out = Jet(a, r, g, (u+x.r)*y.gap + (v+y.r)*x.gap)
    def pullback(z):
        gy = dual_product(z, x.a)
        return dual_product(z, b), np.stack([gy[:, s].sum(axis=1) for s in SLICES], axis=1)

    return transport_product(out, x, y, *sizes, lambda a, b: gate(Jet(a), Jet(b)).a, pullback)


def invariants(layer, rows):
    c = array(layer.cg_rep)
    expected = torch.eye(3, dtype=torch.double).repeat_interleave(torch.tensor(SIZES), dim=0)
    require(torch.equal(layer.segment_sum_matrix, expected) and all(all(q == c[s][0] for q in c[s]) for s in SLICES),
            "Expected a scalar multiple of the identity in each spherical contraction.")
    k = maximum(c)

    def product(a, b):
        u = a * (c*b[0])
        u[1:] += b[1:] * (c*a[0])
        return np.stack([u[:, s].sum(axis=1) for s in SLICES], axis=1)

    result = []
    for x in rows:
        u = _blocks(x.v)
        sizes = (u, _blocks(x.j))*2
        r, g = bilinear_errors(x, x, *sizes)
        out = Jet(product(x.a, x.a), k*r, k*g, 2*k*(u+x.r)*x.gap)
        def pullback(z, values=x.a):
            return (dual_product(np.repeat(z, SIZES, axis=-1), values)*c,)*2

        result.append(transport_product(out, x, x, *sizes, product, pullback, gain=k))
    return result
