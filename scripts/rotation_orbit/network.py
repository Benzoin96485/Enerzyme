"""Arb replay of the shipped two-block EquiformerV3 source program.

Only the fixed recipe loaded by the driver is in scope. There is no
inference-time dispatch or architecture matching here.
"""

from functools import lru_cache

import numpy as np
import torch
from flint import arb

from enerzyme.models.mp.equivariant.rotation.wigner_jd import _Jd
from enerzyme.models.mp.recipe.spherical_bounds import product_bound

from .frames import Frame, jd_residual
from .angular import Product
from .ffn_grid import gated_grid
from .jets import (
    Jet,
    Linear,
    activate,
    balls,
    cat,
    constant,
    graph_attention,
    groups,
    matrix,
    maximum,
    multiply,
    normalize,
    normalized_scores,
    spectral,
    zeros,
)


def array(t):
    return balls(t.detach().cpu().numpy())


@lru_cache(maxsize=64)
def linear(mod):
    return Linear(array(mod.weight), None if mod.bias is None else array(mod.bias))


@lru_cache(maxsize=16)
def degree_maps(mod):
    return [Linear(w) for w in array(mod.weight)]


def degree_linear(x, mod, layers=None):
    if layers is None:
        layers = degree_maps(mod)
    a = np.concatenate([layer.apply(x.a[:, k * k : (k + 1) ** 2]) for k, layer in enumerate(layers)], 1)
    if mod.bias is not None and mod.bias.count_nonzero().item():
        a[0, 0] += array(mod.bias).flatten()
    gain = maximum(layer.gain for layer in layers)
    return Jet(a, gain * x.r, gain * x.g)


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
    return Jet(np.concatenate(parts, 1).reshape(n, 9, -1), gain * x.r, gain * x.g)


@lru_cache(maxsize=4)
def extra_maps(block):
    # The zero-order map packs scores, scalar gates and spherical features.
    layer = block.op_so2_linear_1
    stop = layer.extra_m0_out_channels
    split = block.op_alpha_dot.weight.numel()
    w, b = array(layer.fc_m0.weight), array(layer.fc_m0.bias)
    return Linear(w[:split], b[:split]), Linear(w[split:stop], b[split:stop])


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
    return Jet(a, x.r, x.g)


def scalar(x):
    return Jet(x.a[:, 0], x.r, x.g)


def swiglu(x, width):
    return multiply(activate(x.part(slice(width))), x.part(slice(width, 2 * width)))


def geometry(pos, offset, i, j, basis, jd):
    n = pos.size
    vec = zeros((n + 1, 3))
    vec[0] = pos[j] + offset - pos[i]
    vec[1 + 3 * i : 4 + 3 * i] = -balls(np.eye(3))
    vec[1 + 3 * j : 4 + 3 * j] = balls(np.eye(3))
    r = (vec[0] @ vec[0] + arb(3e-30)).sqrt()
    if not r < 5:
        raise ValueError("expected an interior short-range edge")
    dr = vec[1:] @ (vec[0] / r)
    dx = r - array(basis.center)
    c = arb(basis.coeff.item())
    rb = np.array([(c * z * z).exp() for z in dx], dtype=object)
    rbf = Jet(np.vstack([rb, dr[:, None] * (2 * c * dx * rb)]))
    t = r / 5
    w = 1 - t**5 * (21 - 35 * t + 15 * t * t)
    dw = -21 * t**4 * (1 - t) ** 2 * dr
    return Frame(vec, jd), Jet(np.hstack(([w], dw)).reshape(n + 1, 1)), rbf


def radial(block, rbf, src, dst):
    e = np.concatenate(
        [array(block.op_source_embedding.weight[src]), array(block.op_target_embedding.weight[dst])]
    )
    x = cat([rbf, constant(e, len(rbf.j))])
    for mod in block.op_rad_func.net:
        if isinstance(mod, torch.nn.Linear):
            x = linear(mod)(x)
        elif isinstance(mod, torch.nn.LayerNorm):
            x = layer_norm(x, mod)
        elif isinstance(mod, torch.nn.SiLU):
            x = activate(x)
        else:
            raise ValueError(type(mod))
    return x


def product(s, p, local=False):
    return Product(array(s), array(p), product_bound(s, p, 2, 2 if local else None, by_band=True))


def edge(block, pair, rad, frame, local):
    # The radial network is independent of the orientation.
    if rad.r != 0 or rad.g != 0:
        raise ValueError("unexpected orientation dependence of radial features")
    k = len(pair.a)
    # Apply the gate first to charge the frame error on the actual
    # modulated features in the value and scalar-gate branches.
    gates = rad.a.reshape(k, 3, -1)[:, [0, 1, 1, 1, 2, 2, 2, 2, 2]]
    gated = frame.apply(multiply(pair.view(-1), Jet(gates.reshape(k, -1))).view(9, -1))
    a = order_linear(gated, block.op_so2_linear_1)
    width = a.v.shape[-1] // 2
    projection, gate_map = extra_maps(block)
    scalar_gates = gate_map(Jet(gated.a[:, :3].reshape(k, -1), gated.r, gated.g))
    # For scores, commute the degree-wise gate through the Wigner blocks
    # to contract it with the full score derivative on the m=0 rows.
    rotated = frame.apply(pair)
    zonal = Jet(rotated.a[:, :3].reshape(k, -1), rotated.r, rotated.g)
    norm = block.op_alpha_norm
    scores = normalized_scores(
        zonal,
        rad,
        projection,
        array(norm.weight),
        array(norm.bias),
        norm.eps,
        arb(block.op_activated.alpha),
        array(block.op_alpha_dot.weight),
    )
    beta = activate(scalar_gates.part(slice(2 * width, None)), sigmoid=True)
    z = local(a.part(slice(width)), a.part(slice(width, None)), frame.twist)
    act = multiply(z, beta) + seed(swiglu(scalar_gates, width))
    return scores, order_linear(act, block.op_so2_linear_2)


@lru_cache(maxsize=4)
def grid_maps(block):
    if block.op_grid_linear_1.bias is not None or block.op_grid_linear_2.bias is not None:
        raise ValueError("grid maps must be homogeneous")
    if block.op_up.bias.count_nonzero().item():
        raise ValueError("expected zero scalar up bias")
    left = matrix(array(block.op_grid_linear_1.weight))
    right = matrix(array(block.op_grid_linear_2.weight))

    def joined(a, b):
        return Linear(np.array((a * b).tolist(), dtype=object))

    up = [joined(left, matrix(w)) for w in array(block.op_up.weight)]
    down = [joined(matrix(w), right) for w in array(block.op_down.weight)]
    return up, down


def scalar_branch(block, x):
    # Contract the complete first variation of D (SiLU(Ux+a) * (Vx+b)).
    # Independent bounds on the two paths lose the signs of the weights.
    layer = block.op_scalar_mlp
    down = degree_maps(block.op_down)[0]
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
    return Jet(down.apply(out), (lip + variation / 2) * x.r, (lip + variation) * x.g + tangent)


def ffn(block, residual, world):
    x = sphere_norm(residual, block.op_norm_2)
    up, down = grid_maps(block)
    split = degree_linear(x, block.op_up, up)
    width = split.v.shape[-1] // 2
    left, right = split.part(slice(width)), split.part(slice(width, None))
    a = world(left, right)
    gate_map = linear(block.op_gate)
    raw = gate_map(scalar(x))
    gate = activate(raw, sigmoid=True)
    grid = degree_linear(multiply(a, gate), block.op_down, down)
    grid = gated_grid(x, gate_map, up, down, left, right, gate, raw, world, a, grid)
    return residual + grid + seed(scalar_branch(block, scalar(x)))


def total(xs):
    return sum(xs[1:], xs[0])


def evaluate(model, data, record):
    """One connected graph. Source endpoints are swapped, then edge_sign=-1."""
    pos, species = array(data["Ra"]), data["Za"].tolist()
    basis = next(m for m in model.pre_sequence if hasattr(m, "coeff"))
    embedding = next(m for m in model.pre_sequence if hasattr(m, "embedding"))
    jd = jd_residual(_Jd[1].numpy(), _Jd[2].numpy())
    edges = [[] for _ in species]
    for i, j, off in zip(data["idx_i"].tolist(), data["idx_j"].tolist(), array(data["offsets"]), strict=True):
        if i == j:
            raise ValueError("self edges are outside this experiment")
        edges[j].append((i, *geometry(pos, off, i, j, basis, jd)))
    initial, first, last = [b.fn for b in model.blocks]
    nodes = []
    for j, incoming in enumerate(edges):
        x = constant(array(embedding.weight[species[j]]), pos.size)
        base = seed(linear(initial.op_projection)(x))
        terms = []
        for i, frame, window, rbf in incoming:
            rad = radial(initial, rbf, species[i], species[j])
            local = zeros(base.a.shape)
            local[:, :3] = multiply(rad, window).a.reshape(len(local), 3, -1)
            terms.append(frame.apply(Jet(local), inverse=True))
        nodes.append(base + total(terms).scale(1 / arb(15.57930850982666)))
    record("seed", nodes)
    for name, block in (("first", first), ("final", last)):
        grid = block.op_act.so3_grid
        local = product(grid.to_grid_mat, grid.from_grid_mat, local=True)
        world = product(block.op_grid.matrix, block.op_coefficients.matrix)
        h = [sphere_norm(x, block.op_norm_1) for x in nodes]
        residuals = []
        for j, incoming in enumerate(edges):
            logits, windows, values = [], [], []
            for i, frame, window, rbf in incoming:
                rad = radial(block, rbf, species[i], species[j])
                logit, value = edge(block, cat([h[i], h[j]]), rad, frame, local)
                logits.append(logit)
                windows.append(window)
                values.append(frame.apply(value, inverse=True))
            aggregate = graph_attention(logits, windows, arb(1e-16), values)
            residuals.append(nodes[j] + degree_linear(aggregate, block.op_proj))
        record(name + ".attention", residuals)
        nodes = [ffn(block, x, world) for x in residuals]
        record(name + ".ffn", nodes)
    out = [linear(model.post_sequence[0].head)(scalar(sphere_norm(x, last.op_norm))) for x in nodes]
    result = total(out)
    record("energy", [result])
    return result
