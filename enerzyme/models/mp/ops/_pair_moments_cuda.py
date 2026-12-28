"""Polar, quadrupole and parity-even torsion contractions on a directed graph.

Each lane handles a channel. Bank offsets depend on the producer's widths.
The backward pass recomputes the small contractions and accumulates their
adjoints directly at the two endpoints. No edge-sized copies of node
multipoles are materialized. See mp/NOTICE for the TUCIP equations.
"""

import torch
from torch.autograd.function import once_differentiable
import triton
import triton.language as tl

from .cartesian_messages import _frozen_vjp, projected_moments
from .triton_support import resolve_neg


@triton.jit
def _read(ptr, stride: tl.constexpr, mask):
    return (tl.load(ptr, mask, 0.0), tl.load(ptr + stride, mask, 0.0), tl.load(ptr + 2 * stride, mask, 0.0))


@triton.jit
def _add(ptr, stride: tl.constexpr, x, mask):
    for k in tl.static_range(3):
        tl.atomic_add(ptr + k * stride, x[k], mask=mask)


@triton.jit
def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


@triton.jit
def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


@triton.jit
def _scale(a, s):
    return (a[0] * s, a[1] * s, a[2] * s)


@triton.jit
def _plus(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


@triton.jit
def _quad(ptr, stride: tl.constexpr, mask):
    result = ()
    for k in tl.static_range(9):
        result += (tl.load(ptr + k * stride, mask, 0.0),)
    return result


@triton.jit
def _project(q, u):
    result = ()
    for k in tl.static_range(3):
        result += (q[k] * u[0] + q[k + 3] * u[1] + q[k + 6] * u[2],)
    return result


@triton.jit
def _act(q, u):
    result = ()
    for k in tl.static_range(3):
        result += (q[k * 3] * u[0] + q[k * 3 + 1] * u[1] + q[k * 3 + 2] * u[2],)
    return result


@triton.jit
def _pairs(
    v,
    q,
    bn,
    b,
    ray,
    receiver,
    sender,
    angular,
    moments,
    qiu,
    qju,
    dv,
    dq,
    dbn,
    db,
    du,
    T: tl.constexpr,
    S: tl.constexpr,
    Q: tl.constexpr,
    B: tl.constexpr,
    VROW: tl.constexpr,
    TRIPLE: tl.constexpr,
    TILE: tl.constexpr,
    BWD: tl.constexpr,
):
    e = tl.program_id(0)
    c = tl.arange(0, TILE)
    i = tl.load(receiver + e)
    j = tl.load(sender + e)
    u = (tl.load(ray + 3 * e), tl.load(ray + 3 * e + 1), tl.load(ray + 3 * e + 2))
    norm = _dot(u, u)
    QROW: tl.constexpr = 2 * Q + S
    TORSION: tl.constexpr = 4 * T if TRIPLE else 3 * T
    vi = i * 3 * VROW
    vj = j * 3 * VROW
    qi = i * 9 * QROW
    qj = j * 9 * QROW
    a = angular + e * (TORSION + 5 * Q + 4 * B) + c

    # Parallel projections and transverse correlation. The direction may
    # have norm below one because of distance regularization.
    x = _read(v + vi + c, VROW, c < T)
    y = _read(v + vj + 2 * T + c, VROW, c < T)
    px = _dot(x, u)
    py = _dot(y, u)
    xy = _dot(x, y)
    if BWD:
        dt = tl.load(a + 2 * T, c < T, 0.0)
        dx = tl.load(a, c < T, 0.0) - py * dt
        dy = tl.load(a + T, c < T, 0.0) - px * dt
        _add(dv + vi + c, VROW, _plus(_scale(u, dx), _scale(y, dt * norm)), c < T)
        _add(dv + vj + 2 * T + c, VROW, _plus(_scale(u, dy), _scale(x, dt * norm)), c < T)
        gu = _plus(_plus(_scale(x, dx), _scale(y, dy)), _scale(u, 2 * dt * xy))
    else:
        tl.store(a, px, c < T)
        tl.store(a + T, py, c < T)
        tl.store(a + 2 * T, xy * norm - px * py, c < T)
    if TRIPLE:
        # Pair consecutive pseudoscalars to preserve reflection symmetry.
        x0 = _read(v + vi + 2 * c, VROW, c < T)
        x1 = _read(v + vi + 2 * c + 1, VROW, c < T)
        y0 = _read(v + vj + 2 * T + 2 * c, VROW, c < T)
        y1 = _read(v + vj + 2 * T + 2 * c + 1, VROW, c < T)
        z0 = _cross(x0, y0)
        z1 = _cross(x1, y1)
        d0 = _dot(z0, u)
        d1 = _dot(z1, u)
        if BWD:
            w = tl.load(a + 3 * T, c < T, 0.0)
            _add(dv + vi + 2 * c, VROW, _scale(_cross(y0, u), w * d1), c < T)
            _add(dv + vi + 2 * c + 1, VROW, _scale(_cross(y1, u), w * d0), c < T)
            _add(dv + vj + 2 * T + 2 * c, VROW, _scale(_cross(u, x0), w * d1), c < T)
            _add(dv + vj + 2 * T + 2 * c + 1, VROW, _scale(_cross(u, x1), w * d0), c < T)
            gu = _plus(gu, _plus(_scale(z0, w * d1), _scale(z1, w * d0)))
        else:
            tl.store(a + 3 * T, d0 * d1, c < T)

    # Quadrupoles and their polar projections. The latter also feed the
    # vector update, so the adjoint includes both uses.
    aq = a + TORSION
    left = _quad(q + qi + c, QROW, c < Q)
    right = _quad(q + qj + Q + c, QROW, c < Q)
    lu = _project(left, u)
    ru = _project(right, u)
    ll = _dot(lu, u)
    rr = _dot(ru, u)
    lr = _dot(lu, ru)
    vn = vj + 4 * T + 2 * B + S + c
    vector = _read(v + vn, VROW, c < Q)
    offset = e * 3 * Q + c
    if BWD:
        dp = tl.load(aq + 4 * Q, c < Q, 0.0)
        dl = tl.load(aq, c < Q, 0.0) - rr * dp
        dr = tl.load(aq + Q, c < Q, 0.0) - ll * dp
        dc = tl.load(aq + 2 * Q, c < Q, 0.0)
        dm = tl.load(aq + 3 * Q, c < Q, 0.0)
        _add(dv + vn, VROW, _scale(lu, dm), c < Q)
        gl = _plus(
            _read(qiu + offset, Q, c < Q),
            _plus(_scale(vector, dm), _plus(_scale(u, dl), _scale(ru, norm * dp))),
        )
        gr = _plus(_read(qju + offset, Q, c < Q), _plus(_scale(u, dr), _scale(lu, norm * dp)))
        gu = _plus(gu, _plus(_scale(lu, dl), _scale(ru, dr)))
        gu = _plus(gu, _plus(_act(left, gl), _act(right, gr)))
        gu = _plus(gu, _scale(u, 2 * dp * lr))
        for k in tl.static_range(9):
            tl.atomic_add(dq + qi + k * QROW + c, u[k // 3] * gl[k % 3] + dc * right[k], mask=c < Q)
            tl.atomic_add(dq + qj + Q + k * QROW + c, u[k // 3] * gr[k % 3] + dc * left[k], mask=c < Q)
    else:
        for k in tl.static_range(3):
            tl.store(qiu + offset + k * Q, lu[k], c < Q)
            tl.store(qju + offset + k * Q, ru[k], c < Q)
        corr = tl.zeros((TILE,), tl.float32)
        for k in tl.static_range(9):
            corr += left[k] * right[k]
        tl.store(aq, ll, c < Q)
        tl.store(aq + Q, rr, c < Q)
        tl.store(aq + 2 * Q, corr, c < Q)
        tl.store(aq + 3 * Q, _dot(vector, lu), c < Q)
        tl.store(aq + 4 * Q, lr * norm - ll * rr, c < Q)

    # Edge polar memory.
    ab = aq + 5 * Q
    ib = vi + 4 * T + c
    jb = vj + 4 * T + B + c
    bi = _read(v + ib, VROW, c < B)
    bj = _read(v + jb, VROW, c < B)
    bo = e * 3 * B + c
    h = _read(bn + bo, B, c < B)
    raw = _read(b + bo, B, c < B)
    mag = tl.sqrt(_dot(raw, raw) + 1e-8)
    if BWD:
        di = tl.load(ab, c < B, 0.0)
        dj = tl.load(ab + B, c < B, 0.0)
        dh = tl.load(ab + 2 * B, c < B, 0.0)
        draw = tl.load(ab + 3 * B, c < B, 0.0) / mag
        _add(dv + ib, VROW, _scale(h, di), c < B)
        _add(dv + jb, VROW, _scale(h, dj), c < B)
        gu = _plus(gu, _scale(h, dh))
        for k in tl.static_range(3):
            tl.store(dbn + bo + k * B, di * bi[k] + dj * bj[k] + dh * u[k], c < B)
            tl.store(db + bo + k * B, draw * raw[k], c < B)
    else:
        tl.store(ab, _dot(bi, h), c < B)
        tl.store(ab + B, _dot(bj, h), c < B)
        tl.store(ab + 2 * B, _dot(h, u), c < B)
        tl.store(ab + 3 * B, mag, c < B)

    # Dipole and traceless quadrupole projections for a separate radial bank.
    m = moments + e * 5 * S + c
    ai = vi + 4 * T + 2 * B + c
    aj = vj + 4 * T + 2 * B + c
    pi = _read(v + ai, VROW, c < S)
    pj = _read(v + aj, VROW, c < S)
    if BWD:
        d1i = tl.load(m, c < S, 0.0)
        d1j = tl.load(m + S, c < S, 0.0)
        d12 = tl.load(m + 2 * S, c < S, 0.0)
        _add(dv + ai, VROW, _plus(_scale(u, d1i), _scale(pj, d12)), c < S)
        _add(dv + aj, VROW, _plus(_scale(u, d1j), _scale(pi, d12)), c < S)
        gu = _plus(gu, _plus(_scale(pi, d1i), _scale(pj, d1j)))
    else:
        tl.store(m, _dot(pi, u), c < S)
        tl.store(m + S, _dot(pj, u), c < S)
        tl.store(m + 2 * S, _dot(pi, pj), c < S)
    for t in tl.static_range(2):
        base = (qi if t == 0 else qj) + 2 * Q + c
        field = _quad(q + base, QROW, c < S)
        tr = (field[0] + field[4] + field[8]) / 3
        uu = _project(field, u)
        if BWD:
            gm = tl.load(m + (3 + t) * S, c < S, 0.0)
            gu = _plus(gu, _scale(_plus(_plus(uu, _act(field, u)), _scale(u, -2 * tr)), gm))
            for k in tl.static_range(9):
                st = u[k // 3] * u[k % 3] - (norm / 3 if k % 4 == 0 else 0.0)
                tl.atomic_add(dq + base + k * QROW, gm * st, mask=c < S)
        else:
            tl.store(m + (3 + t) * S, _dot(uu, u) - norm * tr, c < S)
    if BWD:
        for k in tl.static_range(3):
            tl.store(du + e * 3 + k, tl.sum(gu[k], axis=0))


class PairMoments(torch.autograd.Function):
    @staticmethod
    def forward(ctx, v, q, bn, b, u, graph, torsion, shells, triple):
        n = len(graph.i)
        db = b.size(-1)
        eq = (q.size(-1) - shells) // 2
        width = v.size(-1)
        ev = width - 4 * torsion - 2 * db - shells
        tile = max(torsion, shells, eq, db)
        if (
            not 0 < eq <= ev
            or min(torsion, shells, db) < 1
            or tile > 1024
            or v.shape != (graph.size, 3, width)
            or q.shape != (graph.size, 3, 3, 2 * eq + shells)
            or bn.shape != b.shape
            or b.shape != (n, 3, db)
            or u.shape != (n, 3)
        ):
            raise ValueError("invalid polar or quadrupole channel bank")
        fields = resolve_neg(v, q, bn, b, u, contiguous=True)
        ctx.save_for_backward(*fields)
        ctx.graph = graph
        ctx.opts = torsion, shells, eq, db, width, triple, triton.next_power_of_2(tile)
        angular = v.new_empty((n, (3 + int(triple)) * torsion + 5 * eq + 4 * db))
        moments = v.new_empty((n, 5 * shells))
        result = (angular, moments, v.new_empty((n, 3, eq)), v.new_empty((n, 3, eq)))
        if n:
            _pairs[n,](
                *fields, graph.i, graph.j, *result, None, None, None, None, None, *ctx.opts, False, num_warps=1
            )
        return result

    @staticmethod
    @once_differentiable
    def backward(ctx, *grads):
        g = ctx.graph
        if torch.are_deterministic_algorithms_enabled():
            torsion, shells, _, _, _, triple, _ = ctx.opts

            def moments(*fields):
                return projected_moments(g, *fields, torsion, shells, triple)

            return *_frozen_vjp(ctx, moments, grads), None, None, None, None
        v, q, bn, b, u = resolve_neg(*ctx.saved_tensors, contiguous=True)
        result = (
            torch.zeros_like(v),
            torch.zeros_like(q),
            torch.empty_like(bn),
            torch.empty_like(b),
            torch.empty_like(u),
        )
        if len(g.i):
            _pairs[len(g.i),](
                v,
                q,
                bn,
                b,
                u,
                g.i,
                g.j,
                *resolve_neg(*grads, contiguous=True),
                *result,
                *ctx.opts,
                True,
                num_warps=1,
            )
        return *result, None, None, None, None
