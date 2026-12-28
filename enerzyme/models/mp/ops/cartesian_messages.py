"""Directed polar and quadrupole messages. Adapted from TUCIP (MIT, see mp/NOTICE)."""

import torch

from ..equivariant.cartesian import symmetric_traceless as sym_traceless
from .contraction import dot, project_first


def cat(fields):
    return torch.cat(fields, dim=-1)


def _frozen_vjp(ctx, fn, grads, *, skip=0):
    """Reconstruct a first derivative if determinism changed after the frozen forward."""
    from ..nn.guards import recompute_vjp

    # Layout copies inside Function.forward can lose requires_grad. Restore
    # the original participation of each slot, even for aliased arguments.
    inputs = tuple(x.detach().requires_grad_(ctx.needs_input_grad[i])
                   for i, x in enumerate(ctx.saved_tensors, start=skip))
    with torch.autocast(inputs[0].device.type, enabled=False):
        return recompute_vjp(fn, inputs, grads)


def pair_moments(graph, vectors, quadrupoles, u, t2, b, bn, torsion, shells, triple):
    """Project Cartesian fields on directed pairs.

    Polar channels hold two banks for paired triple products, two endpoint
    banks for edge memory, a shell dipole and a sender message. Rank-two
    channels store two quadrupoles and one shell field.
    """
    T, S, Db = torsion, shells, b.size(-1)
    Ev = vectors.size(-1) - 4 * T - 2 * Db - S
    Eq = (quadrupoles.size(-1) - S) // 2
    vi, vj, bi, bj, dip, vn = vectors.split((2 * T, 2 * T, Db, Db, S, Ev), -1)
    qi, qj, qf = quadrupoles.split((Eq, Eq, S), -1)
    vi, vj = graph.left(vi), graph.right(vj)
    bi, bj = graph.left(bi), graph.right(bj)
    qi, qj = graph.left(qi), graph.right(qj)
    vn = graph.right(vn)
    unit = u.unsqueeze(-1)
    qi_u = project_first(unit, qi)
    qj_u = project_first(unit, qj)
    qi_uu, qj_uu = dot(qi_u, unit, 1), dot(qj_u, unit, 1)
    norm = dot(u, u)[:, None]
    perp = dot(qi_u, qj_u, 1) * norm - qi_uu * qj_uu
    pi, pj = dot(vi[:, :, :T], unit, 1), dot(vj[:, :, :T], unit, 1)
    transverse = dot(vi[:, :, :T], vj[:, :, :T], 1) * norm - pi * pj
    components = [pi, pj, transverse]
    if triple:
        triple = dot(torch.linalg.cross(vi, vj, dim=1), unit, 1)
        components.append(triple[:, ::2] * triple[:, 1::2])
    angular = cat(
        [
            *components,
            qi_uu,
            qj_uu,
            dot(qi, qj, (1, 2)),
            dot(vn[:, :, :Eq], qi_u, 1),
            perp,
            dot(bi, bn, 1),
            dot(bj, bn, 1),
            dot(bn, unit, 1),
            (dot(b, b, 1) + 1e-8).sqrt(),
        ]
    )
    di, dj = graph.left(dip), graph.right(dip)
    moments = cat(
        [
            dot(di, unit, 1),
            dot(dj, unit, 1),
            dot(di, dj, 1),
            dot(graph.left(qf), t2, (1, 2)),
            dot(graph.right(qf), t2, (1, 2)),
        ]
    )
    return angular, moments, bi, bj, qi_u, qj_u, vn, qj


def cartesian_sum(graph, vector, quad, u, precision, vn, qj_u, b, t2, qj):
    ev, eq, db = vn.size(-1), qj.size(-1), b.size(-1)
    gd, gp, gn, gq, gb = vector.split((ev, ev, ev, ev, db), -1)
    qv = cat([qj_u, qj_u[:, :, : ev - eq]]) if ev != eq else qj_u
    unit = u.unsqueeze(-1)
    dv = cat(
        [
            graph.sum(x * gate[:, None])
            for x, gate in (
                (unit, gd),
                (precision[:, :, None], gp),
                (vn, gn),
                (qv, gq),
                (b, gb),
            )
        ]
    )
    return dv, _quadrupole_sum(graph, quad, unit, vn, b, t2, qj)


def _quadrupole_sum(graph, quad, unit, vn, b, t2, qj):
    eq, db = qj.size(-1), b.size(-1)
    gh, gn, gv, gb = quad.split((eq, eq, eq, db), -1)
    vu = graph.sum(vn[:, :, :eq].unsqueeze(2) * (unit * gv[:, None]).unsqueeze(1))
    bu = graph.sum(b.unsqueeze(2) * (unit * gb[:, None]).unsqueeze(1))
    return cat(
        [
            graph.sum(t2 * gh[:, None, None]),
            graph.sum(qj * gn[:, None, None]),
            sym_traceless(cat([vu, bu])),
        ]
    )


def _harmonic(u):
    return sym_traceless(u[:, :, None, None] * u[:, None, :, None])


def projected_moments(graph, v, q, bn, b, u, torsion, shells, triple):
    """Keep only angular, shell and projected edge fields on a fixed graph."""
    if (
        graph.use_triton(v, q, bn, b, u, atomic=True, tuples=True)
        and max(torsion, shells, b.size(-1), q.size(-1)) <= 1024
    ):
        from ._pair_moments_cuda import PairMoments

        return PairMoments.apply(v, q, bn, b, u, graph, torsion, shells, triple)
    angular, moments, _, _, qi, qj, _, _ = pair_moments(
        graph, v, q, u, _harmonic(u), b, bn, torsion, shells, triple
    )
    return angular, moments, qi, qj


def projected_sum(graph, u, precision, v, q, qu, b, fv, fq):
    """Reduce sender moments without first gathering them into edge tensors."""
    width = q.size(-1)
    if (
        graph.perm is None
        and graph.use_triton(u, precision, v, q, qu, b, fv, fq, atomic=True, tuples=True)
        and max(fv.size(-1), fq.size(-1)) <= 1024
    ):
        from ._cartesian_sum_cuda import QuadrupoleSum, VectorSum

        return (
            VectorSum.apply(u, precision, v, qu, b, fv, graph),
            QuadrupoleSum.apply(u, q, v[:, :, :width], b, fq, graph),
        )
    return cartesian_sum(
        graph, fv, fq, u, precision, graph.right(v), qu, b, _harmonic(u), graph.right(q)
    )


def polar_update(b, gates, env, u, bi, bj, qi, qj, projection):
    """Apply scalar gates to the direction, endpoints and symmetric pair term."""
    gu, gi, gj, gq = (env[:, None] * gates).chunk(4, -1)
    qsum = (qi + qj)[:, :, : b.size(-1)]
    values = cat(
        [
            u[:, :, None] * gu[:, None],
            bi * gi[:, None],
            bj * gj[:, None],
            qsum * gq[:, None],
        ]
    )
    return b + projection(values)


def projected_update(graph, b, gates, env, u, vi, vj, qi, qj, projection):
    """Fixed-graph variant of polar_update with node-resident endpoint fields."""
    from ..backend_precision import full_precision_matmul
    from ..nn.guards import can_inline

    if (
        type(projection) is torch.nn.Linear
        and not projection.weight.requires_grad
        and projection.bias is None
        and can_inline(projection)
        and b.size(-1) <= 32
        and full_precision_matmul()
        and graph.use_triton(b, gates, env, u, vi, vj, qi, qj, projection.weight, atomic=True, tuples=True)
    ):
        from ._vector_memory_cuda import VectorMemory

        return VectorMemory.apply(
            b, gates, env, u, vi, vj, qi, qj, projection.weight, graph
        )
    return polar_update(
        b, gates, env, u, graph.left(vi), graph.right(vj), qi, qj, projection
    )
