"""At a scalar output contract all sources that rotate with the same angular rule."""

from dataclasses import dataclass

from flint import arb
import numpy as np

from .jets import Source, norm, zeros


@dataclass(eq=False)
class Wave(Source):
    table: tuple
    bands: dict
    i: int
    j: int
    d: np.ndarray
    coeff: dict
    tail: tuple


def _direction(source, dim):
    # Use one canonical orientation for both directions of the same pair.
    i, j = source.i, source.j
    d = source.d
    if i > j:
        d, i, j = -d, j, i
    radius = (d @ d).sqrt()
    if not radius > 0:
        return None
    u = d / radius
    dd = zeros((dim, 3))
    for k in range(3):
        dd[3*i+k, k], dd[3*j+k, k] = arb(-1), arb(1)
    dr = dd @ u
    return radius, dr, u, (dd - dr[:, None]*u) / radius


def _kernel(left, right, depth):
    """P_l(u.v), each one-sided gradient and the trace of the mixed derivative."""
    _, _, u, du = left
    _, _, v, dv = right
    t, x, y = u @ v, du @ v, dv @ u
    xy, h = x @ y, (du*dv).sum()
    p, dp, d2p = arb(1), arb(0), arb(0)
    b, db, d2b = arb(0), arb(0), arb(0)
    result = {}
    for ell in range(1, depth+1):
        a = 2*ell-1
        c = ell-1
        b, db, d2b, p, dp, d2p = (
            p, dp, d2p, (a*t*p-c*b)/ell, (a*(p+t*dp)-c*db)/ell, (a*(2*dp+t*d2p)-c*d2b)/ell,
        )
        result[ell] = p, dp*x, dp*y, dp*h+d2p*xy
    return result


def _contract(directions, powers, bands):
    """Bound the diameter by twice the shared harmonic coefficient norm."""
    depth = max((ell for _, ell in bands), default=0)
    kernels = {}
    for n, (i, x) in enumerate(directions.items()):
        for j, y in list(directions.items())[:n+1]:
            kernels[i, j] = _kernel(x, y, depth)
    r = g = arb(0)
    for (k, ell), moment in bands.items():
        # Each row of powers is [b, grad b] for b Y_l(d/|d|).
        row = powers[k]
        r2 = g2 = arb(0)
        for (i, j), kernel in kernels.items():
            a, b = row[i], row[j]
            p, x, y, mixed = kernel[ell]
            m = 1 if i == j else 2
            r2 += m*p*a[0]*b[0]
            g2 += m*(p*(a[1:] @ b[1:]) + a[0]*(x @ b[1:]) + b[0]*(y @ a[1:]) + mixed*a[0]*b[0])
        if r2 < 0 or g2 < 0:
            raise ArithmeticError("Negative squared angular Gram norm.")
        r += 2*moment*r2.abs_upper().sqrt()
        g += 2*moment*g2.abs_upper().sqrt()
    return r, g


def _group(group):
    """Differentiate the complete output coefficient before taking norms."""
    directions, powers = {}, {}
    tail_r = tail_g = arb(0)
    for wave, adjoint, geometry in group:
        key = tuple(sorted((wave.i, wave.j)))
        directions[key] = geometry
        radius, dr, _, _ = geometry
        for k, c in wave.coeff.items():
            # Reverse edges have parity (-1)^k. Fold in the radial factor
            # without differentiating the common rotation.
            a = c*adjoint[0]
            a[1:] += c[0]*adjoint[1:]
            b = a * radius**k
            b[1:] += k*radius**(k-1)*a[0]*dr
            if wave.i > wave.j and k % 2:
                b = -b
            row = powers.setdefault(k, {})
            row[key] = row.get(key, 0) + b
        tr, tg = wave.tail
        tail_r += abs(adjoint[0])*tr
        tail_g += abs(adjoint[0])*tg + norm(adjoint[1:])*tr
    r, g = _contract(directions, powers, group[0][0].bands)
    return r+tail_r, g+tail_g


def reverse_remainder(result):
    """Pull one scalar cotangent and its coordinate derivative through the DAG.

    Sum downstream adjoints *before* taking norms. Each residual is
    e_z = sum_i J_i e_i + h_z, where h_z is a proved local remainder.
    An unrecorded input or opaque region pays its whole remaining radius.
    """
    order, seen = [], set()

    def visit(x):
        if id(x) in seen:
            return
        seen.add(id(x))
        if x.variation is not None:
            for parent in x.variation.parents:
                visit(parent)
        order.append(x)

    visit(result)
    one = zeros(result.a.shape)
    one[0] = arb(1)
    pending = {id(result): one}
    value = gradient = arb(0)
    for node in reversed(order):
        z = pending.pop(id(node))
        info = node.variation
        if info is None or not info.parents:
            r, g = node.rem.r, node.rem.g
        else:
            r, g = info.local
            for parent, adjoint in zip(info.parents, info.pullback(z), strict=True):
                if adjoint.shape != parent.a.shape:
                    raise ValueError("Invalid coordinate pullback layout.")
                pending[id(parent)] = pending.get(id(parent), 0) + adjoint
        gain = norm(z[0])
        value += gain*r
        gradient += gain*g + norm(z[1:])*r
    return value.upper(), gradient.upper()


def output_bounds(result):
    """Pair bounds on E and its pulled-back coordinate gradient.

    The affine perturbation at a single pose contains a signed difference
    against the identity. The identity cancels between poses. Nonlinear
    remainders, including interactions between waves, still pay both radii.
    """
    if result.v.shape != (1,):
        raise ValueError("Expected one scalar output.")
    groups = {}
    r = g = arb(0)
    for source, coeff in result.terms.items():
        a = coeff[:, 0]
        geo = _direction(source, len(result.j)) if isinstance(source, Wave) else None
        if geo is None:
            r += 2*abs(a[0])*source.r
            g += 2*(abs(a[0])*source.g + norm(a[1:])*source.r)
            continue
        key = source.table, tuple(source.bands)
        groups.setdefault(key, []).append((source, a, geo))
    for group in groups.values():
        value, derivative = _group(group)
        r += value
        g += derivative
    rv, rg = reverse_remainder(result)
    v, j = rv.min(result.rem.r), rg.min(result.rem.g)
    return dict(value=(r+2*v).min(2*result.r).upper(), jacobian=(g+2*j).min(2*result.g).upper(),
                reverse_value=2*rv, reverse_jacobian=2*rg,
                angular_value=r, angular_jacobian=g,
                waves=sum(map(len, groups.values())), tables=len(groups))
