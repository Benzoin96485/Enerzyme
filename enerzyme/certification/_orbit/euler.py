"""One common rotation for all world-grid products on a scalar-output trace."""

import numpy as np
from flint import arb, arb_mat

from .frames import _basis, _degree_two
from .jets import matrix, maximum, norm, zeros

_DEGREE = 6
_N = 2*_DEGREE+1


def _axis(i, j):
    """Rotate the i,j plane. The fixed coordinate has index 3-i-j."""
    basis = _basis()
    rotations = []
    for k in range(_N):
        u = arb(2*k)/_N
        c, s = u.cos_pi(), u.sin_pi()
        w = zeros((9, 9))
        w[0, 0] = w[4-i-j, 4-i-j] = arb(1)
        w[i+1, i+1] = w[j+1, j+1] = c
        w[i+1, j+1], w[j+1, i+1] = s, -s
        w[4:, 4:] = _degree_two(w[None, 1:4, 1:4], basis)[0]
        rotations.append(matrix(w))
    return rotations


def _rotate(w, x):
    # One batch of three-leg tensor coefficients. Orthogonality lets
    # us use the same action on the two input covectors and the output.
    for i in (1, 2, 3):
        y = x.swapaxes(0, i)
        a = w * matrix(y.reshape(9, -1))
        x = np.asarray(a.entries(), dtype=object).reshape(y.shape).swapaxes(0, i)
    return x


def _table(a, tensor, y, x):
    n, d = len(y), len(a)
    # H(a,b,c) = <A, Y(a) X(b) Y(c) T>. The first y action
    # acts on the adjoint, shared by every pair (b,c).
    t = tensor.reshape(1, 9, 9, 9)
    right = np.concatenate([_rotate(w, t) for w in y])
    right = np.concatenate([_rotate(w, right) for w in x])
    left = np.concatenate([_rotate(w.transpose(), a) for w in y])
    total = matrix(left.reshape(-1, 729)) * matrix(right.reshape(-1, 729).T)
    return np.asarray(total.entries(), dtype=object).reshape(n, d, n, n).transpose(0, 2, 3, 1)


def _weights(m, count):
    # Exact degree-six cardinal interpolation from n=13 equispaced samples.
    n = _N

    def at(i):
        return (1 + 2*sum((arb(2*k*i)/(n*m)).cos_pi() for k in range(1, _DEGREE+1)))/n

    w = [at(i) for i in range(n*m)]
    return arb_mat(count, n, [w[(j*n - i*m) % (n*m)] for j in range(count) for i in range(n)])


def _dense(u, m):
    # With an even grid, X(2pi-b) = Y(pi) X(b) Y(pi), so the other
    # half of the middle circle just permutes the two outer grids.
    for i in (1, 0, 2):
        length = (m//2 + 1) if i == 1 else m
        w = _weights(m, length)
        v = u.swapaxes(0, i)
        expanded = w * matrix(v.reshape(_N, -1))
        u = np.asarray(expanded.entries(), dtype=object).reshape(length, *v.shape[1:]).swapaxes(0, i)
    return u.reshape(-1, u.shape[-1])


def half_diameter(terms):
    """Half-diameters of the two contracted observables for a common rotation."""
    # Cap the dense lattice for long coordinate derivatives. The caller
    # always has a separate degree-block bound, even when we skip this one.
    size = len(next(iter(terms.values()))[1])
    m = next((k for k in (48, 40, 32, 24) if k*k*(k//2+1)*size <= 2_000_000), None)
    if m is None:
        return None
    y, x = _axis(0, 2), _axis(2, 1)
    values = sum(_table(a, tensor, y, x) for _, a, tensor in terms.values())
    center = values.reshape(_N**3, -1).sum(axis=0)/(_N**3)
    # Any constant in each observable cancels between the two poses.
    # Use the arithmetic mean on the interpolation lattice for forces
    # and the midrange on the finer grid for energy.
    dense = _dense(values-center, m)
    # For degree d, within pi/m of a maximum the normalized peak
    # has magnitude at least cos(d*pi/m). Apply this on all three
    # circles. See the guide for the alternating-sign argument.
    factor = (arb(_DEGREE)/m).cos_pi()**-3
    r = (max(v.upper() for v in dense[:, 0]) - min(v.lower() for v in dense[:, 0]))/2
    g = maximum(norm(z) for z in dense[:, 1:])
    return (r*factor).upper(), (g*factor).upper()
