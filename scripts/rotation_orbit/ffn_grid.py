"""First variation and remainders for a gated spherical channel product."""

from math import isqrt

import numpy as np

from .jets import Jet, groups, hypot, matrix, maximum, norm, spectral


def _variation(tensor, expand, contract, left, right, gate, gate_map, product):
    """Bound the complete channel Jacobian as a matrix of block norms."""
    h = gate.v
    channels = h.size
    up = [np.asarray(layer.w.transpose().tolist(), dtype=object) for layer in expand]
    # A is symmetric in the input slots.
    a = (tensor @ right.v).reshape(9, 9, -1) * h
    b = (tensor @ left.v).reshape(9, 9, -1) * h
    c = product.v * (h * (1 - h))
    gate_weight = np.asarray(gate_map.w.transpose().tolist(), dtype=object)
    blocks = []
    for i in range(9):
        d = contract[isqrt(i)].w.transpose()
        row = []
        for j in range(9):
            k = isqrt(j)
            w = a[i, j, :, None] * up[k][:channels] + b[i, j, :, None] * up[k][channels:]
            if j == 0:
                w += c[i, :, None] * gate_weight
            row.append(spectral(d * matrix(w)))
        blocks.append(row)
    return spectral(matrix(np.asarray(blocks, dtype=object)))


def _injection(x, y, gate, contract, blocks):
    """Contract the common tensor perturbation *after* mixing channels."""
    u = x.a * gate.v
    u[1:] += x.v * gate.j[:, None, :]
    pairs = u[:, :, None, :] * y.v
    pairs[1:] += u[0, :, None, :] * y.j[:, None, :, :]
    flat = matrix(pairs.reshape(-1, pairs.shape[-1]))
    values, gradients = [], []
    for layer, costs in zip(contract, blocks, strict=True):
        z = np.asarray((flat * layer.w).entries(), dtype=object).reshape(len(u), 9, 9, -1)
        indices = [slice(i * i, (i + 1) ** 2) for i in range(3)]

        def bound(data):
            return sum(
                costs[i, j] * norm(data[:, a, b])
                for i, a in enumerate(indices)
                for j, b in enumerate(indices)
            )

        values.append(bound(z[:1]))
        gradients.append(bound(z[1:]))
    return hypot(values), hypot(gradients)


def gated_grid(x, linear, expand, contract, left, right, gate, raw, world, product, out):
    """Replace independent path estimates by a joint first variation.

    x is the normalized input. The coordinate perturbation of x has
    Jacobian radius x.g. The same linear operator acts on both radii.
    All remaining products are bounded separately, including the change
    of that operator due to the rotation of the stored tensor.
    """
    n = gate.v.size
    up = maximum(w.gain for w in expand)
    down = maximum(w.gain for w in contract)
    w = linear.gain
    h = maximum(gate.v)
    hj = groups(gate.j, n)
    p = groups(product.v, n)
    pj = groups(product.j, n)
    direct, direct_j = _injection(left, right, gate, contract, world.blocks)
    first = _variation(world.tensor, expand, contract, left, right, gate, linear, product)
    # The change of the first variation on the two product arguments.
    first += down * h * world.defect * up * (groups(left.v, n) + groups(right.v, n))
    # The product remainder consists of its quadratic term and the mixed
    # terms with the reference coordinate derivative.
    quad = world.gain * up**2 * x.r**2
    mixed = world.gain * up * x.r * (2 * up * x.g + groups(left.j, n) + groups(right.j, n))
    # For the sigmoid both derivative bounds are 1/4.
    dh = w * x.r / 4
    rem_h = (w * x.r) ** 2 / 8
    rem_j = dh * (w * x.g + groups(raw.j, n))
    r = first * x.r + direct + down * (h * quad + p * rem_h + dh * product.r)
    g = (
        first * x.g
        + direct_j
        + down
        * (h * mixed + p * rem_j + hj * product.r + dh * (pj + product.g) + (w * x.g / 4 + rem_j) * product.r)
    )
    return Jet(out.a, r, g, out.gap, out.variation)
