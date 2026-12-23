"""First variation and remainders for a gated spherical channel product."""

from math import isqrt

import numpy as np
from flint import ctx

from .jets import Jet, groups, hypot, matrix, maximum, norm, spectral, tangent_gain


def _variation(tensor, expand, contract, left, right, gate, gate_map, product):
    """Return the full gain, a degree-wise approximation and its error."""
    h = gate.v
    channels = h.size
    up = [np.asarray(layer.w.transpose().tolist(), dtype=object) for layer in expand]
    # The bilinear tensor is symmetric in the input slots.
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
            row.append(d*matrix(w))
        blocks.append(row)
    norms = np.array([[spectral(b) for b in row] for row in blocks], dtype=object)
    first = spectral(matrix(norms))
    # Average the diagonal blocks within a degree to retain a signed
    # linear map shared by all its magnetic components.
    maps = []
    for k in range(3):
        block = blocks[k*k][k*k]
        for i in range(k*k+1, (k+1)**2):
            block = block + blocks[i][i]
        maps.append((block/(2*k+1)).transpose())
    for i, row in enumerate(blocks):
        norms[i, i] = spectral(row[i]-maps[isqrt(i)].transpose())
    remainder = spectral(matrix(norms))
    # A compact projection fits in a single 216 by 216 matrix.
    # For wider maps use the norms of the channel blocks.
    full = None
    if max(blocks[0][0].nrows(), blocks[0][0].ncols()) <= 24:
        def dense():
            return matrix(np.block([[np.array(m.tolist(), dtype=object) for m in row] for row in blocks]))

        full = dense()
        first = first.min(spectral(full))
        for i, row in enumerate(blocks):
            row[i] = row[i]-maps[isqrt(i)].transpose()
        remainder = remainder.min(spectral(dense()))
    return first, tuple(maps), remainder, full


def _motion(tensor, expand, contract, left, right, gate, linear, product):
    """Bound the Cartesian derivative of the signed grid Jacobian.

    The tangent multiplies the value displacement. Stack all coordinates
    before taking the gain. Accumulate the Gram one output component
    at a time, with outward rounding even for this cheaper refinement.
    """
    n, count = gate.v.size, len(gate.j)
    with ctx.workprec(min(ctx.prec, 88)):
        def moving(x):
            t = x.j*gate.v + x.v*gate.j[:, None, :]
            blocks = matrix(tensor)*matrix(t.transpose(1, 0, 2).reshape(9, -1))
            return np.array(blocks.entries(), dtype=object).reshape(9, 9, count, n)

        a, b = moving(right), moving(left)
        c = product.j*gate.v*(1-gate.v) + product.v*(gate.j*(1-2*gate.v))[:, None, :]
        if max(expand[0].w.nrows(), contract[0].w.ncols()) > 24:
            # Keep both expansion arms together within each channel.
            blocks = np.concatenate([a, b], axis=1).transpose(3, 2, 0, 1)
            gain = maximum(spectral(matrix(m.reshape(-1, 18))) for m in blocks)
            first = gain*maximum(w.gain for w in expand)
            second = groups(c, n)*linear.gain
            return (maximum(w.gain for w in contract)*(first+second)).upper()

        up = [np.array(w.w.transpose().tolist(), dtype=object) for w in expand]
        gate_map = np.array(linear.w.transpose().tolist(), dtype=object)
        gram = None
        for i in range(9):
            down = contract[isqrt(i)].w.transpose()
            row = []
            for j in range(9):
                u = up[isqrt(j)]
                w = a[i, j, :, :, None]*u[:n] + b[i, j, :, :, None]*u[n:]
                if j == 0:
                    w += c[:, i, :, None]*gate_map
                y = down*matrix(w.transpose(1, 0, 2).reshape(n, -1))
                row.append(np.array(y.entries(), dtype=object).reshape(down.nrows()*count, -1))
            block = matrix(np.concatenate(row, axis=1))
            square = block.transpose()*block
            gram = square if gram is None else gram + square
        return spectral(gram).sqrt().upper()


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
            # Each table entry acts on all channels and tangents. Pair
            # symmetric input blocks before taking the matrix gain.
            out = 0
            for i, a in enumerate(indices):
                for j, b in enumerate(indices[:i+1]):
                    d = data[:, a, b]
                    price = costs[i, j]
                    if i != j:
                        d = d + data[:, b, a].swapaxes(1, 2)
                        price = price.min(costs[j, i])
                    else:
                        d = (d + d.swapaxes(1, 2))/2
                    flat = d.transpose(0, 3, 1, 2).reshape(len(d)*d.shape[-1], -1)
                    out += price*tangent_gain(flat)
            return out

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
    first, maps, off, full = _variation(world.tensor, expand, contract, left, right, gate, linear, product)
    # The change of the first variation on the two product arguments.
    scale = groups(np.stack([left.v, right.v])*gate.v, n)
    drift = down*world.defect*up*scale
    # The product remainder consists of its quadratic term and the mixed
    # terms with the reference coordinate derivative. The expansion
    # produces disjoint halves of one vector, so the product costs
    # r^2/2 and its derivative costs r*g by Cauchy-Schwarz.
    quad = world.gain * up**2 * x.r**2/2
    mixed = world.gain * up * x.r * (up * x.g + hypot([groups(left.j, n), groups(right.j, n)]))
    # For the sigmoid both derivative bounds are 1/4.
    dh = w * x.r / 4
    rem_h = (w * x.r) ** 2 / 8
    rem_j = dh * (w * x.g + groups(raw.j, n))
    extra_r = direct + down * (h * quad + p * rem_h + dh * product.r)
    extra_g = direct_j + down * (
        h*mixed + p*rem_j + hj*product.r + dh*(pj + product.g) + (w*x.g/4 + rem_j)*product.r)
    if x.r > 0 and 0 < n*len(gate.j) <= 4096:
        jgain = _motion(world.tensor, expand, contract, left, right, gate, linear, product)
        # Use the actual derivative of h*(L,R) for the defect part.
        dj = (gate.j[:, None, None, :]*np.stack([left.v, right.v])
              + gate.v*np.stack([left.j, right.j], axis=1))
        ddrift = down*world.defect*up*groups(dj, n)
        # The signed first variation includes the change of the sigmoid
        # slope on the reference velocity. Only the second-order tail,
        # the mixed terms and the change of the grid remain.
        second = w*x.r*(w*x.g + w*x.r*groups(raw.j, n)/2)/4
        cross = (w*x.g/4+rem_j)*product.r + dh*product.g
        motion = (jgain+ddrift)*x.r + down*(
            h*world.gain*up**2*x.r*x.g + hj*quad + p*second + pj*rem_h + cross)
        extra_g = extra_g.min(direct_j + motion)
    r = out.r.min((first+drift)*x.r + extra_r).upper()
    g = out.g.min((first+drift)*x.g + extra_g).upper()
    y = Jet(out.a, r, g, out.gap, out.variation)
    if x.bands is not None:
        bands = x.bands.linear(maps, maximum(spectral(a) for a in maps),
                               (off+drift)*x.r+extra_r, (off+drift)*x.g+extra_g)
        if full is not None:
            bands.refine(x.bands, full, first, drift*x.r+extra_r, drift*x.g+extra_g)
        bands.attach(y)
    return y
