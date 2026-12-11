"""Fused layout changes for the three order GEMMs in UMA-s-1.2.1.

Rows of the rotated local state are m-major. Orders 0, 1 and 2 occupy
3, 4 and 2 rows. Real and imaginary rows of a given order share radial
weights. Node features always have 128 channels.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _load_orders(a, b, c, edge, l, channel, channels: tl.constexpr):
    r = tl.load(a + edge * (3 * channels) + l[:, None] * channels + channel[None, :],
                l[:, None] < 3, 0.)
    r += tl.load(b + edge * (4 * channels) + (l[:, None] - 3) * channels + channel[None, :],
                 (l[:, None] >= 3) & (l[:, None] < 7), 0.)
    r += tl.load(c + edge * (2 * channels) + (l[:, None] - 7) * channels + channel[None, :],
                 (l[:, None] >= 7) & (l[:, None] < 9), 0.)
    return r.to(tl.float16)


@triton.jit
def _store_orders(a, b, c, edge, l, channel, value, channels: tl.constexpr):
    tl.store(a + edge * (3 * channels) + l[:, None] * channels + channel[None, :],
             value, l[:, None] < 3)
    tl.store(b + edge * (4 * channels) + (l[:, None] - 3) * channels + channel[None, :],
             value, (l[:, None] >= 3) & (l[:, None] < 7))
    tl.store(c + edge * (2 * channels) + (l[:, None] - 7) * channels + channel[None, :],
             value, (l[:, None] >= 7) & (l[:, None] < 9))


@triton.jit
def _rotate(x, wptr, src, dst, table, dist, pairs, env, a, b, c, dx, dw, dr,
            intervals: tl.constexpr, mode: tl.constexpr, C: tl.constexpr):
    edge = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1)
    side = tile // (128 // C)
    channel = (tile % (128 // C)) * C + tl.arange(0, C)
    l = tl.arange(0, 16)
    valid_w = (l[:, None] < 9) & (l[None, :] < 9)
    w = tl.load(wptr + edge * 81 + l[:, None] * 9 + l[None, :], valid_w, 0.).to(tl.float16)
    if mode == "upstream":
        node = tl.load(dst + edge)
    else:
        node = tl.where(side == 0, tl.load(src + edge), tl.load(dst + edge))
    node_addr = node.to(tl.int64) * 1152 + l[:, None] * 128 + channel[None, :]
    features = tl.load(x + node_addr, l[:, None] < 9, 0.).to(tl.float16)
    aligned = tl.dot(w, features)
    if mode == "upstream":
        value = aligned * tl.load(env + edge)
        _store_orders(a, b, c, edge, l, channel, value, 128)
    else:
        pair = tl.load(pairs + edge).to(tl.int64)
        coord = tl.load(dist + edge) * (intervals / 6.)
        knot = tl.minimum(tl.maximum(coord.to(tl.int32), 0), intervals - 1)
        t = coord - knot
        radial_row = tl.where(l < 5, l, tl.where(l < 7, l - 2, 5))
        columns = radial_row[:, None] * 256 + (side * 128 + channel)[None, :]
        address = table + (pair * intervals + knot) * (4 * 1536) + columns
        a0 = tl.load(address)
        a1 = tl.load(address + 1536)
        a2 = tl.load(address + 3072)
        a3 = tl.load(address + 4608)
        radial = (a0 + t * (a1 + t * (a2 + t * a3))).to(tl.float16)
        if mode == "inputs":
            value = aligned.to(tl.float16) * radial
            _store_orders(a, b, c, edge, l, side * 128 + channel, value, 256)
        else:
            g = _load_orders(a, b, c, edge, l, side * 128 + channel, 256)
            direction = (g * radial).to(tl.float16)
            node_grad = tl.dot(tl.trans(w), direction)
            tl.atomic_add(dx + node_addr, node_grad, l[:, None] < 9, sem="relaxed")
            matrix_grad = tl.dot(direction, tl.trans(features))
            tl.atomic_add(dw + edge * 81 + l[:, None] * 9 + l[None, :], matrix_grad, valid_w, sem="relaxed")
            slope = (a1 + t * (2. * a2 + 3. * t * a3)) * (intervals / 6.)
            distance_grad = tl.sum(tl.sum(aligned * g.to(tl.float32) * slope, 1), 0)
            tl.atomic_add(dr + edge, distance_grad, sem="relaxed")


@triton.jit
def _inverse(a, b, c, wptr, env, dst, output, grad, dw, de, backward: tl.constexpr, C: tl.constexpr):
    edge = tl.program_id(0).to(tl.int64)
    channel = tl.program_id(1) * C + tl.arange(0, C)
    l = tl.arange(0, 16)
    valid_w = (l[:, None] < 9) & (l[None, :] < 9)
    w = tl.load(wptr + edge * 81 + l[:, None] * 9 + l[None, :], valid_w, 0.).to(tl.float16)
    local = _load_orders(a, b, c, edge, l, channel, 128)
    node = tl.load(dst + edge).to(tl.int64)
    address = node * 1152 + l[:, None] * 128 + channel[None, :]
    scale = tl.load(env + edge)
    cartesian = tl.dot(tl.trans(w), local)
    if backward:
        g = tl.load(grad + address, l[:, None] < 9, 0.).to(tl.float16)
        dmat = tl.dot(local, tl.trans(g)) * scale
        tl.atomic_add(dw + edge * 81 + l[:, None] * 9 + l[None, :], dmat, valid_w, sem="relaxed")
        tl.atomic_add(de + edge, tl.sum(tl.sum(cartesian * g.to(tl.float32), 1), 0), sem="relaxed")
    else:
        tl.atomic_add(output + address, cartesian * scale, l[:, None] < 9, sem="relaxed")


@triton.jit
def _gate_kernel(p0, p1, p2, d0, d1, d2, o0, o1, o2, n, reverse: tl.constexpr,
                 B: tl.constexpr):
    edge = tl.program_id(0).to(tl.int64) * B + tl.arange(0, B)
    col = tl.arange(0, 128)[None, :]
    valid = edge[:, None] < n
    p = edge[:, None] * 640 + col
    j = edge[:, None] * 384 + col
    pa = tl.load(p0 + p, valid, 0.).to(tl.float32)
    pb = tl.load(p0 + p + 128, valid, 0.).to(tl.float32)
    g1 = tl.sigmoid(pa)
    g2 = tl.sigmoid(pb)
    scalar = tl.load(p0 + p + 256, valid, 0.).to(tl.float32)
    sig = tl.sigmoid(scalar)
    v1 = tl.load(p0 + p + 384, valid, 0.).to(tl.float32)
    v2 = tl.load(p0 + p + 512, valid, 0.).to(tl.float32)
    if reverse:
        ds = tl.load(d0 + j, valid, 0.)
        dv1 = tl.load(d0 + j + 128, valid, 0.)
        dv2 = tl.load(d0 + j + 256, valid, 0.)
        s1 = dv1 * v1
        s2 = dv2 * v2
        tl.store(o0 + p + 256, ds * sig * (1. + scalar * (1. - sig)), valid)
        tl.store(o0 + p + 384, dv1 * g1, valid)
        tl.store(o0 + p + 512, dv2 * g2, valid)
    else:
        tl.store(o0 + j, scalar * sig, valid)
        tl.store(o0 + j + 128, v1 * g1, valid)
        tl.store(o0 + j + 256, v2 * g2, valid)
    for row in tl.static_range(4):
        k = edge[:, None] * 512 + row * 128 + col
        val = tl.load(p1 + k, valid, 0.)
        if reverse:
            delta = tl.load(d1 + k, valid, 0.)
            if row % 2 == 0:
                s1 += val.to(tl.float32) * delta
            else:
                s2 += val.to(tl.float32) * delta
            val = delta
        tl.store(o1 + k, val * (g1 if row % 2 == 0 else g2), valid)
    for row in tl.static_range(2):
        k = edge[:, None] * 256 + row * 128 + col
        val = tl.load(p2 + k, valid, 0.)
        if reverse:
            delta = tl.load(d2 + k, valid, 0.)
            s2 += val.to(tl.float32) * delta
            val = delta
        tl.store(o2 + k, val * g2, valid)
    if reverse:
        tl.store(o0 + p, s1 * g1 * (1. - g1), valid)
        tl.store(o0 + p + 128, s2 * g2 * (1. - g2), valid)


def arrays(x, rows, widths):
    return tuple(torch.empty((rows, width), device=x.device, dtype=torch.float16) for width in widths)


def linears(inputs, weights, bias, outputs):
    for m, (v, weight, out) in enumerate(zip(inputs, weights, outputs)):
        if m == 0:
            torch.addmm(bias, v, weight.T, out=out)
        else:
            torch.mm(v, weight.T, out=out)


def gate(pre, grads=None):
    out = arrays(pre[0], len(pre[0]), (640 if grads is not None else 384, 512, 256))
    _gate_kernel[(triton.cdiv(len(pre[0]), 4),)](*pre, *(pre if grads is None else grads),
                                                *out, len(pre[0]), grads is not None, 4)
    return out


def forward_tile(x, w, src, dst, radius, env, pairs, plan, pre, local, out):
    rows = len(src)
    order = arrays(x, rows, (768, 1024, 512))
    _rotate[(rows, 4)](x, w, src, dst, plan.table, radius, pairs, env, *order, x, w, radius,
                       plan.table.shape[1], "inputs", 64)
    linears(order, plan.first, plan.bias1, pre)
    linears(gate(pre), plan.second, plan.bias2, local)
    _inverse[(rows, 2)](*local, w, env, dst, out, x, w, radius, False, 64)


def backward_tile(x, w, src, dst, radius, env, pairs, plan, pre, local, grad, dx, dw, dr, de):
    rows = len(src)
    dlocal = arrays(x, rows, (384, 512, 256))
    _rotate[(rows, 2)](grad, w, src, dst, plan.table, radius, pairs, env, *dlocal,
                       dx, dw, dr, plan.table.shape[1], "upstream", 64)
    _inverse[(rows, 2)](*local, w, env, dst, dx, grad, dw, de, True, 64)
    dh = [a @ weight for a, weight in zip(dlocal, plan.second)]
    order = [a @ weight for a, weight in zip(gate(pre, dh), plan.first)]
    _rotate[(rows, 4)](x, w, src, dst, plan.table, radius, pairs, env, *order, dx, dw, dr,
                       plan.table.shape[1], "vjp", 64)
