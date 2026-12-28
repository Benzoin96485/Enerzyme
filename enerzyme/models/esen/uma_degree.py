"""Frozen edge-degree embedding and its coordinate derivative for UMA small."""
import torch
import triton
import triton.language as tl

from ..mp.ops.triton_support import resolve_neg


@triton.jit
def _degree(w, env, dst, dist, pair, table, node, dw, de, dr, intervals: tl.constexpr,
            reverse: tl.constexpr, n, B: tl.constexpr):
    edge = tl.program_id(0).to(tl.int64) * B + tl.arange(0, B)
    valid = edge < n
    c = tl.arange(0, 128)[None, :]
    target = tl.load(dst + edge, valid, 0).to(tl.int64)
    scale = tl.load(env + edge, valid, 0.) / 5.
    coord = tl.load(dist + edge, valid, 0.) * (intervals / 6.)
    knot = tl.minimum(tl.maximum(coord.to(tl.int32), 0), intervals - 1)
    t = (coord - knot)[:, None]
    element = tl.load(pair + edge, valid, 0).to(tl.int64)
    base = (element * intervals + knot)[:, None] * (4 * 384) + c
    if reverse:
        grad_env = tl.full((B,), 0, tl.float32)
        grad_radius = tl.full((B,), 0, tl.float32)
    for degree in tl.static_range(3):
        address = table + base + degree * 128
        a = tl.load(address, valid[:, None], 0.)
        b = tl.load(address + 384, valid[:, None], 0.)
        k = tl.load(address + 768, valid[:, None], 0.)
        d = tl.load(address + 1152, valid[:, None], 0.)
        value = a + t * (b + t * (k + t * d))
        if reverse:
            grad_value = tl.full((B, 128), 0, tl.float32)
        for off in tl.static_range(2 * degree + 1):
            l = degree * degree + off
            matrix_index = edge * 81 + degree * 9 + l
            direction = tl.load(w + matrix_index, valid, 0.)
            node_index = (target * 1152 + l * 128)[:, None] + c
            if reverse:
                g = tl.load(node + node_index, valid[:, None], 0.)
                grad_direction = tl.sum(g * value, 1)
                tl.store(dw + matrix_index, scale * grad_direction, valid)
                grad_env += grad_direction * direction / 5.
                grad_value += g * (direction * scale)[:, None]
            else:
                tl.atomic_add(node + node_index, value * (direction * scale)[:, None],
                              valid[:, None], sem="relaxed")
        if reverse:
            slope = (intervals / 6.) * (b + t * (2. * k + 3. * t * d))
            grad_radius += tl.sum(grad_value * slope, 1)
    if reverse:
        tl.store(de + edge, grad_env, valid)
        tl.store(dr + edge, grad_radius, valid)


class DegreeScatter(torch.autograd.Function):
    @staticmethod
    def forward(ctx, w, env, dst, distance, pair, table, nodes):
        w, env, dst, distance, pair, table = resolve_neg(w, env, dst, distance, pair, table, contiguous=True)
        out = w.new_zeros(nodes, 9, 128)
        with torch.cuda.device(w.device):
            _degree[(triton.cdiv(len(dst), 4),)](w, env, dst, distance, pair, table, out, w, env, distance,
                                                table.shape[1], False, len(dst), 4)
        ctx.save_for_backward(w, env, dst, distance, pair, table)
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        w, env, dst, distance, pair, table = resolve_neg(*ctx.saved_tensors, contiguous=True)
        dw = torch.zeros_like(w)
        de, dr = (torch.empty_like(v) for v in (env, distance))
        with torch.cuda.device(w.device):
            _degree[(triton.cdiv(len(dst), 4),)](w, env, dst, distance, pair, table, grad.resolve_neg().contiguous(),
                                                dw, de, dr, table.shape[1], True, len(dst), 4)
        return dw, de, None, dr, None, None, None
