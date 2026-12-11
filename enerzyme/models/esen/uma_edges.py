"""Fixed-weight edge evaluation for the lmax=mmax=2 molecular eSEN preset.

One permutation folds the m-major layout into the edge rotations. The two
complex products at each nonzero order become a single real matrix multiply.
Only node states and narrow geometry fields persist between forward and VJP.
"""
import torch
from torch.nn import functional as F


def _order_weights(conv, dtype):
    weights = [conv.fc_m0.weight.to(dtype)]
    for order in conv.so2_m_conv:
        real, imag = order.fc.weight.chunk(2)
        upper = torch.cat((real, -imag), 1)
        lower = torch.cat((imag, real), 1)
        weights.append(torch.cat((upper, lower)).to(dtype))
    return weights, conv.fc_m0.bias.to(dtype)


class PackedConvolution:
    """Inference plan for an already mixed native eSEN edge block."""

    def __init__(self, edge, dtype):
        self.first, self.bias1 = _order_weights(edge.so2_conv_1, dtype)
        self.second, self.bias2 = _order_weights(edge.so2_conv_2, dtype)
        self.radial = edge.so2_conv_1.rad_func
        self.dtype = dtype

    def __call__(self, source, target, rotation, radial, envelope):
        w = rotation.to(self.dtype)
        paired = torch.cat((source, target), -1).to(self.dtype)
        orders = torch.bmm(w, paired).split((3, 4, 2), dim=1)
        with torch.autocast(radial.device.type, dtype=self.dtype, enabled=self.dtype == torch.float16):
            factors = self.radial(radial)
        factors = factors.to(self.dtype).split((768, 512, 256), dim=-1)
        m0 = F.linear(orders[0].flatten(1) * factors[0], self.first[0], self.bias1)
        gates, s0 = m0.split((256, 384), -1)
        gates = gates.sigmoid().view(-1, 2, 128)
        s0 = s0.view(-1, 3, 128)
        h0 = torch.cat((F.silu(s0[:, :1]), s0[:, 1:] * gates), dim=1)
        outputs = [F.linear(h0.flatten(1), self.second[0], self.bias2).view(-1, 3, 128)]
        for m in (1, 2):
            inp = orders[m].reshape(len(w), 2, -1) * factors[m][:, None]
            hidden = F.linear(inp.flatten(1), self.first[m]).view(len(w), 2, 3 - m, 128)
            hidden = hidden * gates[:, None, m - 1:]
            outputs.append(F.linear(hidden.flatten(1), self.second[m]).view(len(w), -1, 128))
        out = torch.bmm(w.transpose(1, 2), torch.cat(outputs, 1))
        return out.float() * envelope[:, None, None]


class _StreamEdges(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, rotation, radial, envelope, src, dst, plan, limit):
        ctx.save_for_backward(x, rotation, radial, envelope, src, dst)
        ctx.plan, ctx.limit = plan, limit
        out = torch.zeros_like(x)
        for start in range(0, src.numel(), limit):
            sl = slice(start, start + limit)
            out.index_add_(0, dst[sl], plan(x[src[sl]], x[dst[sl]], rotation[sl], radial[sl], envelope[sl]))
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        x, rotation, radial, envelope, src, dst = ctx.saved_tensors
        dx = torch.zeros_like(x)
        dw, dr, de = (torch.empty_like(t) for t in (rotation, radial, envelope))
        for start in range(0, src.numel(), ctx.limit):
            sl = slice(start, start + ctx.limit)
            args = [v.detach().requires_grad_() for v in
                    (x[src[sl]], x[dst[sl]], rotation[sl], radial[sl], envelope[sl])]
            with torch.enable_grad():
                result = ctx.plan(*args)
            ds, dt, dw[sl], dr[sl], de[sl] = torch.autograd.grad(result, args, grad[dst[sl]])
            dx.index_add_(0, src[sl], ds)
            dx.index_add_(0, dst[sl], dt)
        return dx, dw, dr, de, None, None, None, None


def stream_convolution(plan, x, state):
    aux = state.aux
    src, dst = state.edge
    if "pair" in aux and getattr(plan, "table", None) is not None:
        impl = _FusedEdges if getattr(plan, "fused", False) else _StoredEdges
        return impl.apply(x, aux["packed_rotation"], aux["distance"], aux["envelope"],
                                  aux["pair"], src, dst, plan, aux["tile_edges"])
    return _StreamEdges.apply(x, aux["packed_rotation"], aux["radial"], aux["envelope"], src, dst,
                              plan, aux["tile_edges"])


def _columns(x):
    return [a.flatten(1) for a in x.split((3, 4, 2), 1)]


def _factor_product(column, factor):
    return (column.view(len(column), -1, factor.shape[1]) * factor[:, None]).flatten(1)


def _pack(columns):
    return torch.cat([c.view(len(c), -1, 128) for c in columns], 1)


def _gate(pre):
    gates, scalar = pre[0].split((256, 384), 1)
    gate = gates.view(-1, 2, 128).sigmoid()
    scalar = scalar.view(-1, 3, 128)
    out = [torch.cat((F.silu(scalar[:, :1]), scalar[:, 1:] * gate), 1).flatten(1)]
    for m in (1, 2):
        x = pre[m].view(-1, 2, 3 - m, 128)
        out.append((x * gate[:, None, m - 1:]).flatten(1))
    return out


def _gate_vjp(pre, grad):
    gates, scalar = pre[0].split((256, 384), 1)
    g = gates.float().view(-1, 2, 128).sigmoid()
    scalar = scalar.float().view(-1, 3, 128)
    delta = grad[0].float().view(-1, 3, 128)
    sigmoid = scalar[:, 0].sigmoid()
    ds = delta[:, 0] * sigmoid * (1 + scalar[:, 0] * (1 - sigmoid))
    dg = delta[:, 1:] * scalar[:, 1:]
    others = []
    for m in (1, 2):
        x = pre[m].float().view(-1, 2, 3 - m, 128)
        dy = grad[m].float().view_as(x)
        dg[:, m - 1:] += (dy * x).sum(dim=1)
        others.append((dy * g[:, None, m - 1:]).flatten(1).to(gates.dtype))
    return [torch.cat(((dg * g * (1 - g)).flatten(1), ds, (delta[:, 1:] * g).flatten(1)), 1)
            .to(gates.dtype), *others]


class _StoredEdges(torch.autograd.Function):
    """Keep the gate preactivation and final local message, with explicit coordinate VJP."""
    @staticmethod
    def forward(ctx, x, rotation, distance, envelope, pair, src, dst, plan, limit):
        from .uma_radial import sample_radial
        out = torch.zeros_like(x)
        stored = torch.empty(len(src), 1408 + 1152, device=x.device, dtype=plan.dtype)
        for start in range(0, len(src), limit):
            sl = slice(start, start + limit)
            w = rotation[sl].to(plan.dtype)
            paired = torch.cat((x[src[sl]], x[dst[sl]]), -1).to(plan.dtype)
            orders = _columns(torch.bmm(w, paired))
            radial = sample_radial(plan.table, pair[sl], distance[sl]).to(plan.dtype)
            factors = radial.split((768, 512, 256), -1)
            pre = [F.linear(_factor_product(a, f), weight, plan.bias1 if m == 0 else None)
                   for m, (a, f, weight) in enumerate(zip(orders, factors, plan.first))]
            local = _pack([F.linear(h, weight, plan.bias2 if m == 0 else None)
                           for m, (h, weight) in enumerate(zip(_gate(pre), plan.second))])
            stored[sl] = torch.cat((*pre, local.flatten(1)), 1)
            msg = torch.bmm(w.transpose(1, 2), local).float() * envelope[sl, None, None]
            out.index_add_(0, dst[sl], msg)
        ctx.save_for_backward(x, rotation, distance, envelope, pair, src, dst, stored)
        ctx.plan, ctx.limit = plan, limit
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        from .uma_radial import sample_radial
        x, rotation, distance, envelope, pair, src, dst, stored = ctx.saved_tensors
        plan = ctx.plan
        dx = torch.zeros_like(x)
        dw, dr, de = (torch.empty_like(t) for t in (rotation, distance, envelope))
        for start in range(0, len(src), ctx.limit):
            sl = slice(start, start + ctx.limit)
            pre = stored[sl].split((640, 512, 256, 1152), 1)
            local = pre[-1].reshape(-1, 9, 128)
            w = rotation[sl].to(plan.dtype)
            dy = grad[dst[sl]].to(plan.dtype)
            rotated = torch.bmm(w, dy)
            de[sl] = (rotated.float() * local.float()).sum((1, 2))
            projected = (rotated.float() * envelope[sl, None, None]).to(plan.dtype)
            dh = [a @ weight for a, weight in zip(_columns(projected), plan.second)]
            dpre = _gate_vjp(pre, dh)
            gated = [a @ weight for a, weight in zip(dpre, plan.first)]
            paired = torch.cat((x[src[sl]], x[dst[sl]]), -1).to(plan.dtype)
            inputs = _columns(torch.bmm(w, paired))
            values = sample_radial(plan.table, pair[sl], distance[sl]).to(plan.dtype)
            slopes = sample_radial(plan.table, pair[sl], distance[sl], derivative=True)
            radius_grad = 0
            directions = []
            for g, inp, val, slope in zip(gated, inputs, values.split((768, 512, 256), 1),
                                          slopes.split((768, 512, 256), 1)):
                z = (g.float() * inp.float()).view(len(g), -1, val.shape[1]).sum(1)
                radius_grad = radius_grad + (z * slope).sum(1)
                directions.append(_factor_product(g, val))
            dr[sl] = radius_grad
            direction = torch.cat([a.view(len(a), -1, 256) for a in directions], 1)
            nodes = torch.bmm(w.transpose(1, 2), direction)
            ds, dt = nodes.float().chunk(2, -1)
            dx.index_add_(0, src[sl], ds)
            dx.index_add_(0, dst[sl], dt)
            angular = torch.bmm(direction, paired.transpose(1, 2)).float()
            dw[sl] = angular + torch.bmm(local, dy.transpose(1, 2)).float() * envelope[sl, None, None]
        return dx, dw, dr, de, None, None, None, None, None


class _FusedEdges(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, rotation, distance, envelope, pair, src, dst, plan, limit):
        from .uma_so2_cuda import arrays, forward_tile
        out = torch.zeros_like(x)
        retained = arrays(x, len(src), (640, 512, 256, 384, 512, 256))
        with torch.cuda.device(x.device):
            for start in range(0, len(src), limit):
                sl = slice(start, start + limit)
                pieces = [v[sl] for v in retained]
                forward_tile(x, rotation[sl], src[sl], dst[sl], distance[sl], envelope[sl], pair[sl],
                             plan, pieces[:3], pieces[3:], out)
        ctx.save_for_backward(x, rotation, distance, envelope, pair, src, dst, *retained)
        ctx.plan, ctx.limit = plan, limit
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        from .uma_so2_cuda import backward_tile
        x, rotation, distance, envelope, pair, src, dst, *retained = ctx.saved_tensors
        dx, dw, dr, de = (torch.zeros_like(v) for v in (x, rotation, distance, envelope))
        grad = grad.contiguous()
        with torch.cuda.device(x.device):
            for start in range(0, len(src), ctx.limit):
                sl = slice(start, start + ctx.limit)
                pieces = [v[sl] for v in retained]
                backward_tile(x, rotation[sl], src[sl], dst[sl], distance[sl], envelope[sl], pair[sl],
                              ctx.plan, pieces[:3], pieces[3:], grad, dx, dw[sl], dr[sl], de[sl])
        return dx, dw, dr, de, None, None, None, None, None
