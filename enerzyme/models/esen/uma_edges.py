"""Fixed-weight edge evaluation for the lmax=mmax=2 molecular eSEN preset.

One permutation folds the m-major layout into the edge rotations. The two
complex products at each nonzero order become a single real matrix multiply.
The tiled path recomputes messages for the coordinate derivative. The Hopper
path retains half-precision edge messages when GPU memory permits.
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
        src, dst = src.resolve_neg(), dst.resolve_neg()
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
        src, dst = src.resolve_neg(), dst.resolve_neg()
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
        return _FusedEdges.apply(x, aux["packed_rotation"], aux["distance"], aux["envelope"],
                                  aux["pair"], src, dst, plan, aux["tile_edges"])
    return _StreamEdges.apply(x, aux["packed_rotation"], aux["radial"], aux["envelope"], src, dst,
                              plan, aux["tile_edges"])


class _FusedEdges(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, rotation, distance, envelope, pair, src, dst, plan, limit):
        from ..mp.ops.triton_support import resolve_neg
        from .uma_so2_cuda import arrays, forward_tile
        # Resolve shared inputs once, before slicing the interaction into tiles.
        x, rotation, distance, envelope, pair, src, dst, table = resolve_neg(
            x, rotation, distance, envelope, pair, src, dst, plan.table, contiguous=True)
        out = torch.zeros_like(x)
        retained = arrays(x, len(src), (640, 512, 256, 384, 512, 256))
        with torch.cuda.device(x.device):
            for start in range(0, len(src), limit):
                sl = slice(start, start + limit)
                pieces = [v[sl] for v in retained]
                forward_tile(x, rotation[sl], src[sl], dst[sl], distance[sl], envelope[sl], pair[sl],
                             plan, table, pieces[:3], pieces[3:], out)
        ctx.save_for_backward(x, rotation, distance, envelope, pair, src, dst, table, *retained)
        ctx.plan, ctx.limit = plan, limit
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        from ..mp.ops.triton_support import resolve_neg
        from .uma_so2_cuda import backward_tile
        x, rotation, distance, envelope, pair, src, dst, table, *retained = resolve_neg(
            *ctx.saved_tensors, contiguous=True)
        dx, dw, dr, de = (torch.zeros_like(v) for v in (x, rotation, distance, envelope))
        grad = grad.resolve_neg().contiguous()
        with torch.cuda.device(x.device):
            for start in range(0, len(src), ctx.limit):
                sl = slice(start, start + ctx.limit)
                pieces = [v[sl] for v in retained]
                backward_tile(x, rotation[sl], src[sl], dst[sl], distance[sl], envelope[sl], pair[sl],
                              ctx.plan, table, pieces[:3], pieces[3:], grad, dx, dw[sl], dr[sl], de[sl])
        return dx, dw, dr, de, None, None, None, None, None
