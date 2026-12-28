"""Evaluate the scalar 1-S product as a per-channel cubic and its coordinate VJP."""
import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from ..mp.ops.triton_support import resolve_neg


@torch.no_grad()
def product_tables(contraction):
    # Homogenize degrees one and two with a seventeenth coordinate fixed at one.
    # With this convention P(x) = x · grad(P)/3, including the fixed coordinate.
    device = contraction.weights_max.device
    weights = (contraction.weights[1], contraction.weights[0], contraction.weights_max)
    channels = weights[0].shape[-1]
    coeff = torch.zeros(17, 17, 17, channels, dtype=weights[0].dtype, device='cpu')
    for degree, w in enumerate(weights, 1):
        u = contraction.U_tensors(degree).detach().cpu()
        idx = (slice(16),) * degree + (16,) * (3 - degree)
        coeff[idx] = u @ w[0].detach().cpu()
    derivative = coeff + coeff.transpose(0, 1) + coeff.permute(2, 0, 1, 3)
    j, k = torch.triu_indices(17, 17, device="cpu")
    terms = derivative[:, j, k] + derivative[:, k, j] * (j != k)[None, :, None]
    present = terms.ne(0).any(-1)
    count = int(present.sum(1).max())
    i, term = torch.where(present)
    slot = (present.long().cumsum(1) - 1)[i, term]
    pairs = torch.full((count, 17), 16 * 17 + 16, dtype=torch.int32, device="cpu")
    packed = coeff.new_zeros(count, channels, 17)
    pairs[slot, i] = (j[term] * 17 + k[term]).int()
    packed[slot, :, i] = terms[i, term]
    return pairs.to(device), packed.to(device)


@triton.jit
def _scalar_cubic(X, PAIR, W, OUT, DX, N, TERMS: tl.constexpr, CHANNELS: tl.constexpr,
                  ROWS: tl.constexpr):
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    a = tl.arange(0, 32)
    valid = row < N
    jac = tl.full((ROWS, 32), 0., tl.float64)
    for term in range(TERMS):
        pair = tl.load(PAIR + term * 17 + a, a < 17, 288)
        j, k = pair // 17, pair % 17
        xj = tl.load(X + row[:, None] * 16 + j[None, :], valid[:, None] & (j[None, :] < 16), 1.)
        xk = tl.load(X + row[:, None] * 16 + k[None, :], valid[:, None] & (k[None, :] < 16), 1.)
        wi = tl.load(W + (term * CHANNELS + row % CHANNELS)[:, None] * 17 + a[None, :],
                     a[None, :] < 17, 0.)
        jac += (xj * xk) * wi
    x = tl.load(X + row[:, None] * 16 + a[None, :], valid[:, None] & (a[None, :] < 16), 1.)
    tl.store(OUT + row, tl.sum(jac * x, 1) / 3., valid)
    tl.store(DX + row[:, None] * 16 + a[None, :], jac, valid[:, None] & (a[None, :] < 16))


class ScalarProduct(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, pairs, weight):
        """Evaluate the scalar cubic and retain its Jacobian for the force calculation."""
        x, pairs, weight = resolve_neg(x, pairs, weight, contiguous=True)
        out = x.new_empty(x.shape[:2])
        jac = torch.empty_like(x)
        n = out.numel()
        if n:
            with torch.cuda.device_of(x):
                _scalar_cubic[(triton.cdiv(n, 32),)](x, pairs, weight, out, jac, n, len(pairs), x.shape[1], 32)
        ctx.save_for_backward(jac)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        (jac,) = ctx.saved_tensors
        return grad[:, :, None] * jac, None, None
