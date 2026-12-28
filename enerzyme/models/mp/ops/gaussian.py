"""Gaussian interactions on a directed graph of 3D centers.

Adapted from KurbanIntelligenceLab/TUCIP (MIT, see mp/NOTICE).
"""

import math
import torch

from .contraction import dot, outer, quadratic_form


# erf(sqrt(u))/sqrt(u). At u=1/4 the first omitted term in the
# second derivative is below 2.3e-8 (degree 7) or 3e-16 (degree 12).
_ERF_SERIES = tuple(
    (2 / math.sqrt(math.pi)) * (-1)**k / (math.factorial(k) * (2*k + 1))
    for k in range(13)
)


def gaussian_coulomb(d2, a, *, with_derivative=False):
    """Evaluate erf(a*r)/r, optionally with the derivative w.r.t. d2 = r².

    The even series in squared distance has regular mixed derivatives
    at coincidence. Mask *before* evaluating both branches so neither
    a singular root nor large unused powers can contaminate backward.
    """
    a2 = a * a
    u = a2 * d2
    small = u <= 0.25
    t = torch.where(small, u, 0.0)
    safe = torch.where(small, 1.0, u)
    root = safe.sqrt()
    direct = root.erf() / root
    coeffs = _ERF_SERIES if u.dtype == torch.float64 else _ERF_SERIES[:8]
    series = coeffs[-1]
    slope = 0.0
    for coefficient in coeffs[-2::-1]:
        if with_derivative:
            slope = series + t * slope
        series = coefficient + t * series
    value = a * torch.where(small, series, direct)
    if not with_derivative:
        return value
    direct_slope = (_ERF_SERIES[0] * torch.exp(-safe) - direct) / (2 * safe)
    return value, a * a2 * torch.where(small, slope, direct_slope)


def adjugate(s):
    cofactor = torch.linalg.cross(s.roll(-1, 1), s.roll(-2, 1), dim=-1)
    det = dot(s[:, 0], cofactor[:, 0]).clamp_min(1e-8)
    return cofactor.transpose(1, 2), det


def gaussian_overlap(graph, shape, d, u, anisotropic=True, *, shared_outer=False):
    """Pair precision displacement, directional variances, trace and six overlap features."""
    if (
        anisotropic
        and getattr(graph, "backend", None) is not None
        and graph.use_triton(shape, d, u, tuples=True)
    ):
        from ._gaussian_cuda import GaussianPairs

        precision, logdet, trace, sa, sb, gaussian, overlap, cov = GaussianPairs.apply(
            shape, d, u, graph
        )
        return (
            precision,
            sa,
            sb,
            trace,
            torch.stack((overlap, gaussian, 0.1 * logdet, sa, sb, cov), -1),
        )
    a, b = graph.left(shape), graph.right(shape)
    pair = a + b
    if anisotropic:
        adj, det = adjugate(pair)
        precision = torch.bmm(adj / det[:, None, None], d.unsqueeze(-1)).squeeze(-1)
        logdet = det.log()
    else:
        variance = pair[:, 0, 0]
        precision = d / variance[:, None]
        logdet = 3 * variance.log()
    trace = pair.diagonal(dim1=1, dim2=2).sum(-1)
    if shared_outer:
        dyad = outer(u, u)
        sa, sb = dot(dyad, a, (1, 2)), dot(dyad, b, (1, 2))
    else:
        sa = quadratic_form(u, a, u)
        sb = quadratic_form(u, b, u)
    gaussian = torch.exp(-0.5 * dot(d, precision))
    overlap = gaussian * torch.exp(-0.5 * logdet) * (2 * math.pi) ** (-1.5)
    stats = torch.stack(
        (overlap, gaussian, logdet * 0.1, sa, sb, dot(a, b, (1, 2)) * 0.1), -1
    )
    return precision, sa, sb, trace, stats


def gaussian_shells(moments, sa, sb, trace, r2, soft, tau2, *, triton=False):
    """Radial shells from dipole and quadrupole projections on both endpoints."""
    fields = (moments, sa, sb, trace, r2, soft, tau2)
    if (
        triton
        and moments.is_cuda
        and not tau2.requires_grad
        and tau2.numel() <= 1024
        and all(x.dtype == torch.float32 and x.device == moments.device for x in fields)
    ):
        from ._gaussian_cuda import GaussianShells

        return GaussianShells.apply(*fields)
    di, dj, dij, qi, qj = moments.chunk(5, -1)
    parallel = (sa + sb)[:, None] + tau2
    iso = (trace / 3)[:, None] + tau2
    monopole = torch.exp(-0.5 * r2[:, None] / parallel) * torch.rsqrt(parallel) / iso
    scale = soft[:, None] / parallel
    return torch.cat(
        [
            monopole,
            monopole * (dij / iso - (di * scale) * (dj * scale)),
            monopole * (0.5 * (qi + qj) + qi * qj),
        ],
        -1,
    )
