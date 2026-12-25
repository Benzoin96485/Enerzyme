"""Learned exponential and sinc radial basis for soft distances.

Adapted from KurbanIntelligenceLab/TUCIP (MIT, see mp/NOTICE).
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .envelope import c3_cutoff_envelope


def safe_sinc(x):
    """Normalized sinc with a differentiable expansion about the origin."""
    p = math.pi * x
    near = p.abs() < 1e-2
    # The inactive polynomial can otherwise overflow in a low-precision
    # backward pass, even at ordinary frequencies.
    s = p.masked_fill(~near, 0.0).square()
    t = torch.where(near, 1.0, p)
    return torch.where(near, 1 - s / 6 + s.square() / 120 - s**3 / 5040, t.sin() / t)


class HybridExpSincRBF(nn.Module):
    def __init__(self, num_radial: int = 32, r_max: float = 5.5, r0: float = 0.06):
        super().__init__()
        if type(num_radial) is not int or num_radial < 4 or num_radial % 2:
            raise ValueError("HybridExpSincRBF requires an even width of at least four")
        if not (0 < r_max < math.inf and 0 < r0 < math.inf):
            raise ValueError(
                "HybridExpSincRBF requires positive finite cutoff and softening radius"
            )
        self.num_radial = num_radial
        self.n_exp = num_radial // 2
        self.n_sinc = num_radial - self.n_exp
        self.r_max = r_max
        self.r0 = r0
        self.d_eff_max = math.sqrt(r_max * r_max + r0 * r0) - r0
        alpha_init = 0.85
        self.raw_alpha = nn.Parameter(
            torch.tensor(math.log(math.expm1(alpha_init - 0.15)), dtype=torch.float32)
        )
        xi_min = math.exp(-alpha_init * self.d_eff_max)
        centers_init = torch.linspace(xi_min, 1.0, self.n_exp, dtype=torch.float32)
        self.exp_centers = nn.Parameter(centers_init)
        delta_xi = (1.0 - xi_min) / max(self.n_exp - 1, 1)
        beta_init = 0.5 / (delta_xi * delta_xi)
        raw_beta = (
            math.log(math.expm1(max(beta_init, 1.0))) if beta_init < 20.0 else beta_init
        )
        self.raw_exp_betas = nn.Parameter(
            torch.full((self.n_exp,), raw_beta, dtype=torch.float32)
        )
        freqs_init = torch.arange(1, self.n_sinc + 1, dtype=torch.float32)
        raw_freqs = torch.log(torch.expm1(freqs_init.clamp(max=15.0)))
        raw_freqs = torch.where(freqs_init >= 15.0, freqs_init, raw_freqs)
        self.raw_sinc_freqs = nn.Parameter(raw_freqs)

    def forward(self, d_sq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        dt = d_sq.dtype
        d_eff = torch.sqrt(d_sq + self.r0 * self.r0) - self.r0
        x = d_eff * (1.0 / self.d_eff_max)
        env = c3_cutoff_envelope(x)
        alpha = F.softplus(self.raw_alpha.to(dtype=dt)) + 0.15
        xi = torch.exp(-alpha * d_eff).unsqueeze(-1)
        betas = F.softplus(self.raw_exp_betas.to(dtype=dt)) + 0.5
        centers = self.exp_centers.to(dtype=dt)
        exp_rbf = torch.exp(-betas * (xi - centers) ** 2)
        freqs = F.softplus(self.raw_sinc_freqs.to(dtype=dt)) + 0.25
        sinc_rbf = safe_sinc(x.unsqueeze(-1) * freqs)
        return (torch.cat((exp_rbf, sinc_rbf), -1) * env.unsqueeze(-1), env)

    def frozen_coefficients(self):
        """Prepare fixed CUDA coefficients before graph capture."""
        if any(p.requires_grad for p in self.parameters()):
            raise ValueError("a frozen radial basis requires fixed weights")
        return (
            float(F.softplus(self.raw_alpha) + 0.15),
            self.exp_centers.contiguous(),
            F.softplus(self.raw_exp_betas) + 0.5,
            F.softplus(self.raw_sinc_freqs) + 0.25,
            1 / self.d_eff_max,
            self.r0,
        )

    def pairs(self, graph, positions, radii, *, coefficients=None):
        """Compute softened displacements and the radial basis for a fixed graph.

        The per-edge softening applies to the geometry. The basis uses its
        own reference radius so that its support is independent of edge type.
        """
        if positions.shape != (graph.size, 3) or radii.shape != graph.i.shape:
            raise ValueError(
                "expected 3D node positions and one softening radius per edge"
            )
        if coefficients is not None and (
            len(coefficients) != 6
            or any(
                x.shape != (self.n_exp,) or x.requires_grad or not x.is_contiguous()
                for x in coefficients[1:4]
            )
        ):
            raise ValueError("expected fixed coefficients matching the radial width")
        if (
            coefficients is not None
            and not radii.requires_grad
            and self.n_exp <= 1024
            and graph.use_triton(positions, radii, *coefficients[1:4])
        ):
            from ._hybrid_cuda import HybridPairs

            return HybridPairs.apply(positions, graph, radii, coefficients)
        d = graph.left(positions) - graph.right(positions)
        r2 = d.square().sum(-1)
        soft = (r2 + radii.square()).sqrt()
        unit = d / soft[:, None]
        return d, r2, soft, soft - radii, unit, unit.square().sum(-1), *self(r2)
