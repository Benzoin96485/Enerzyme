"""Cartesian cloud geometry. Adapted from TUCIP (MIT, see LICENSE).

Every operation uses differentiable PyTorch including at coincident centers.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

from ..mp.nn.field_norm import BiasFreeRMSNorm
from ..mp.ops.contraction import dot as dot


def cat(parts):
    return torch.cat(parts, dim=-1)


def covariance(owner, h, v, q):
    """The quadrupole perturbation acts on the factor, never on Sigma directly."""
    raw = owner.cov_mlp(h)
    scale = owner.s_min + F.softplus(raw[:, :1])
    factor = scale.unsqueeze(-1) * owner.eye3
    if not owner.anisotropic:
        return factor.square()
    gv, gq = raw[:, 1:].split((v.size(-1), q.size(-1)), -1)
    gv = F.softplus(gv) * (0.5 / v.size(-1))
    gq = torch.tanh(gq) * (0.12 / math.sqrt(q.size(-1)))
    v = v / (1 + (v.square().sum(1, keepdim=True) + 1e-6).sqrt())
    q = q / (1 + (q.square().sum((1, 2), keepdim=True) + 1e-6).sqrt())
    factor = factor + torch.bmm(v * gv[:, None], v.transpose(1, 2))
    factor = factor + torch.bmm(q.flatten(1, 2), gq.unsqueeze(-1)).reshape(-1, 3, 3)
    return torch.bmm(factor, factor.transpose(1, 2))


class BlockInvariantRMSNorm(nn.Module):
    def __init__(self, d_s: int, d_v: int, d_q: int, linear_mix: float = 0.15):
        super().__init__()
        self.d_s = d_s
        self.d_v = d_v
        self.d_q = d_q
        self.norm_s = BiasFreeRMSNorm(d_s, eps=1e-06, linear_mix=linear_mix)
        self.norm_g = BiasFreeRMSNorm(3, eps=0.0001, linear_mix=max(linear_mix, 0.25))
        self.norm_v = BiasFreeRMSNorm(d_v, eps=0.0001, linear_mix=linear_mix)
        self.norm_q = BiasFreeRMSNorm(d_q, eps=0.0001, linear_mix=linear_mix)

    def forward(self, inv):
        chunks = inv.split((self.d_s, 3, self.d_v, self.d_q), dim=-1)
        return cat(
            [
                norm(x)
                for norm, x in zip(
                    (self.norm_s, self.norm_g, self.norm_v, self.norm_q), chunks
                )
            ]
        )
