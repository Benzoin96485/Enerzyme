# Adapted from IQuestLab/UBio-MolFM (MIT)
# https://github.com/IQuestLab/UBio-MolFM
"""Sparse SO(2) tensor products and degree-wise path projections.

Implements align → sparse CG re-index (P) → inverse align for
``h ⊗ R(r)`` with geometric degree ``ℓ_f = 1`` (Huang et al., 2026).
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from itertools import groupby

import numpy as np
import torch
from torch import nn

from ..cg import wigner_3j


def drop_duplicates_random(arr, key):
    result = []
    seen = set()
    indices = list(range(len(arr)))
    random.shuffle(indices)
    for i in indices:
        val = key(arr[i])
        if val not in seen:
            result.append(arr[i])
            seen.add(val)
    return result


def wigner_3j_wonorm(l1: int, l2: int, l3: int, norm: bool = False) -> torch.Tensor:
    return wigner_3j(l1, l2, l3, dtype=torch.float64, device="cpu", normalized=norm)


@dataclass
class Instruction:
    l1: int = None
    l2: int = None
    l3: int = None
    start_idx_l1: int = None
    start_idx_l3: int = None


def path_layout(l1_list, l2, l3_legal=None, drop_path=False):
    legal_l1l2l3 = []
    input_start_idx = 0
    for l1 in l1_list:
        for l3 in range(abs(l1 - l2), l1 + l2 + 1):
            if l3_legal is not None and l3 not in l3_legal:
                continue
            legal_l1l2l3.append(Instruction(l1=l1, l2=l2, l3=l3, start_idx_l1=input_start_idx))
        input_start_idx += 2 * l1 + 1

    if drop_path:
        legal_l1l2l3 = drop_duplicates_random(legal_l1l2l3, key=lambda x: x.l3)

    paths = sorted(legal_l1l2l3, key=lambda x: x.l3)
    multiplicities = [[k, len(list(g))] for k, g in groupby([tmp.l3 for tmp in paths])]
    return paths, multiplicities


def sparse_coefficients(paths):
    selected_idx = []
    CG_weight = []
    output_start_idx = 0
    for ins in paths:
        l1, l2_i, l3, start_idx = ins.l1, ins.l2, ins.l3, ins.start_idx_l1
        ins.start_idx_l3 = output_start_idx
        C = wigner_3j_wonorm(l1, l2_i, l3, norm=False)[:, l2_i].numpy()
        for m3 in range(2 * l3 + 1):
            m1 = np.nonzero(C[:, m3])[0]
            if len(m1) == 0:
                selected_idx.append(0)
                CG_weight.append(0.0)
            elif len(m1) == 1:
                selected_idx.append(int(m1[0] + start_idx))
                CG_weight.append(float(C[m1[0], m3]))
            else:
                raise ValueError("CG coeff is wrong")
        output_start_idx += 2 * l3 + 1

    return torch.tensor(selected_idx, dtype=torch.long), torch.tensor(CG_weight, dtype=torch.float32)


class SO2PathMix(nn.Module):
    """Mix paths into channels separately for every output degree."""

    def __init__(self, multiplicities, in_c, out_c, with_linear=True):
        super().__init__()
        self.l3_sequential = multiplicities
        self.out_linear = nn.ModuleList([])
        self.with_linear = with_linear
        self.in_c = in_c
        self.out_c = out_c

        if with_linear:
            if in_c is None or out_c is None:
                raise ValueError("SO2_TP_givenl2 must set in_c and out_c")
            for tmp_l3, tmp_l3_cnt in self.l3_sequential:
                self.out_linear.append(nn.Linear(tmp_l3_cnt * in_c, out_c, bias=False))

        path_norm = []
        for tmp_l3, tmp_l3_cnt in self.l3_sequential:
            path_norm.append(torch.ones(2 * tmp_l3 + 1) * tmp_l3_cnt)
        self.path_norm = nn.Parameter(
            1 / torch.sqrt(torch.cat(path_norm, dim=0).reshape(1, -1, 1)),
            requires_grad=False,
        )

    def forward(self, so2_irreps):
        return self.forward_linear(so2_irreps)

    def forward_linear(self, so2_irreps):
        bs = so2_irreps.shape[0]
        start_idx = 0
        out = []
        for idx, (tmp_l3, tmp_l3_cnt) in enumerate(self.l3_sequential):
            end_idx = start_idx + (tmp_l3 * 2 + 1) * tmp_l3_cnt
            out.append(
                self.out_linear[idx](
                    so2_irreps[:, start_idx:end_idx]
                    .reshape(bs, tmp_l3_cnt, tmp_l3 * 2 + 1, -1)
                    .permute(0, 2, 1, 3)
                    .reshape(bs, tmp_l3 * 2 + 1, -1)
                )
            )
            start_idx = end_idx
        return torch.cat(out, dim=1) * self.path_norm


class SO2_TP_givenl2(SO2PathMix):
    """Sparse CG re-index (EAAS operator P) for fixed geometric degree ``l2``."""

    def __init__(
        self,
        l1_list,
        l2,
        l3_legal=None,
        in_c=None,
        out_c=None,
        drop_path=False,
        with_linear=False,
    ):
        paths, multiplicities = path_layout(l1_list, l2, l3_legal, drop_path)
        super().__init__(multiplicities, in_c, out_c, with_linear)
        self.legal_l1l2l3 = paths
        index, weight = sparse_coefficients(paths)
        self.selected_idx = nn.Parameter(index, requires_grad=False)
        self.CG_weight = nn.Parameter(weight, requires_grad=False)

    def forward(self, in_irreps, with_linear=True):
        so2_irreps = in_irreps[:, self.selected_idx] * self.CG_weight.reshape(1, -1, 1)
        if with_linear and self.with_linear:
            return self.forward_linear(so2_irreps)
        return so2_irreps
