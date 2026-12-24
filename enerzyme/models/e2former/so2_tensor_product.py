# Adapted from IQuestLab/UBio-MolFM (MIT)
# https://github.com/IQuestLab/UBio-MolFM
"""EAAS / SO(2) first-order tensor product for E2Former-V2.

Implements align → sparse CG re-index (P) → inverse align for
``h ⊗ R(r)`` with geometric degree ``ℓ_f = 1`` (Huang et al., 2026).
"""

from __future__ import annotations

import e3nn
import torch
from e3nn import o3

from ..mp.equivariant.rotation.axial import finish_axial_product
from ..mp.equivariant.so2.paths import (
    Instruction as Instruction,
    SO2_TP_givenl2 as SO2_TP_givenl2,
    drop_duplicates_random as drop_duplicates_random,
    wigner_3j_wonorm as wigner_3j_wonorm,
)


class E2TensorProductSO2_FirstOrder(torch.nn.Module):
    """First-order equivariant value path via EAAS (SO2 TP + on-the-fly Wigner)."""

    def __init__(
        self,
        irreps_in,
        irreps_out,
        head,
        order=1,
        **kwargs,
    ):
        super().__init__()
        self.irreps_in = irreps_in
        self.irreps_out = irreps_out
        self.order = order
        self.in_c = o3.Irreps(self.irreps_in)[0][0]
        self.out_c = o3.Irreps(self.irreps_out)[0][0]
        self.lmax = e3nn.o3.Irreps(irreps_in)[-1][1][0]
        self.head = head
        self.so2_tp = SO2_TP_givenl2(
            l1_list=range(self.lmax + 1),
            l2=1,
            l3_legal=range(self.lmax + 1),
            in_c=self.in_c,
            out_c=self.out_c,
            drop_path=False,
            with_linear=True,
        )

    def forward(
        self,
        pos,
        exp_pos,
        h,
        exp_h,
        alpha_ij_divr,
        triton_kernel=None,
        f_sparse_idx_expnode=None,
        batched_data=None,
    ):
        if batched_data is None:
            batched_data = {}
        f_n1 = pos.shape[0]
        f_n2 = exp_pos.shape[0]

        def product(positions, value, rotation, inverse):
            expanded = self.so2_tp(torch.bmm(rotation, value), with_linear=False)
            return finish_axial_product(positions, value, expanded, inverse,
                                        self.so2_tp.selected_idx, self.so2_tp.CG_weight)

        h_e2_b = product(exp_pos, exp_h, batched_data["wigner_exp"], batched_data["wigner_inv_exp"])

        dim_b = h_e2_b.shape[1]
        merged_ab = torch.cat([h_e2_b, exp_h], dim=1).reshape(f_n2, -1, self.head)

        if triton_kernel is not None:
            merged_ab = triton_kernel(value=merged_ab, alpha=alpha_ij_divr)
            merged_ab = merged_ab.reshape(f_n1, -1, self.in_c)
            h_e2_b, h_e2_a = merged_ab[:, :dim_b], merged_ab[:, dim_b:]
        else:
            idx = (
                f_sparse_idx_expnode if f_sparse_idx_expnode is not None else batched_data["f_sparse_idx_expnode"]
            )
            merged_ab = merged_ab[idx] * alpha_ij_divr.unsqueeze(dim=2)
            merged_ab = torch.sum(merged_ab, dim=1)
            merged_ab = merged_ab.reshape(f_n1, -1, self.in_c)
            h_e2_b, h_e2_a = merged_ab[:, :dim_b], merged_ab[:, dim_b:]

        h_e2_a = product(pos, h_e2_a, batched_data["wigner"], batched_data["wigner_inv"])
        return self.so2_tp.forward_linear(h_e2_a - h_e2_b)
