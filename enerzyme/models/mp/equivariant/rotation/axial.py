# Adapted from IQuestLab/UBio-MolFM (MIT)
# https://github.com/IQuestLab/UBio-MolFM
"""On-the-fly Wigner-D frames for E2Former-V2 SO2 / EAAS attention.

Uses the shared e3nn/Jd backend in :mod:`enerzyme.models.mp.equivariant.rotation.wigner_jd` together
with UBio-MolFM's Euler convention (z-align absolute positions). Do **not** mix
with eSCN ``init_edge_rot_mat`` frames unless a numerical parity test exists.
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import torch
from torch import Tensor

from .wigner_jd import wigner_D


def init_edge_rot_euler_angles(
    edge_distance_vec: Tensor,
    training: bool = True,
    ts: float = 1e-5,
) -> Tuple[Tensor, Tensor, Tensor]:
    """Euler angles taking a direction to the central (y) axis in the real basis.

    During training a random roll (gamma) is sampled; at eval gamma is zero for
    deterministic inference.
    """
    x, y, z = edge_distance_vec.unbind(-1)
    transverse = x.square() + z.square()
    pole = transverse == 0
    # Mask before sqrt and atan2 for finite higher derivatives at a pole.
    # atan2 retains the tilt derivative when normalized y rounds to +/-1.
    radius = transverse.masked_fill(pole, 1).sqrt().masked_fill(pole, 0)
    origin = pole & (y == 0)
    beta = torch.atan2(radius.masked_fill(origin, 1), y)
    alpha = torch.atan2(x.masked_fill(pole, 0), z.masked_fill(pole, 1))
    if ts:
        # Preserve the standalone helper's historical short-vector values.
        short = transverse + y.square() < ts * ts
        beta = torch.where(short, y.detach().clamp(-1, 1).acos(), beta)
        alpha = torch.where(short, alpha.detach(), alpha)

    if training:
        gamma = torch.rand_like(alpha) * 2 * torch.pi
    else:
        gamma = torch.zeros_like(alpha)

    # Intrinsic → extrinsic swap (UBio-MolFM / fairchem convention).
    return -gamma, -beta, -alpha


def eulers_to_wigner(
    eulers: Tuple[Tensor, Tensor, Tensor],
    start_lmax: int,
    end_lmax: int,
    l3_sequential: Optional[Sequence] = None,
    *,
    input_swapped: Tensor | None = None,
) -> Tuple[Tensor, Tensor]:
    """Block-diagonal Wigner-D and its transpose (inverse for real D).

    When ``l3_sequential`` is set (SO2 TP path multiplicity), ``wigner_inv`` is
    sized to the expanded SO2 feature layout rather than ``(L+1)^2``.
    """
    alpha, beta, gamma = eulers
    size = int((end_lmax + 1) ** 2) - int(start_lmax**2)
    wigner = torch.zeros(len(alpha), size, size, device=alpha.device, dtype=alpha.dtype)
    blocks = {}
    start = 0
    for lval in range(start_lmax, end_lmax + 1):
        block = wigner_D(lval, alpha, beta, gamma, input_swapped=input_swapped)
        blocks[lval] = block
        end = start + block.size()[1]
        wigner[:, start:end, start:end] = block
        start = end

    if l3_sequential is not None:
        s = sum((2 * tmp_l3 + 1) * tmp_l3_cnt for tmp_l3, tmp_l3_cnt in l3_sequential)
        start = 0
        wigner_inv = torch.zeros(len(alpha), s, s, device=alpha.device, dtype=alpha.dtype)
        for tmp_l3, tmp_l3_cnt in l3_sequential:
            # All paths of one degree use the same rotation. Reuse the
            # differentiable block, including across the forward and inverse.
            if tmp_l3 not in blocks:
                blocks[tmp_l3] = wigner_D(tmp_l3, alpha, beta, gamma, input_swapped=input_swapped)
            block = blocks[tmp_l3]
            for _ in range(tmp_l3_cnt):
                wigner_inv[:, start : start + tmp_l3 * 2 + 1, start : start + tmp_l3 * 2 + 1] = block
                start += tmp_l3 * 2 + 1
    else:
        wigner_inv = wigner
    return wigner, torch.transpose(wigner_inv, 1, 2).contiguous()


def _solid_direction(pos: Tensor):
    """Use p + e_y at the origin. The matching subtraction is in finish_axial_product."""
    origin = (pos == 0).all(dim=-1)
    x, y, z = pos.unbind(-1)
    return torch.stack((x, y + origin, z), dim=-1), origin


def finish_axial_product(pos, value, expanded, inverse, index, weight):
    """Apply the solid degree-one scale and inverse frame to sparse path values.

    For any input h the coupling T(p,h) is linear in p. At p=0 use
    T(p+e_y,h) - T(e_y,h), whose second term is exactly the original
    order-zero sparse map. Both terms retain their dependence on h.
    """
    direction, origin = _solid_direction(pos)
    length = torch.linalg.vector_norm(direction, dim=-1)[:, None, None]
    out = torch.bmm(inverse, expanded * length)
    reference = value[:, index] * weight.reshape(1, -1, 1)
    return torch.where(origin[:, None, None], out - reference.to(out.dtype), out)


def build_so2_wigner_frames(
    node_pos: Tensor,
    exp_node_pos: Tensor,
    lmax: int,
    l3_sequential: Optional[List] = None,
    training: bool = False,
    wigner_dtype: torch.dtype = torch.float64,
) -> dict:
    """Compute ``wigner`` / ``wigner_inv`` (and exp-side) for SO2 attention.

    Positions should already be COM-centered (see ``graph.center_positions_by_batch``).
    """
    out_dtype = node_pos.dtype

    def frames(pos):
        # Use the same two charts as wigner_from_rotation_matrix. For p
        # near either pole, align A p, then act on the inputs by D(A).
        # The residual roll cancels between the two sides of the SO(2) map.
        pos, origin = _solid_direction(pos.to(dtype=wigner_dtype))
        x, y, z = pos.unbind(-1)
        swapped = y.square() > 0.95**2 * pos.square().sum(-1)
        regular = torch.where(swapped[:, None], torch.stack((y, x, -z), -1), pos)
        roll, tilt, azimuth = init_edge_rot_euler_angles(regular, training=training, ts=0)
        # For the shifted origin, R_y(-pi/2) R_x(-pi/2) R_y(-pi/2) A
        # is the identity. Use the same gauge as the sparse reference.
        direct, inverse = eulers_to_wigner(
            (roll.masked_fill(origin, -torch.pi / 2), tilt, azimuth),
            0, lmax, l3_sequential, input_swapped=swapped[:, None, None],
        )
        return direct.to(dtype=out_dtype), inverse.to(dtype=out_dtype)

    wigner, wigner_inv = frames(node_pos)
    # Equal values need not have the same coordinate Jacobian.
    if exp_node_pos is node_pos:
        wigner_exp, wigner_inv_exp = wigner, wigner_inv
    else:
        wigner_exp, wigner_inv_exp = frames(exp_node_pos)

    return {
        "wigner": wigner,
        "wigner_inv": wigner_inv,
        "wigner_exp": wigner_exp,
        "wigner_inv_exp": wigner_inv_exp,
    }
