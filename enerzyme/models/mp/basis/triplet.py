"""Shared bond angles and zonal products for path and receiver triplets."""

import torch
from torch import Tensor

from .fourier_bessel import real_sph_harm_l0

_COS_EPS = 1e-7


def triplet_angles(
    vij: Tensor,
    idx_kj: Tensor,
    idx_ji: Tensor,
) -> Tensor:
    """Angle at atom ``j`` between directed messages ``k→j`` and ``j→i``.

    ``vij[e] = R[sender] - R[receiver]`` from :class:`DistanceLayer`.
    The paper / DimeNet++ convention (not the official pretrained TF bug)::

        vec_{j→i} = R_i - R_j = -vij[ji]
        vec_{j→k} = R_k - R_j =  vij[kj]
        α = atan2(|vec_ji × vec_jk|, vec_ji · vec_jk)
    """
    if idx_kj.numel() == 0:
        return vij.new_zeros(0)
    vec_ji = -vij[idx_ji]
    vec_jk = vij[idx_kj]
    cosine_like = (vec_ji * vec_jk).sum(dim=-1)
    sine_like = torch.linalg.cross(vec_ji, vec_jk, dim=-1).norm(dim=-1)
    return torch.atan2(sine_like, cosine_like)


def line_graph_cosine(vij: Tensor, src_edge: Tensor, dst_edge: Tensor) -> Tensor:
    """Cosine of the angle at the shared atom, in ``[-1, 1]``.

    ALIGNN stores ``r = R[destination] - R[source] = -vij`` and evaluates
    ``(-r_src) · r_dst``. That is ``-(vij_src · vij_dst)`` after normalizing.
    A bond and its reverse give cosine ``+1``.
    """
    if src_edge.numel() == 0:
        return vij.new_zeros(0)
    if src_edge.shape[0] != dst_edge.shape[0]:
        raise ValueError(
            "line-graph endpoints must have the same length, "
            f"got {src_edge.shape[0]} and {dst_edge.shape[0]}"
        )
    left = vij[src_edge]
    right = vij[dst_edge]
    dot = -(left * right).sum(dim=-1)
    denom = left.norm(dim=-1).clamp_min(1e-12) * right.norm(dim=-1).clamp_min(1e-12)
    return (dot / denom).clamp(-1.0, 1.0)


def bond_angle(vij: Tensor, idx_ij: Tensor, idx_ik: Tensor) -> Tensor:
    """Angle at the receiver between ``vij[ij]`` and ``vij[ik]``, in ``(0, π)``.

    Cosine is clamped away from ±1, the same tolerance matgl uses before
    ``acos``.
    """
    if idx_ij.numel() == 0:
        return vij.new_zeros(0)
    left = vij[idx_ij]
    right = vij[idx_ik]
    norm_left = left.norm(dim=-1).clamp(min=1e-12)
    norm_right = right.norm(dim=-1).clamp(min=1e-12)
    cosine = (left * right).sum(dim=-1) / (norm_left * norm_right)
    cosine = cosine.clamp(min=-1.0 + _COS_EPS, max=1.0 - _COS_EPS)
    return torch.acos(cosine)


def joint_zonal_basis(
    rbf: Tensor,
    angle: Tensor,
    idx_ik: Tensor,
    max_l: int,
    num_radial: int,
) -> Tensor:
    """``j_l(r_ik) Y_l^0(θ_jik)`` flattened to ``(T, max_l * num_radial)``.

    ``rbf`` is the bond expansion of every edge. The radial factor is taken
    from the other bond ``i→k``, which is the distance that multiplies the
    spherical harmonic in the M3GNet three-body term.
    """
    degree = int(max_l) * int(num_radial)
    if idx_ik.numel() == 0:
        return rbf.new_empty(0, degree)
    if rbf.shape[-1] != degree:
        raise ValueError(
            f"radial basis width {rbf.shape[-1]} != max_l * num_radial ({degree})"
        )
    if angle.shape[0] != idx_ik.shape[0]:
        raise ValueError(
            f"angle rows {angle.shape[0]} != triplet rows {idx_ik.shape[0]}"
        )
    radial = rbf.index_select(0, idx_ik).view(-1, max_l, num_radial)
    if angle.numel() == 0:
        return rbf.new_empty(0, degree)
    angular = torch.stack(
        [real_sph_harm_l0(ell, angle) for ell in range(max_l)],
        dim=-1,
    )
    return (radial * angular.unsqueeze(-1)).reshape(-1, degree)
