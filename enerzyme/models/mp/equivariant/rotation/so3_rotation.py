"""Wigner-D rotations for spherical harmonic embeddings.

Uses the shared e3nn / Jd backend in :mod:`enerzyme.models.mp.equivariant.rotation.wigner_jd`.
Adapted from fairchem v1 eSCN / e3nn 0.4.0 (MIT license).

For quaternion edge frames (DPA4 / EMFA), see
:mod:`enerzyme.models.mp.equivariant.rotation.wigner_quaternion`.
"""

from __future__ import annotations

import torch

from ..so2.coefficient_mapping import CoefficientMapping
from .wigner_jd import (
    max_wigner_lmax,
    wigner_D,
    wigner_from_rotation_matrix,
    z_rot_mat,
)


class DegreeRotation:
    """Apply a degree-major rotation to embeddings with per-layer order cutoffs."""

    def __init__(self, matrices, lmax, apply_rotate_inv_rescale=False, mapping=None):
        self.wigner, self.wigner_inv = matrices
        self.device = self.wigner.device
        self.dtype = self.wigner.dtype
        self.apply_rotate_inv_rescale = apply_rotate_inv_rescale
        self.lmax = lmax
        self.mapping = mapping if mapping is not None else CoefficientMapping([lmax], [lmax], self.device)

    def set_lmax(self, lmax: int) -> None:
        self.lmax = lmax
        self.mapping = CoefficientMapping([self.lmax], [self.lmax], self.device)

    def _can_select(self, matrix, index, axis):
        # Native coefficient masks come from masked_select(arange(...)).
        # They are public and mutable. Check the short list only on eager CPU
        # to preserve advanced indexing for negative or repeated entries.
        if (torch.compiler.is_compiling() or torch.jit.is_tracing()
                or type(self.mapping) is not CoefficientMapping
                or type(matrix) is not torch.Tensor or matrix.device.type != "cpu"
                or matrix.ndim != 3 or matrix.layout != torch.strided
                or matrix.dtype not in (torch.float32, torch.float64)
                or type(index) is not torch.Tensor or index.device != matrix.device
                or index.ndim != 1 or index.dtype != torch.long or index.layout != torch.strided
                or index.numel() > matrix.size(axis)
                or torch._C._are_functorch_transforms_active()):
            return False
        rows = index.tolist()
        return not rows or (
            0 <= rows[0] and rows[-1] < matrix.size(axis) and all(a < b for a, b in zip(rows, rows[1:]))
        )

    def matrix(self, out_lmax: int, out_mmax: int) -> torch.Tensor:
        if out_lmax == out_mmax == self.lmax:
            return self.wigner
        out_mask = self.mapping.coefficient_idx(out_lmax, out_mmax)
        if self._can_select(self.wigner, out_mask, 1) and self.wigner.is_contiguous():
            return self.wigner.index_select(1, out_mask)
        return self.wigner[:, out_mask, :]

    def inverse_matrix(self, in_lmax: int, in_mmax: int) -> torch.Tensor:
        """Return the inverse with the same truncation scale used by rotate_inv."""
        if in_lmax == in_mmax == self.lmax:
            return self.wigner_inv
        in_mask = self.mapping.coefficient_idx(in_lmax, in_mmax)
        inverse = self.wigner_inv
        # Select rows or matrix columns on a dense view. The inverse can
        # already be the transpose of the forward matrix (edge_rotation).
        select = self._can_select(inverse, in_mask, 2)
        if select and inverse.is_contiguous():
            wigner_inv = inverse.flatten(0, 1).index_select(1, in_mask).unflatten(0, inverse.shape[:2])
        elif select and inverse.transpose(1, 2).is_contiguous():
            selected = inverse.transpose(1, 2).index_select(1, in_mask)
            wigner_inv = selected.transpose(1, 2).clone(memory_format=torch.contiguous_format)
        else:
            wigner_inv = inverse[:, :, in_mask]
        if self.apply_rotate_inv_rescale and in_mmax < in_lmax:
            wigner_inv = wigner_inv * self.mapping.get_rotate_inv_rescale(
                in_lmax, in_mmax
            )
        return wigner_inv

    def rotate(self, embedding: torch.Tensor, out_lmax: int, out_mmax: int) -> torch.Tensor:
        return torch.bmm(self.matrix(out_lmax, out_mmax), embedding)

    def rotate_inv(self, embedding: torch.Tensor, in_lmax: int, in_mmax: int) -> torch.Tensor:
        return torch.bmm(self.inverse_matrix(in_lmax, in_mmax), embedding)


class SO3_Rotation(DegreeRotation):
    """Degree-major Wigner-D from explicit per-edge rotation matrices."""

    def __init__(self, rot_mat3x3, lmax, apply_rotate_inv_rescale=False):
        wigner = self.RotationToWignerDMatrix(rot_mat3x3, 0, lmax)
        super().__init__((wigner, wigner.transpose(1, 2).contiguous()), lmax, apply_rotate_inv_rescale)

    def RotationToWignerDMatrix(
        self, edge_rot_mat: torch.Tensor, start_lmax: int, end_lmax: int
    ) -> torch.Tensor:
        return wigner_from_rotation_matrix(
            edge_rot_mat, end_lmax=end_lmax, start_lmax=start_lmax
        )

    def wigner_D(self, lval: int, alpha, beta, gamma) -> torch.Tensor:
        return wigner_D(lval, alpha, beta, gamma)

    def _z_rot_mat(self, angle: torch.Tensor, lv: int) -> torch.Tensor:
        return z_rot_mat(angle, lv)


def init_edge_rot_mat(edge_distance_vec: torch.Tensor) -> torch.Tensor:
    """Build a deterministic orthonormal edge frame from displacement vectors.

    Unlike the original fairchem eSCN random completion, this uses a stable
    axis choice so rotations of the system transform the frame consistently.
    The returned matrix stays in the autograd graph so default EnergyReduce+Force
    stacks obtain the angular contribution to Fa = -dE/dRa (fairchem v1 detached
    the frame for its direct ForceBlock path).
    """
    edge_vec_0 = edge_distance_vec
    edge_vec_0_distance = torch.linalg.norm(edge_vec_0, dim=1).clamp(min=1e-8)
    norm_x = edge_vec_0 / edge_vec_0_distance.view(-1, 1)

    # Deterministic helper axis: pick the Cartesian axis least aligned with norm_x
    abs_x = torch.abs(norm_x)
    min_axis = torch.argmin(abs_x, dim=1)
    helper = torch.zeros_like(norm_x)
    helper.scatter_(1, min_axis.unsqueeze(1), 1.0)

    norm_z = torch.cross(norm_x, helper, dim=1)
    norm_z = norm_z / torch.linalg.norm(norm_z, dim=1, keepdim=True).clamp(min=1e-8)
    norm_y = torch.cross(norm_x, norm_z, dim=1)
    norm_y = norm_y / torch.linalg.norm(norm_y, dim=1, keepdim=True).clamp(min=1e-8)

    norm_x = norm_x.view(-1, 3, 1)
    norm_y = -norm_y.view(-1, 3, 1)
    norm_z = norm_z.view(-1, 3, 1)

    edge_rot_mat_inv = torch.cat([norm_z, norm_x, norm_y], dim=2)
    edge_rot_mat = torch.transpose(edge_rot_mat_inv, 1, 2)
    return edge_rot_mat


__all__ = [
    "SO3_Rotation",
    "init_edge_rot_mat",
    "max_wigner_lmax",
]
