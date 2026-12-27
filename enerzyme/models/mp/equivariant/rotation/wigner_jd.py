"""Shared e3nn / Jd Wigner-D backend for edge-frame SO(3) rotations.

Canonical packed layout is e3nn degree-major with ``m = -l..+l``
(index ``l^2 + l + m``). Consumers adapt this tensor:

* :class:`~enerzyme.models.mp.equivariant.rotation.so3_rotation.SO3_Rotation` — row/col masks + optional rescale
* :class:`~enerzyme.models.mp.equivariant.rotation.fused.SO3RotationFused` — m-primary fuse
* :class:`~enerzyme.models.mp.equivariant.rotation.wigner_quaternion.WignerDCalculator` — quaternion frames → R → packed W

Adapted from fairchem v1 eSCN / e3nn 0.4.0 (MIT).
"""

from __future__ import annotations

import os
from typing import Tuple

import torch
from e3nn import o3

from ...nn.md_kernels import staged_tables

# Borrowed from e3nn @ 0.4.0:
# https://github.com/e3nn/e3nn/blob/0.4.0/e3nn/o3/_wigner.py#L10
_Jd = torch.load(
    os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "Jd.pt"),
    map_location="cpu",
    weights_only=False,
)


def _matrix(lval, angle):
    tables = None if torch.compiler.is_compiling() or not angle.is_cuda else staged_tables()
    if tables is None:
        return _Jd[lval].to(angle)
    key = (lval, angle.device, angle.dtype)
    if key not in tables:
        tables[key] = _Jd[lval].to(angle)
    return tables[key]


def max_wigner_lmax() -> int:
    """Largest spherical degree supported by the packaged ``Jd.pt`` tables."""
    return int(len(_Jd) - 1)


def _check_lmax(lval: int) -> None:
    if not 0 <= int(lval) <= max_wigner_lmax():
        raise NotImplementedError(
            f"wigner D maximum l implemented is {max_wigner_lmax()}, got l={lval}"
        )


def z_rot_mat(angle: torch.Tensor, lval: int) -> torch.Tensor:
    """Z-axis rotation matrix of size ``(2l+1, 2l+1)`` batched over ``angle``."""
    shape, device, dtype = angle.shape, angle.device, angle.dtype
    M = angle.new_zeros((*shape, 2 * lval + 1, 2 * lval + 1))
    inds = torch.arange(0, 2 * lval + 1, 1, device=device)
    reversed_inds = torch.arange(2 * lval, -1, -1, device=device)
    frequencies = torch.arange(lval, -lval - 1, -1, dtype=dtype, device=device)
    M[..., inds, reversed_inds] = torch.sin(frequencies * angle[..., None])
    M[..., inds, inds] = torch.cos(frequencies * angle[..., None])
    return M


def wigner_D(
    lval: int,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    gamma: torch.Tensor,
    *,
    input_swapped: torch.Tensor | None = None,
) -> torch.Tensor:
    """Single-degree Wigner-D block ``(N, 2l+1, 2l+1)`` from ZYZ Euler angles."""
    _check_lmax(lval)
    alpha, beta, gamma = torch.broadcast_tensors(alpha, beta, gamma)
    if input_swapped is None:
        return _wigner_block(lval, torch.stack((alpha, beta, gamma)))
    # D(R A) = D(A R^{-1})^T for the self-inverse chart change A.
    return _wigner_block(lval, torch.stack((-gamma, -beta, -alpha)), input_swapped).transpose(-2, -1)


def _wigner_block(lval, angles, swapped=None, factors=None):
    J = _matrix(lval, angles)
    # Each Euler factor uses the same frequencies and index sets. Keep the
    # three independent rows together through the trigonometry and scatters.
    if factors is None:
        factors = z_rot_mat(angles, lval)
    elif factors.shape[-1] != 2 * lval + 1:
        left = factors.shape[-1] // 2 - lval
        center = slice(left, left + 2 * lval + 1)
        factors = factors[..., center, center]
    Xa, Xb, Xc = factors.unbind(0)
    block = Xa @ J @ Xb @ J @ Xc
    if swapped is not None:
        # The chart change is A = -J_1, an involution. Its degree-l
        # representation includes the parity factor of inversion.
        restored = J @ block
        block = torch.where(swapped, -restored if lval % 2 else restored, block)
    return block


def rotation_matrix_to_euler(
    edge_rot_mat: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract ZYZ Euler angles from edge rotation matrices ``(E, 3, 3)``.

    Matches the eSCN / Equiformer recipe: project the local y-axis, then recover γ.
    """
    x = edge_rot_mat[:, :, 1]
    alpha, beta = o3.xyz_to_angles(x)
    # Only row zero of (Ry(alpha) Rx(beta))^T enters gamma.
    c, s = alpha.cos(), alpha.sin()
    gamma = torch.atan2(
        c * edge_rot_mat[:, 0, 2] - s * edge_rot_mat[:, 2, 2],
        c * edge_rot_mat[:, 0, 0] - s * edge_rot_mat[:, 2, 0],
    )
    return alpha, beta, gamma


def wigner_from_rotation_matrix(
    edge_rot_mat: torch.Tensor,
    end_lmax: int,
    start_lmax: int = 0,
) -> torch.Tensor:
    """Block-diagonal packed Wigner-D ``(E, D, D)`` with ``D = (end_lmax+1)^2 - start_lmax^2``.

    Layout is e3nn degree-major packed coefficients. Gradients through
    ``edge_rot_mat`` are preserved for EnergyReduce+Force stacks.
    """
    end_lmax = int(end_lmax)
    start_lmax = int(start_lmax)
    if start_lmax < 0 or end_lmax < start_lmax:
        raise ValueError(
            f"Invalid l range: start_lmax={start_lmax}, end_lmax={end_lmax}"
        )
    _check_lmax(end_lmax)

    # Euler angles lose a derivative at either y pole. Before evaluating any
    # angles, move those frames into a regular chart with A(x,y,z)=(y,x,-z).
    # D(R) = D(A) D(AR) restores the original frame with all derivatives.
    # Choosing a chart per edge needs neither a host read nor a dynamic slice.
    swapped = edge_rot_mat[:, 1:2, 1:2].abs() > 0.95
    x, y, z = edge_rot_mat.unbind(1)
    frame = torch.where(swapped, torch.stack((y, x, -z), dim=1), edge_rot_mat)
    angles = torch.stack(rotation_matrix_to_euler(frame))
    # Frequencies l..-l and both diagonals are the central block at degree L.
    factors = z_rot_mat(angles, end_lmax)
    size = (end_lmax + 1) ** 2 - start_lmax**2
    # Pad columns only. Concatenating rows avoids repeatedly materializing a
    # full [edges, size, size] matrix for each small degree block.
    rows = []
    offset = 0
    for lval in range(start_lmax, end_lmax + 1):
        if lval == 0 and end_lmax:
            block = edge_rot_mat.new_ones((len(frame), 1, 1))
        else:
            block = _wigner_block(lval, angles, swapped, factors)
        sz = block.shape[-1]
        rows.append(torch.nn.functional.pad(block, (offset, size - offset - sz)))
        offset += sz
    del factors  # Release the forward-only table before allocating the packed result.
    # As with the original addition into edge_rot_mat.new_zeros(), packed
    # output stays in the frame dtype even when autocast lowers matmuls.
    return torch.cat(rows, dim=1).to(edge_rot_mat.dtype)
