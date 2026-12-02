"""Blocked Coulomb tail for isolated molecules during force inference."""
import torch
from torch.autograd.function import once_differentiable

from .molecular_blocks import molecular_block_rows


def _apply_kernel(kernel, charges):
    # In FP32 the CUDA matmul policy can allow TF32. Direct reductions keep
    # full precision without changing the caller's process-wide policy.
    if charges.dtype == torch.float32 and torch.get_float32_matmul_precision() != "highest":
        return torch.stack([(kernel * q).sum(1) for q in charges.unbind(1)], dim=1)
    return kernel @ charges


def _channel_products(left, right):
    if left.dtype == torch.float32 and torch.get_float32_matmul_precision() != "highest":
        result = left.new_zeros((len(left), len(right)))
        for a, b in zip(left.unbind(1), right.unbind(1)):
            result.addcmul_(a[:, None], b[None, :])
        return result
    return left @ right.T


class MolecularCoulombTail(torch.autograd.Function):
    """Sum Q_j / r_ij outside the shielding radius, recomputing blocks for forces.

    The explicit short-range list handles the shielded pairs. Separating the
    two supports avoids cancellation between large 1/r terms for close atoms.
    Only coordinates and charges are saved between forward and backward.
    """

    @staticmethod
    def _block(positions, start, end, radius):
        # Match DistanceLayer's directed pairwise-distance epsilon.
        diff = positions[start:end, None] - positions[None, :] + 1e-15
        dist = torch.linalg.vector_norm(diff, dim=-1)
        inverse = dist.clamp_min(radius).reciprocal_().masked_fill_(dist < radius, 0)
        inverse[:, start:end].diagonal().zero_()
        return inverse, diff

    @staticmethod
    def forward(ctx, positions, charges, radius):
        q = charges.reshape(len(positions), -1).to(torch.promote_types(charges.dtype, positions.dtype))
        result = torch.empty_like(q)
        rows = molecular_block_rows(positions)
        for start in range(0, len(q), rows):
            end = min(start + rows, len(q))
            inverse, _ = MolecularCoulombTail._block(positions, start, end, radius)
            result[start:end] = _apply_kernel(inverse.to(q.dtype), q)
        ctx.save_for_backward(positions, charges)
        ctx.radius = radius
        return result.reshape_as(charges)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        positions, charges = ctx.saved_tensors
        q = charges.reshape(len(positions), -1).to(torch.promote_types(charges.dtype, positions.dtype))
        g = grad_output.reshape_as(q)
        grad_r = torch.zeros_like(positions) if ctx.needs_input_grad[0] else None
        grad_q = torch.zeros_like(q) if ctx.needs_input_grad[1] else None
        # Other layers may hold activations by the time the force pass starts.
        rows = molecular_block_rows(positions)
        for start in range(0, len(q), rows):
            end = min(start + rows, len(q))
            inverse, diff = MolecularCoulombTail._block(positions, start, end, ctx.radius)
            if grad_q is not None:
                grad_q += _apply_kernel(inverse.T.to(g.dtype), g[start:end])
            if grad_r is not None:
                # Both endpoints depend on positions, even for directed pair lists.
                factor = _channel_products(g[start:end], q).mul_(inverse.pow_(3))
                diff.mul_(factor.unsqueeze(-1))
                grad_r[start:end] -= diff.sum(1)
                grad_r += diff.sum(0)
        return grad_r, grad_q.reshape_as(charges) if grad_q is not None else None, None
