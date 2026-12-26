"""Blocked Coulomb tail for isolated molecules during force inference."""
import torch
from torch.autograd.function import once_differentiable

from ..mp.backend_precision import full_precision_matmul
from .geometry import radial_distance
from .molecular_blocks import molecular_block_rows


def _apply_kernel(kernel, charges):
    # In FP32 the CUDA matmul policy can allow TF32. Direct reductions keep
    # full precision without changing the caller's process-wide policy.
    if charges.dtype == torch.float32 and not full_precision_matmul():
        return torch.stack([(kernel * q).sum(1) for q in charges.unbind(1)], dim=1)
    return kernel @ charges


def _channel_products(left, right):
    if left.dtype == torch.float32 and not full_precision_matmul():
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
        diff = positions[start:end, None] - positions[None, :]
        dist = radial_distance(diff)
        inverse = dist.clamp_min(radius).reciprocal_().masked_fill_(dist < radius, 0)
        inverse[:, start:end].diagonal().zero_()
        return inverse, diff

    @staticmethod
    def forward(ctx, positions, charges, radius):
        """Compute the potential from charges outside the shielding radius."""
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


class MolecularChargePotential(torch.autograd.Function):
    """Apply a symmetric radial kernel to charge channels without storing all pairs.

    The diagonal and inter-molecular entries are zero. Both endpoints receive
    coordinate gradients even when upstream atomic-energy gradients differ.
    """

    @staticmethod
    def _geometry(positions, batch_seg, start, end, cutoff):
        delta = positions[start:end, None] - positions[None, :]
        distance = torch.linalg.vector_norm(delta, dim=-1)
        excluded = torch.zeros_like(distance, dtype=torch.bool)
        excluded[:, start:end].diagonal().fill_(True)
        if batch_seg is not None:
            excluded |= batch_seg[start:end, None] != batch_seg[None, :]
        if cutoff is not None:
            excluded |= distance >= cutoff
        return delta, distance, excluded

    @staticmethod
    def forward(ctx, positions, charges, batch_seg, radial_kernel, cutoff):
        """Apply the radial kernel to charges within each molecule."""
        result = torch.empty_like(charges)
        rows = molecular_block_rows(positions, bytes_per_pair=20 * positions.element_size())
        for start in range(0, len(positions), rows):
            end = min(start + rows, len(positions))
            _, distance, excluded = MolecularChargePotential._geometry(
                positions, batch_seg, start, end, cutoff
            )
            kernel = radial_kernel(distance).masked_fill_(excluded, 0)
            result[start:end] = _apply_kernel(kernel, charges)
        ctx.save_for_backward(positions, charges, batch_seg)
        ctx.radial_kernel = radial_kernel
        ctx.cutoff = cutoff
        return result

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        positions, charges, batch_seg = ctx.saved_tensors
        grad_r = torch.zeros_like(positions) if ctx.needs_input_grad[0] else None
        grad_q = torch.empty_like(charges) if ctx.needs_input_grad[1] else None
        rows = molecular_block_rows(positions, bytes_per_pair=20 * positions.element_size())
        for start in range(0, len(positions), rows):
            end = min(start + rows, len(positions))
            delta, distance, excluded = MolecularChargePotential._geometry(
                positions, batch_seg, start, end, ctx.cutoff
            )
            if grad_r is not None:
                # Differentiate the same damping and reaction-field functions as
                # the explicit list. Only this tile needs a radial autograd graph.
                with torch.enable_grad():
                    distance.requires_grad_(True)
                    kernel = ctx.radial_kernel(distance)
                    derivative, = torch.autograd.grad(kernel, distance, torch.ones_like(kernel))
                direction = derivative / distance.masked_fill(distance == 0, 1)
                factor = _channel_products(grad_output[start:end], charges)
                delta.mul_(factor.mul_(direction).masked_fill_(excluded, 0).unsqueeze(-1))
                grad_r[start:end] += delta.sum(1)
                grad_r -= delta.sum(0)
            else:
                kernel = ctx.radial_kernel(distance)
            if grad_q is not None:
                # K is symmetric, so dQ for this tile depends on all output rows.
                grad_q[start:end] = _apply_kernel(kernel.masked_fill(excluded, 0), grad_output)
        return grad_r, grad_q, None, None, None
