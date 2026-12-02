"""Memory-bounded D4 pair sums for isolated-molecule force inference."""
import math

import torch
from torch.autograd.function import once_differentiable

from ..molecular_blocks import molecular_block_rows


def _matmul(left, right):
    dtype = torch.promote_types(left.dtype, right.dtype)
    # These contractions replace explicit elementwise FP32 products. Reduced
    # precision matmul would also change the coordination-dependent forces.
    if dtype == torch.float32 and torch.get_float32_matmul_precision() != "highest":
        return (left.double() @ right.double()).float()
    return left.to(dtype) @ right.to(dtype)


def _row_sum(layer, start, end, positions, atomic, features, parameters):
    diff = positions[start:end, None] - positions[None, :] + 1e-15
    distance = torch.linalg.vector_norm(diff, dim=-1) / layer.Bohr_in_R
    if features is None:
        rcov, en = atomic.unbind(1)
        kernel = layer._coordination(distance, rcov[start:end, None], rcov, en[start:end, None], en)
    else:
        radii = math.sqrt(3) * atomic[start:end, None] * atomic
        kernel = layer._damping(distance, radii, parameters)
    # Drop self pairs before reducing over senders. The original distance
    # convention is directed, so both endpoints participate in the VJP.
    kernel[:, start:end].diagonal().zero_()
    return kernel.sum(1) if features is None else _matmul(kernel, features)


class _D4Rows(torch.autograd.Function):
    """Save atomic inputs and replay one block at a time for its first derivatives."""

    @staticmethod
    def forward(ctx, layer, rows, positions, atomic, features, parameters):
        ctx.layer = layer
        ctx.rows = rows
        ctx.save_for_backward(positions, atomic, features, parameters)
        n = len(positions)
        blocks = [_row_sum(layer, i, min(i + rows, n), positions, atomic, features, parameters)
                  for i in range(0, n, rows)]
        return torch.cat(blocks)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        tensors = [t.detach().requires_grad_(need) if t is not None else None
                   for t, need in zip(ctx.saved_tensors, ctx.needs_input_grad[2:])]
        active = [t for t in tensors if t is not None and t.requires_grad]
        gradients = [torch.zeros_like(t) for t in active]
        n = len(tensors[0])
        with torch.enable_grad():
            for start in range(0, n, ctx.rows):
                end = min(start + ctx.rows, n)
                values = _row_sum(ctx.layer, start, end, *tensors)
                partials = torch.autograd.grad(values, active, grad_output[start:end])
                for gradient, partial in zip(gradients, partials):
                    gradient.add_(partial)
        gradients = iter(gradients)
        return (None, None, *(next(gradients) if t is not None and t.requires_grad else None
                              for t in tensors))


def molecular_d4_energy(layer, positions, numbers, charges, parameters):
    """Contract C6 reference states per element, then apply the damped pair kernel.

    Each atom has reference weights z_i in the slots belonging to its element,
    zeros elsewhere. Thus C6_ij = (z_i @ refc6) @ z_j.T even for a rounded,
    checkpoint-specific table. All members share the same radial pair kernel.
    """
    if len(numbers) <= 1:
        # No pair terms for an isolated atom. Keep charge and coordinate
        # derivatives connected to the zero dispersion energy.
        q = charges[:, 0] if charges.ndim == 2 and charges.size(1) == 1 else charges
        return q * 0 + positions.sum() * 0
    # Includes the temporaries for the block-local derivative of finite-cutoff
    # damping as well as the three components of each directed displacement.
    rows = molecular_block_rows(positions, bytes_per_pair=32 * positions.element_size())
    atomic_cn = torch.stack((layer.rcov[numbers], layer.en[numbers]), dim=1)
    cn = _D4Rows.apply(layer, rows, positions, atomic_cn, None, None)
    weights = layer._coordination_weights(numbers, cn)
    member_charges = charges.reshape(len(numbers), -1)
    zeta = torch.stack([layer._charge_weights(numbers, q, weights) for q in member_charges.unbind(1)], dim=1)

    species = torch.unique(numbers)
    ntypes = len(species)
    width = ntypes * zeta.size(-1)
    table = layer.refc6[species[:, None], species].transpose(1, 2).reshape(width, width)
    same_element = numbers[:, None] == species
    basis = (zeta[:, :, None, :] * same_element[:, None, :, None]).reshape(len(numbers), -1, width)
    projected = _matmul(basis, table)

    potential = _D4Rows.apply(layer, rows, positions, layer.sqrt_r4r2[numbers],
                              basis.flatten(1), torch.stack(parameters))
    energy = -(projected * potential.reshape_as(projected)).sum(-1) * layer.Hartree_in_E / 2
    return energy[:, 0] if member_charges.size(1) == 1 else energy
