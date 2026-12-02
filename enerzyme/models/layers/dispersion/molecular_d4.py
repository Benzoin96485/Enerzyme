"""Memory-bounded D4 pair sums for isolated-molecule force inference."""
import math

import torch
from torch.autograd.function import once_differentiable

from ...mp.nn.md_kernels import md_cuda_enabled
from ..molecular_blocks import molecular_block_rows
from .molecular_cuda import fused_bj, fused_d4_cn


def _matmul(left, right):
    dtype = torch.promote_types(left.dtype, right.dtype)
    # These contractions replace explicit elementwise FP32 products. Reduced
    # precision matmul would also change the coordination-dependent forces.
    if dtype == torch.float32 and torch.get_float32_matmul_precision() != "highest":
        return (left.double() @ right.double()).float()
    return left.to(dtype) @ right.to(dtype)


def _row_sum(layer, start, end, positions, atomic, features, parameters, fused=False):
    diff = positions[start:end, None] - positions[None, :] + 1e-15
    distance = torch.linalg.vector_norm(diff, dim=-1) / layer.Bohr_in_R
    if features is None:
        rcov, en = atomic.unbind(1)
        species_data = (rcov[start:end, None], rcov, en[start:end, None], en)
        kernel = fused_d4_cn(layer, distance, *species_data, derivative=False) if fused else None
        if kernel is None:
            kernel = layer._coordination(distance, *species_data)
    else:
        radii = math.sqrt(3) * atomic[start:end, None] * atomic
        kernel = None
        if fused:
            a1, a2, s6, s8 = parameters
            kernel = fused_bj(distance, radii, (s6, s8, a1, a2), d3=False, derivative=False)
        if kernel is None:
            kernel = layer._damping(distance, radii, parameters)
    # Drop self pairs before reducing over senders. The original distance
    # convention is directed, so both endpoints participate in the VJP.
    kernel[:, start:end].diagonal().zero_()
    return kernel.sum(1) if features is None else _matmul(kernel, features)


def _coordination_slope(layer, distance, atomic, start, end, fused):
    """Derivative of the directed coordination weight with respect to r (Bohr)."""
    rcov, en = atomic.unbind(1)
    if fused:
        slope = fused_d4_cn(layer, distance, rcov[start:end, None], rcov, en[start:end, None], en, derivative=True)
        if slope is not None:
            return slope
    radius = layer.k2 * (rcov[start:end, None] + rcov)
    den = (en[start:end, None] - en).abs_().add_(layer.k5).square_()
    den.div_(-layer.k6).exp_().mul_(layer.k4)
    x = (distance - radius).div_(radius).mul_(-layer.kn)
    slope = x.square().neg_().exp_().mul_(den).div_(radius).mul_(-layer.kn / math.sqrt(math.pi))
    if layer.cutoff is not None:
        # smooth_transition is fm/(fp+fm). Compute both normalized weights:
        # 1 - switch would round to zero near the start of the switch in FP32.
        width = layer.cutoff - layer.cuton
        u = (distance - layer.cuton) / width
        inside = (u > 0) & (u < 1)
        interior = torch.where(inside, u, 0.5)
        a, b = interior.reciprocal(), (1 - interior).reciprocal()
        fp, fm = (-a).exp(), (-b).exp()
        norm = fp + fm
        switch = torch.where(inside, fm / norm, (u <= 0).to(u.dtype))
        # At the endpoints the switch is flat. Mask before multiplication
        # since reciprocal powers can overflow where the exponential is zero.
        rate = torch.where(inside & (fp > 0) & (fm > 0), a.square() + b.square(), 0)
        ds = -(fp / norm) * switch * rate / width
        slope.mul_(switch).add_(0.5 * den * (1 + x.erf()) * ds)
    return slope


def _bj_kernel_slope(layer, distance, radii, parameters, fused):
    """Return the BJ weight and its radial derivative divided by r (Bohr)."""
    a1, a2, s6, s8 = parameters
    if fused:
        result = fused_bj(distance, radii, (s6, s8, a1, a2), d3=False, derivative=True)
        if result is not None:
            return result
    r0 = a1 * radii + a2
    r4 = distance.square().square_()
    r6 = distance.square().mul_(r4)
    inv6 = r0.pow(6).add_(r6).reciprocal_()
    inv8 = r0.pow(8).addcmul_(r4, r4).reciprocal_()
    w8 = radii.square_().mul_(s8)
    kernel = inv6.mul(s6).addcmul_(w8, inv8)
    slope = r4.mul_(inv6.square_()).mul_(-6 * s6)
    slope.add_(r6.mul_(inv8.square_()).mul_(w8).mul_(-8))
    if layer.cutoff is not None:
        cut = layer.cutoff
        c6 = r0.pow(6).add_(cut ** 6).reciprocal_()
        c8 = r0.pow(8).add_(cut ** 8).reciprocal_()
        kernel.sub_(s6 * c6).sub_(w8 * c8)
        tilt = c6.square_().mul_(6 * cut ** 5 * s6)
        tilt.add_(c8.square_().mul_(w8).mul_(8 * cut ** 7))
        kernel.addcmul_(distance - cut, tilt)
        # vector_norm's derivative is zero when its argument has zero norm.
        slope.add_(tilt / torch.where(distance == 0, 1, distance))
        outside = distance >= cut
        kernel.masked_fill_(outside, 0)
        slope.masked_fill_(outside, 0)
    return kernel, slope


def _accumulate_radial_block(layer, start, end, positions, atomic, features, parameters,
                             upstream, grad_r, grad_features, fused):
    diff = (positions[start:end, None] - positions[None, :]).add_(1e-15)
    dist = torch.linalg.vector_norm(diff, dim=-1).div_(layer.Bohr_in_R)
    if features is None:
        slope = _coordination_slope(layer, dist, atomic, start, end, fused)
        factor = slope.div_(torch.where(dist == 0, 1, dist)).mul_(upstream[:, None])
    else:
        radii = math.sqrt(3) * atomic[start:end, None] * atomic
        kernel, slope_over_r = _bj_kernel_slope(layer, dist, radii, parameters, fused)
        if grad_features is not None:
            kernel[:, start:end].diagonal().zero_()
            grad_features.add_(_matmul(kernel.T, upstream))
        if grad_r is None:
            return
        factor = _matmul(upstream, features.T).mul_(slope_over_r)
    factor[:, start:end].diagonal().zero_()
    # Both the input coordinates and the displacement vector use model
    # length units. The slope divided by r was computed in Bohr.
    displacement = diff.to(torch.promote_types(diff.dtype, factor.dtype))
    directed = displacement.mul_(factor.div_(layer.Bohr_in_R ** 2).unsqueeze(-1))
    grad_r[start:end].add_(directed.sum(1))
    grad_r.sub_(directed.sum(0))


def _radial_backward(ctx, grad_output):
    layer = ctx.layer
    positions, atomic, features, parameters = ctx.saved_tensors
    grad_r = torch.zeros_like(positions) if ctx.needs_input_grad[2] else None
    grad_features = torch.zeros_like(features) if ctx.needs_input_grad[4] else None
    for start in range(0, len(positions), ctx.rows):
        end = min(start + ctx.rows, len(positions))
        _accumulate_radial_block(layer, start, end, positions, atomic, features, parameters,
                                 grad_output[start:end], grad_r, grad_features, ctx.fused)
    return None, None, grad_r, None, grad_features, None


class _D4Rows(torch.autograd.Function):
    """Save atomic inputs and reconstruct the radial derivatives tile by tile."""

    @staticmethod
    def forward(ctx, layer, rows, positions, atomic, features, parameters):
        ctx.layer = layer
        ctx.rows = rows
        # Preserve the original type promotion and parameter gradients for fitted
        # coefficients or mixed-dtype tables. The force kernel uses a single dtype.
        ctx.analytic = (positions.dtype in (torch.float32, torch.float64)
                        and all(t is None or t.dtype == positions.dtype for t in (atomic, features, parameters))
                        and not atomic.requires_grad and (parameters is None or not parameters.requires_grad))
        # Autograd can run the backward on a different thread from the ASE call.
        ctx.fused = ctx.analytic and layer.cutoff is None and md_cuda_enabled(positions)
        ctx.save_for_backward(positions, atomic, features, parameters)
        n = len(positions)
        blocks = [_row_sum(layer, i, min(i + rows, n), positions, atomic, features, parameters, ctx.fused)
                  for i in range(0, n, rows)]
        return torch.cat(blocks)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        # The ASE fast path differentiates coordinates and charge features.
        # Use the original block formula when users also differentiate a table
        # or radial parameter, including nonstandard/trainable element tables.
        if ctx.analytic:
            return _radial_backward(ctx, grad_output)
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
