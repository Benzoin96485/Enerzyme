"""Direct and coordination-dependent forces for frozen molecular D3 reference data.

The BJ radial derivative acts on each directed pair. The two atomic reference
weight contractions carry the remaining derivative back through coordination.
"""
import torch

from ...mp.basis.envelope import polynomial_transition
from ...mp.nn.md_kernels import md_cuda_enabled
from ..geometry import radial_distance
from .molecular_cuda import fused_bj, fused_d3_cn


def _geometry(positions, start, stop, bohr):
    diff = positions[start:stop, None] - positions[None, :]
    distance = radial_distance(diff) / bohr
    distance[:, start:stop].diagonal().fill_(1)
    return diff, distance


def _zero_diagonal(x, start, stop):
    # Do not modify an operand retained by eager autograd for higher derivatives.
    if torch.is_grad_enabled():
        x = x.clone()
    x[:, start:stop].diagonal().zero_()
    return x


def _accumulate_radial(gradient, diff, distance, slope, start, stop, bohr):
    # Each directed contribution may carry a different upstream weight.
    denominator = bohr ** 2 * distance
    scale = slope / torch.where(distance > 0, denominator, 1)
    vector = diff * scale[..., None]
    gradient[start:stop] += vector.sum(1)
    gradient -= vector.sum(0)


class D3Coordination(torch.autograd.Function):
    @staticmethod
    def forward(ctx, positions, radii, rows, bohr, cutoff, k1):
        """Accumulate the D3 coordination number for each atom in row blocks."""
        ctx.save_for_backward(positions, radii)
        ctx.options = rows, bohr, cutoff, k1
        ctx.fused = cutoff is None and md_cuda_enabled(positions)
        result = positions.new_empty(len(positions))
        for start in range(0, len(positions), rows):
            stop = min(start + rows, len(positions))
            _, r = _geometry(positions, start, stop, bohr)
            ri = radii[start:stop, None]
            count = fused_d3_cn(r, ri, radii, k1, derivative=False) if ctx.fused else None
            if count is None:
                rr = (ri + radii) / r
                count = 1 / (1 + (-k1 * (rr - 1)).exp())
            if cutoff is not None:
                count = count * polynomial_transition(r, cutoff, cutoff - 1)
            count[:, start:stop].diagonal().zero_()
            result[start:stop] = count.sum(1)
        return result

    @staticmethod
    def backward(ctx, grad_cn):
        positions, radii = ctx.saved_tensors
        rows, bohr, cutoff, k1 = ctx.options
        gradient = torch.zeros_like(positions)
        for start in range(0, len(positions), rows):
            stop = min(start + rows, len(positions))
            diff, r = _geometry(positions, start, stop, bohr)
            ri = radii[start:stop, None]
            slope = fused_d3_cn(r, ri, radii, k1, derivative=True) if ctx.fused else None
            if slope is None:
                rr = (ri + radii) / r
                expo = (-k1 * (rr - 1)).exp()
                count = (1 + expo).reciprocal()
                slope = (-k1 * rr / r) * expo * count.square()
            if cutoff is not None:
                x = (r - (cutoff - 1)).clamp(0, 1)
                # d(1 - 10 x^3 + 15 x^4 - 6 x^5)/dr at a unit-width switch.
                slope = slope * polynomial_transition(r, cutoff, cutoff - 1) - count * (30 * (x * (1 - x)).square())
            slope = _zero_diagonal(slope * grad_cn[start:stop, None], start, stop)
            _accumulate_radial(gradient, diff, r, slope, start, stop, bohr)
        return gradient, None, None, None, None, None


def _bj_kernel(distance, rab2, cutoff, params, *, fused, derivative=False):
    """BJ damping and optionally its first derivative with respect to distance."""
    if fused:
        result = fused_bj(distance, rab2, params, d3=True, derivative=derivative)
        if result is not None:
            if derivative:
                kernel, slope_over_r = result
                return kernel, slope_over_r * distance
            return result
    s6, s8, a1, a2 = params
    t2 = (a1 * torch.sqrt(rab2 + 1e-10) + a2).square()
    t6 = t2.pow(3)
    t8 = t6 * t2
    r2 = distance.square()
    r6 = r2.pow(3)
    r8 = r6 * r2
    u6 = (r6 + t6).reciprocal()
    u8 = (r8 + t8).reciprocal()
    if derivative:
        # Powers r^5 and r^7 avoid a division by a possibly zero distance.
        r5 = r2.square() * distance
        du6 = -6 * r5 * u6.square()
        du8 = -8 * r5 * r2 * u8.square()
    if cutoff is not None:
        v6 = (cutoff**6 + t6).reciprocal()
        v8 = (cutoff**8 + t8).reciprocal()
        shift6 = 6 * cutoff**5 * v6.square()
        shift8 = 8 * cutoff**7 * v8.square()
        u6 = torch.where(distance < cutoff, u6 - v6 + shift6 * (distance - cutoff), 0)
        u8 = torch.where(distance < cutoff, u8 - v8 + shift8 * (distance - cutoff), 0)
        if derivative:
            du6 = torch.where(distance < cutoff, du6 + shift6, 0)
            du8 = torch.where(distance < cutoff, du8 + shift8, 0)
    kernel = -0.5 * (s6 * u6 + s8 * rab2 * u8)
    if derivative:
        return kernel, -0.5 * (s6 * du6 + s8 * rab2 * du8)
    return kernel


class D3Potential(torch.autograd.Function):
    """Apply the BJ radial matrix to all atomic interpolation channels together.

    Upstream atomic weights remain in grad_output. Its matrix product with
    sender features supplies the coefficient of each directed radial derivative.
    """
    @staticmethod
    def forward(ctx, positions, features, r2r4, rows, bohr, cutoff, params):
        """Apply the damped dispersion kernel to the atomic features in row blocks."""
        ctx.save_for_backward(positions, features, r2r4)
        ctx.fused = cutoff is None and md_cuda_enabled(positions)
        ctx.options = rows, bohr, cutoff, params
        result = torch.empty_like(features)
        with torch.autocast(device_type=positions.device.type, enabled=False):
            for start in range(0, len(positions), rows):
                stop = min(start + rows, len(positions))
                _, r = _geometry(positions, start, stop, bohr)
                rab2 = 3 * r2r4[start:stop, None] * r2r4
                kernel = _bj_kernel(r, rab2, cutoff, params, fused=ctx.fused)
                kernel[:, start:stop].diagonal().zero_()
                result[start:stop] = kernel @ features
        return result

    @staticmethod
    def backward(ctx, grad_output):
        positions, features, r2r4 = ctx.saved_tensors
        rows, bohr, cutoff, params = ctx.options
        gradient = torch.zeros_like(positions)
        grad_features = torch.zeros_like(features)
        with torch.autocast(device_type=positions.device.type, enabled=False):
            for start in range(0, len(positions), rows):
                stop = min(start + rows, len(positions))
                diff, r = _geometry(positions, start, stop, bohr)
                rab2 = 3 * r2r4[start:stop, None] * r2r4
                kernel, derivative = _bj_kernel(r, rab2, cutoff, params, fused=ctx.fused, derivative=True)
                upstream = grad_output[start:stop]
                grad_features += _zero_diagonal(kernel, start, stop).T @ upstream
                slope = _zero_diagonal(derivative * (upstream @ features.T), start, stop)
                _accumulate_radial(gradient, diff, r, slope, start, stop, bohr)
        return gradient, grad_features, None, None, None, None, None
