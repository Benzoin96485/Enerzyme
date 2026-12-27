"""Far Coulomb kernel for induced charges and its periodic particle mesh.

Predescu et al., JCP 152, 084113 (2020), Eq. 24 and Table 1. The b ≈ 1.63
member also matches the second derivative at the splitting radius.
"""

from functools import lru_cache
import math

import torch

from ..mp.nn.md_kernels import allow_eager_kernels, compiler_unavailable

_B = 1.629767088267792
_R = 2.75200266680221
_W = 1.0078069793438023
_SCALE = math.sqrt(2 / math.pi) * math.log(_B) * _R


def _series(field):
    # P(x) = sum_j a_j exp(-t_j x), x = (r / split)^2.
    # Sum the broad Gaussians analytically by Taylor order. For j >= 4,
    # t_j < 0.077 and nine terms suffice to roundoff on [0,1].
    factors = []
    for j in range(4):
        t = 0.5 * (_R * _B**-j)**2
        a = _SCALE * _B**-j * (_W if j == 0 else 1)
        factors.append((a * (2 * t if field else 1), -t))
    tail = []
    for n in range(9):
        p = 2 * n + 1 + 2 * int(field)
        a = _SCALE * _B**(-4 * p) / (1 - _B**-p)
        tail.append(a * (-0.5 * _R**2)**n / math.factorial(n) * (_R**2 if field else 1))
    return factors, tail


_POTENTIAL = _series(False)
_FIELD = _series(True)


def _torch_kernel(r2, split, field):
    x = r2 / split**2
    factors, tail = _FIELD if field else _POTENTIAL
    y = x.clamp_max(1)
    value = tail[-1]
    for a in reversed(tail[:-1]):
        value = a + y * value
    for a, b in factors:
        value = value.add((y * b).exp(), alpha=a)
    inverse = x.clamp_min(1).rsqrt()
    far = inverse.pow(3) if field else inverse
    return torch.where(x < 1, value, far) / (split**3 if field else split)


@lru_cache(maxsize=2)
def _cuda_kernel(field):
    """Generate the same series without one global tensor per Horner step."""
    factors, tail = _FIELD if field else _POTENTIAL
    far = "inv * inv * inv" if field else "inv"
    expr = f"T({tail[-1]})"
    for a in reversed(tail[:-1]):
        expr = f"(T({a}) + x * {expr})"
    for a, b in factors:
        expr += f" + T({a}) * exp(T({b}) * x)"
    return torch.cuda.jiterator._create_jit_fn(f"""
        template <typename T> T u_series_{int(field)}(T x) {{
            if (x >= T(1)) {{
                T inv = T(1) / sqrt(x);
                return {far};
            }}
            return {expr};
        }}""")


_unavailable = set()


def _evaluate(r2, split, field):
    if allow_eager_kernels() and r2.device not in _unavailable:
        try:
            return _cuda_kernel(field)(r2 / split**2) / (split**3 if field else split)
        except AttributeError:
            _unavailable.add(r2.device)
        except RuntimeError as exc:
            if not compiler_unavailable(exc):
                raise
            _unavailable.add(r2.device)
    return _torch_kernel(r2, split, field)


class _SoftPotential(torch.autograd.Function):
    @staticmethod
    def forward(ctx, r2, split):
        ctx.save_for_backward(r2)
        ctx.split = split
        # CUDA backward can run on a worker without the caller's context
        # variables. Keep the forward opt-out for this pullback too.
        ctx.eager_kernels = allow_eager_kernels()
        return _evaluate(r2, split, False)

    @staticmethod
    def backward(ctx, grad):
        r2, = ctx.saved_tensors
        evaluate = _torch_kernel if torch.is_grad_enabled() or not ctx.eager_kernels else _evaluate
        return -0.5 * grad * evaluate(r2, ctx.split, True), None


def soft_kernel(r2, split, field=False):
    """K_soft or -K_soft'(r)/r, finite at zero (S13)."""
    if (r2.is_cuda and not torch.compiler.is_compiling() and torch.version.cuda is not None
            and r2.dtype in (torch.float32, torch.float64) and not torch.is_autocast_enabled()
            and not torch._C._are_functorch_transforms_active()
            and getattr(torch.autograd.forward_ad, "_current_level", 0) < 0):
        if not torch.is_grad_enabled() or not r2.requires_grad:
            return _evaluate(r2, split, field)
        if not field:
            return _SoftPotential.apply(r2, split)
    return _torch_kernel(r2, split, field)


def _spline(u, derivative=False):
    """Cardinal B-spline weights, order six, for consecutive mesh points."""
    w = torch.stack((1 - u, u), -1)
    for degree in range(2, 6):
        if degree == 5 and derivative:
            # A cardinal B-spline derivative is the difference of two
            # neighboring splines of one order lower, on the same support.
            slope = torch.nn.functional.pad(w, (1, 0)) - torch.nn.functional.pad(w, (0, 1))
        k = torch.arange(degree, device=u.device)
        a = w * (1 - u[..., None] + k) / degree
        w = torch.nn.functional.pad(a, (0, 1)) + torch.nn.functional.pad(w - a, (1, 0))
    return (w, slope) if derivative else w


class USeriesMesh:
    """Tin-foil 3D mesh, built once per cell and shared by all SCF steps."""

    def __init__(self, cell, split, spacing):
        volume = torch.linalg.det(cell).abs()
        if not (torch.isfinite(volume) & (volume > 0)):
            raise ValueError("The u-series mesh requires a nonsingular cell")
        self.split = split
        # A discrete mesh extent does not participate in cell derivatives.
        # Scalar reads also work on early functorch wrappers without storage.
        lengths = cell.detach().norm(dim=1).cpu()
        self.shape = tuple(max(8, 2 * math.ceil(d.item() / (2 * spacing))) for d in lengths)
        inverse = torch.linalg.inv(cell)
        self.scale = inverse * cell.new_tensor(self.shape)
        axes = [torch.fft.fftfreq(n, device=cell.device, dtype=cell.dtype) for n in self.shape[:2]]
        axes.append(torch.fft.rfftfreq(self.shape[2], device=cell.device, dtype=cell.dtype))
        freq = torch.stack(torch.meshgrid(*axes, indexing="ij"), -1)
        k2 = (2 * math.pi * (freq @ self.scale.T)).square().sum(-1)
        # The zero mode is excluded, including for a compensating uniform background.
        k2 = torch.where(k2 == 0, torch.inf, k2)
        green = torch.zeros_like(k2)
        # k_min >= 2 pi / ||cell||_F, so omitted terms are exponentially small.
        self.terms = max(1, math.ceil(math.log(10 * cell.norm().item() * _R / (2 * math.pi * split), _B)))
        for j in range(self.terms):
            sigma = split * _B**j / _R
            weight = _SCALE * _B**-j * (_W if j == 0 else 1) / split
            green = green + weight * (math.sqrt(2 * math.pi) * sigma)**3 * (-0.5 * sigma**2 * k2).exp()
        window = torch.sinc(freq).prod(-1).pow(12)
        self.green = green / window * (math.prod(self.shape) / volume)

    def _stencil(self, positions, charges, derivative=False):
        scaled = positions.reshape(-1, 3) @ self.scale
        base = scaled.floor()
        if derivative:
            w, slope = _spline(scaled - base, True)
        else:
            w, slope = _spline(scaled - base), None
        grid = base.long().unsqueeze(-1) + torch.arange(-2, 4, device=base.device)
        nx, ny, nz = self.shape
        x, y, z = grid.unbind(1)
        indices = (((x % nx)[:, :, None, None] * ny + (y % ny)[:, None, :, None]) * nz
                   + (z % nz)[:, None, None, :]).flatten()
        a, b, c = w.unbind(1)
        ab = a[:, :, None] * b[:, None, :]
        values = (ab[..., None] * c[:, None, None, :]).flatten(1)
        source = (charges.reshape(-1, 1) * values).flatten()
        return indices, source, (a, b, c, ab, slope) if derivative else None

    def core_density(self, positions, charges):
        """Fixed sites of one cell for the duration of one SCF solve."""
        indices, source, _ = self._stencil(positions, charges)
        return source.new_zeros(math.prod(self.shape)).index_add_(0, indices, source)

    def _sample(self, indices, source, fixed=None):
        if fixed is None:
            rho = source.new_zeros(math.prod(self.shape)).index_add_(0, indices, source)
        else:
            rho = fixed.index_add(0, indices, source)
        phi = torch.fft.irfftn(torch.fft.rfftn(rho.view(self.shape)) * self.green, s=self.shape)
        return phi.flatten().index_select(0, indices)

    def _gradient(self, potential, basis):
        """Cartesian gradient of the mesh potential at the sampled sites.

        The real Fourier multiplier gives a self-adjoint mesh operator G.
        Differentiating rho · G rho / 2 therefore needs just phi = G rho.
        Interpolate this same phi with a spline derivative on one axis at
        a time and transform the gradient out of fractional mesh coordinates.
        """
        samples = potential.view(-1, 6, 6, 6)
        a, b, c, ab, slope = basis
        da, db, dc = slope.unbind(1)
        xy = (samples * c[:, None, None, :]).sum(3)
        z = (samples * ab[..., None]).sum((1, 2))
        dx = (xy * da[:, :, None] * b[:, None, :]).sum((1, 2))
        dy = (xy * a[:, :, None] * db[:, None, :]).sum((1, 2))
        dz = (z * dc).sum(1)
        return torch.stack((dx, dy, dz), -1) @ self.scale.T

    def _exclude_home_field(self, gradient, diff, r2, charges):
        factor = soft_kernel(r2, self.split, field=True)
        own = (diff * (factor * charges[:, None])[..., None]).sum(2)
        return -gradient - own

    def virtual_field(self, hosts, sites, charges, core_density):
        """Only moving sites need new interpolation weights inside an SCF step."""
        indices, source, basis = self._stencil(sites, charges[:, 1:], derivative=True)
        potential = self._sample(indices, source, core_density)
        gradient = self._gradient(potential, basis).view_as(sites)
        diff = sites[:, :, None] - torch.cat((hosts[:, None], sites), 1)[:, None]
        return self._exclude_home_field(gradient, diff, diff.square().sum(-1), charges)

    def energy(self, positions, charges, *, with_field=False):
        """Per-host soft energy excluding home terms, optionally with the virtual-site field."""
        indices, source, basis = self._stencil(positions, charges, derivative=with_field)
        potential = self._sample(indices, source)
        interaction = (source * potential).view(len(charges), -1).sum(1)
        diff = positions[:, :, None] - positions[:, None, :]
        r2 = diff.square().sum(-1)
        own = (soft_kernel(r2, self.split) * charges[:, :, None] * charges[:, None, :]).sum((1, 2))
        energy = 0.5 * (interaction - own)
        if with_field:
            # Rebuild the full differentiable source outside the SCF loop.
            # The local spring adjoint also needs gradients through core charges.
            gradient = self._gradient(potential, basis).view_as(positions)[:, 1:]
            return energy, self._exclude_home_field(gradient, diff[:, 1:], r2[:, 1:], charges)
        return energy
