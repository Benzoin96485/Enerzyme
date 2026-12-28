"""Screened nuclear repulsion shared by the fixed and trainable ZBL layers."""

from functools import lru_cache

import torch
from ase.units import Bohr
from ..mp.nn.guards import statically_known_true

from ..mp.basis.envelope import polynomial_envelope
from ..mp.nn.md_kernels import allow_eager_kernels
from ..mp.ops import scatter_sum


# Below this size, avoid both JIT setup and the CPU edge-selection pass.
# See test/fixtures/validation/zbl_{cpu,cuda}.json for the size sweep.
MIN_FUSED_EDGES = 1024
MIN_COMPACT_EDGES = 1024


@lru_cache(maxsize=1)
def _cuda_backend():
    try:
        from ._zbl_cuda import fused
    except ImportError:
        return None
    return fused


def _screen(c, b, reduced):
    """Unroll long CPU vectors and use one batched exponential for small inputs."""
    # Scalar constants keep the precision of the geometry without allocating
    # coefficient tensors on each call or copying them into a captured graph.
    if isinstance(c, tuple):
        c0, c1, c2, c3 = c
        b0, b1, b2, b3 = b
    # The radius filter can leave an unbacked edge count inside a coordinate
    # VJP. Only specialize the CPU unroll when the lower bound is known.
    elif reduced.is_cuda or not statically_known_true(reduced.numel() >= 2048):
        return (c * torch.exp(-b * reduced.unsqueeze(-1))).sum(-1)
    else:
        c0, c1, c2, c3 = c.unbind()
        b0, b1, b2, b3 = b.unbind()
    return (c0 * torch.exp(-b0 * reduced) + c1 * torch.exp(-b1 * reduced)
            + c2 * torch.exp(-b2 * reduced) + c3 * torch.exp(-b3 * reduced))


def lammps_metal_sum(z, distance, i, j, cutoff, exponent):
    """NequIP-style ZBL in eV and Å, with a polynomial window on the graph radius."""
    # Match the published mixed-precision path: Z powers and the final
    # window use model precision, lengths and the screen retain geometry
    # precision. There is no short-distance floor in this potential.
    # Advanced indexing can consume the storage of a lazy negative index.
    i, j = i.resolve_neg(), j.resolve_neg()
    zi, zj = z[i], z[j]
    x = ((zi.pow(0.23) + zj.pow(0.23)) * distance) / 0.46850
    phi = _screen((0.02817, 0.28022, 0.50986, 0.18175),
                  (0.20162, 0.40290, 0.94229, 3.19980), x)
    window = polynomial_envelope(distance, cutoff, exponent).to(z.dtype)
    pair = (0.5 * 14.399645) * ((zi * zj) / distance) * phi * window
    if statically_known_true(pair.numel() == 0):
        # Keep the coordinate derivative connected even for isolated atoms.
        return pair.sum().expand(z.shape[0]).contiguous()
    return scatter_sum(pair, i, z.shape[0])


def compact_cpu(distance, i, j, cutoff, values):
    """Discard silent edges only when the subsequent work outweighs the gather."""
    if (distance.device.type == "cpu" and not torch.compiler.is_compiling()
            and not torch.jit.is_tracing() and distance.numel() >= MIN_COMPACT_EDGES
            and isinstance(values, torch.Tensor) and distance.ndim == 1 and values.shape == distance.shape
            and not torch._C._are_functorch_transforms_active()):
        active = (distance < cutoff).nonzero().flatten()
        # Keep the dense branch for empty selections to retain zero gradients.
        if 0 < active.numel() < distance.numel() // 2:
            return tuple(t.index_select(0, active) for t in (distance, i, j, values))
    return distance, i, j, values


def zbl_sum(numbers, distance, i, j, power, scale, coefs, exponents, kehalf, *,
            cutoff=None, covalent_radii=None, bohr=None, envelope_p=None):
    """Return per-receiver energies for a directed graph, including periodic images.

    SpookyNet uses an inverse screening length scale and an external envelope.
    The covalent models supply a length scale and ASE radii in Angstrom.
    """
    covalent = covalent_radii is not None
    if covalent and statically_known_true(distance.numel() == 0):
        return coefs.new_zeros(numbers.shape[0])
    z = numbers.to(dtype=coefs.dtype, device=coefs.device)
    # The exponential's length depends on Z, never on a particular image.
    powered = z.pow(power)
    if covalent:
        table = covalent_radii.to(dtype=z.dtype)
        if bohr != Bohr:
            table = table * (bohr / Bohr)
        radii = table[numbers.resolve_neg()]
    if (distance.is_cuda and not torch.compiler.is_compiling() and not torch.jit.is_scripting()
            and not torch.jit.is_tracing() and distance.numel() >= MIN_FUSED_EDGES and allow_eager_kernels()):
        backend = _cuda_backend()
        if backend is not None:
            result = backend(z, powered, distance, radii if covalent else cutoff, i, j,
                             scale, coefs, exponents, kehalf, envelope_p)
            if result is not None:
                return result
    i, j = i.resolve_neg(), j.resolve_neg()
    if covalent:
        radius = (radii[i] + radii[j]).clamp_min(1e-6)
        distance, i, j, radius = compact_cpu(distance, i, j, radius, radius)
        cutoff = polynomial_envelope(distance, radius, envelope_p)
    return _native(z, powered, distance, cutoff, i, j, scale, coefs, exponents, kehalf, covalent)


def _native(z, powered, distance, cutoff, i, j, scale, coefs, exponents, kehalf, covalent):
    total = powered[i] + powered[j]
    if covalent:
        length = (scale / total).clamp_min(1e-8)
        phi = _screen(coefs, exponents, distance / length)
        pair = kehalf * z[i] * z[j] / distance.clamp_min(1e-8) * phi * cutoff
    else:
        phi = _screen(coefs, exponents, (total * scale) * distance)
        pair = kehalf * (phi * cutoff) * (z[i] * z[j]) / distance.clamp_min(1e-6)
    return scatter_sum(pair, i, z.shape[0])
