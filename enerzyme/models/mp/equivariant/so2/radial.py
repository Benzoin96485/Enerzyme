"""Gather one or two spherical node fields, apply degree gates and rotate."""

from functools import lru_cache

import torch

from ...backend_precision import full_precision_matmul
from ...nn.md_kernels import allow_eager_kernels


@lru_cache(maxsize=1)
def _cuda_backend():
    try:
        from ._radial_cuda import fused
    except ImportError:
        return None
    return fused


def gather_degree_rotate(x, gates, wigner, degree, first, second=None, *, optimize=True):
    """Return local edge coefficients for one endpoint or a concatenated pair.

    Gates are [E, L+1, channels] with channels spanning the selected endpoints
    in order. The degree index maps global coefficients onto the compact gates.
    Matrices may have fewer rows than columns and need not be orthogonal.
    """
    if x.ndim != 3 or gates.ndim != 3 or wigner.ndim != 3:
        raise ValueError("expected node, gate and rotation tensors with three axes")
    edges, local, full = wigner.shape
    channels = x.shape[-1]
    ids = (first,) if second is None else (first, second)
    if (
        x.shape[1] != full
        or degree.shape != (full,)
        or gates.shape[0] != edges
        or gates.shape[2] != len(ids) * channels
        or any(index.shape != (edges,) for index in ids)
    ):
        raise ValueError("incompatible node, gate or rotation layout")
    if (
        optimize
        and x.is_cuda
        and torch.version.cuda is not None
        and not torch.compiler.is_compiling()
        and allow_eager_kernels()
        and x.dtype == gates.dtype == wigner.dtype == torch.float32
        and x.device == gates.device == wigner.device
        and x.layout == gates.layout == wigner.layout == torch.strided
        and 0 < local <= full <= 32
        and 1 <= gates.shape[1] <= 5
        and x.shape[0]
        and 0 < channels <= 4096
        and 512 <= edges < 2**31
        and edges * full * gates.shape[-1] >= 65536
        and all(
            idx.device == x.device and idx.dtype == torch.long and idx.is_contiguous() for idx in (degree, *ids)
        )
        and not torch.is_autocast_enabled()
        and not torch.are_deterministic_algorithms_enabled()
        and full_precision_matmul()
        and not torch._C._are_functorch_transforms_active()
        and getattr(torch.autograd.forward_ad, "_current_level", 0) < 0
    ):
        backend = _cuda_backend()
        if backend is not None:
            out = backend(x, gates, wigner, degree, first, second)
            if out is not None:
                return out

    values = x.index_select(0, first)
    if second is not None:
        values = torch.cat((values, x.index_select(0, second)), dim=-1)
    return torch.bmm(wigner, values.to(gates.dtype) * gates.index_select(1, degree))
