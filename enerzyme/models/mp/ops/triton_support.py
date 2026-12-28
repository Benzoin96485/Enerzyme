"""Tensor storage and launch guards for optional Triton kernels."""
import subprocess

import torch

from ..nn.md_kernels import compiler_unavailable

try:
    from triton.errors import TritonError
except ImportError:
    TRITON_ERRORS = ()
else:
    TRITON_ERRORS = (TritonError,)

_BUILD_ERRORS = (subprocess.CalledProcessError, FileNotFoundError, ImportError)
LAUNCH_ERRORS = TRITON_ERRORS + _BUILD_ERRORS + (AssertionError, RuntimeError)


def is_batched(*values):
    """Legacy batched VJPs can arrive after an ordinary unbatched forward.

    A vmap wrapper has no storage for the raw CUDA kernel to read.
    """
    return torch._C._are_functorch_transforms_active() or any(
        torch._C._functorch.is_legacy_batchedtensor(t) for t in values if t is not None
    )


def requires_tensor_path(*values, atomic=False):
    """Recheck storage and reduction policy at the point of each raw launch.

    An efficient zero can be contiguous with ordinary strides and no storage.
    Neither contiguous() nor resolve_neg() forces its allocation.
    """
    # Force training can opt into deterministic algorithms after the
    # forward pass, or even between the first and second derivatives.
    if atomic and torch.are_deterministic_algorithms_enabled():
        return True
    return is_batched(*values) or any(
        t.layout != torch.strided or t.is_nested or torch._is_zerotensor(t) for t in values if t is not None
    )


def resolve_neg(*values, contiguous=False):
    """Make logical signs visible to kernels that read raw storage.

    Complex.imag after conjugation can be contiguous with a lazy negative
    bit. A pointer or stride cannot encode that sign. Materialize before
    computing strides. Dense kernels can also request contiguous rows.
    """
    return tuple(None if v is None else (v.contiguous() if contiguous else v).resolve_neg()
                 for v in values)


def row_input(value):
    """Read the last axis densely and pass the other strides to the kernel."""
    return (value if value.stride(-1) == 1 else value.contiguous()).resolve_neg()


def toolchain_unavailable(error):
    if isinstance(error, TRITON_ERRORS + _BUILD_ERRORS) or compiler_unavailable(error):
        return True
    message = str(error).lower()
    return any(marker in message for marker in (
        "cannot find ptxas", "0 active drivers", "failed to find c compiler", "libcuda.so cannot found",
    ))
