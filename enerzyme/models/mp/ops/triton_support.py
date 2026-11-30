"""Recover from optional CUDA compiler and driver setup failures at kernel launch."""
import subprocess

from ..nn.md_kernels import compiler_unavailable

try:
    from triton.errors import TritonError
except ImportError:
    TRITON_ERRORS = ()
else:
    TRITON_ERRORS = (TritonError,)

_BUILD_ERRORS = (subprocess.CalledProcessError, FileNotFoundError, ImportError)
LAUNCH_ERRORS = TRITON_ERRORS + _BUILD_ERRORS + (AssertionError, RuntimeError)


def toolchain_unavailable(error):
    if isinstance(error, TRITON_ERRORS + _BUILD_ERRORS) or compiler_unavailable(error):
        return True
    message = str(error).lower()
    return any(marker in message for marker in (
        "cannot find ptxas", "0 active drivers", "failed to find c compiler", "libcuda.so cannot found",
    ))
