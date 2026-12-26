"""Read process-wide arithmetic controls without changing the caller's policy."""

import torch


_IEEE = (None, "none", "ieee")
_HAS_BACKEND_MODES = hasattr(torch.backends, "fp32_precision")


def _matmul_modes():
    if not _HAS_BACKEND_MODES:
        return None, None
    cpu = getattr(getattr(torch.backends.mkldnn, "matmul", None), "fp32_precision", None)
    cuda = getattr(torch.backends.cuda.matmul, "fp32_precision", None)
    return cpu, cuda


def _legacy_matmul():
    try:
        return torch.get_float32_matmul_precision()
    except RuntimeError:
        # Per-backend overrides can make the legacy query ambiguous.
        return None


def full_precision_matmul() -> bool:
    """Allow eager FP32 rewrites only under an unambiguous IEEE policy."""
    if torch.jit.is_scripting():
        return False
    if torch.compiler.is_compiling() or torch.jit.is_tracing():
        return False
    # A legacy setting alone cannot certify a more specific override. Check
    # those first to avoid raising a legacy API exception at every site.
    cpu, cuda = _matmul_modes()
    return cpu in _IEEE and cuda in _IEEE and _legacy_matmul() == "highest"


def matmul_precision():
    """Keep standard target keys, separating mixed CPU and CUDA settings."""
    legacy = _legacy_matmul()
    if not _HAS_BACKEND_MODES:
        return legacy
    cpu, cuda = _matmul_modes()
    # A backend override can leave the old getter reporting high/medium
    # even after the effective oneDNN or cuBLAS setting has changed.
    if legacy == "highest" and cpu in _IEEE and cuda in _IEEE:
        return legacy
    if legacy in ("high", "medium") and cuda == "tf32" and cpu in (None, "tf32" if legacy == "high" else "bf16"):
        return legacy
    return f"legacy={legacy},mkldnn={cpu},cuda={cuda}"


def mkldnn_overrides():
    """Record reduced-precision CPU convolutions or RNNs only when active."""
    modes = {}
    for op in ("conv", "rnn"):
        mode = getattr(getattr(torch.backends.mkldnn, op, None), "fp32_precision", None)
        if mode not in _IEEE:
            modes[op] = mode
    return modes


def cudnn_precision():
    """A single TF32 flag cannot represent different convolution and RNN modes."""
    try:
        return torch.backends.cudnn.allow_tf32
    except RuntimeError:
        cudnn = torch.backends.cudnn
        return f"conv={cudnn.conv.fp32_precision},rnn={cudnn.rnn.fp32_precision}"
