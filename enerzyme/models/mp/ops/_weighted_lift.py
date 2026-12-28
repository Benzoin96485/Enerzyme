"""Optional per-edge, per-degree channel weighting with a packed output."""

import torch

from ..nn.md_kernels import channel_kernel_enabled, lift_trial


def supported(widths, channels):
    return (type(channels) is int and channels in (16, 32, 64, 128, 256)
            and 1 <= len(widths) <= 4 and tuple(widths) == tuple(range(1, 2 * len(widths), 2)))


def channel_lift(layer, basis, weights, *, budget=None):
    trial = lift_trial() if budget is None else None
    if trial is not None:
        trial["lift_attempts"] = trial.get("lift_attempts", 0) + 1
    if not layer.weight_individual_irreps:
        return
    widths = tuple(s.stop - s.start for s in layer.component_slices)
    result = weighted_lift(basis, weights, widths, layer.mul, budget=budget)
    if trial is not None and result is not None:
        trial["lift"] = trial.get("lift", 0) + 1
    return result


def weighted_lift(basis, weights, widths, channels, *, features=None, budget=None):
    """Lift scalar gates into contiguous degree blocks, or decline this layout."""
    # Each edge owns its output and both local pullbacks. The channel
    # reduction stays within one program even in deterministic mode.
    if torch.compiler.is_compiling() or torch.jit.is_tracing() or not supported(widths, channels):
        return
    tensors = (basis, weights) if features is None else (basis, weights, features)
    if (any(type(t) not in (torch.Tensor, torch.nn.Parameter) for t in tensors)
            or not channel_kernel_enabled(basis, False, planned=True)):
        return
    from .triton_support import LAUNCH_ERRORS, requires_tensor_path, toolchain_unavailable

    if (requires_tensor_path(*tensors) or any(
            t.ndim != 2 or t.dtype != torch.float32 or t.device != basis.device
            or any(getattr(t, "names", ())) or t.is_inference() for t in tensors)):
        return
    n, levels = basis.shape[0], len(widths)
    if (not 0 < n < 2**31 or basis.shape[1] != levels**2 or weights.shape != (n, levels * channels)
            or (features is not None and features.shape != (n, channels))):
        return

    if budget is not None:
        from ..fusion_cost import backend_workspace

        # Allow for contiguous cotangents, restored inputs and simultaneous
        # lift terms in the pullback of a force loss. Exclude ordinary I/O.
        size = basis.element_size() * n * (levels**2 + 2 * levels * channels + 3 * levels**2 * channels)
        backend_workspace("recipe_contractions", size)
        if size > budget:
            return
    try:
        from ._weighted_lift_cuda import Lift
    except ImportError:
        return
    if features is not None:
        weights = (weights.unflatten(-1, (channels, levels)) * features.unsqueeze(-1)).flatten(1)
    try:
        from ..fusion_cost import BackendTrial

        trial = BackendTrial("recipe_contractions" if budget is not None else None,
                             counts=lift_trial(), counter="lift_fallback")
        return Lift.apply(basis, weights, trial)
    except LAUNCH_ERRORS as exc:
        if not toolchain_unavailable(exc):
            raise
