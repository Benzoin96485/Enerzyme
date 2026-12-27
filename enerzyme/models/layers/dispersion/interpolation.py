"""Factor pairwise reference-environment contractions across neighboring atoms."""

import torch

from ...mp.ops.attention import sparse_head_dot


def species_groups(numbers, receiver, weights):
    """Compress columns only for long edge lists with repeated partner species."""
    if (
        torch.compiler.is_compiling()
        or weights.dtype not in (torch.float32, torch.float64)
        or torch.is_autocast_enabled(weights.device.type)
        or receiver.numel() < (65536 if weights.is_cuda else 4096)
        or torch._C._are_functorch_transforms_active()
        or (weights.is_cuda and torch.cuda.is_current_stream_capturing())
    ):
        return None
    elements, types = torch.unique(numbers, return_inverse=True)
    if numbers.numel() * elements.numel() * 2 > receiver.numel():
        return None
    return elements, types


def project_species(weights, tables, types):
    """Contract the first environment axis once per receiver and partner species."""
    return (weights[:, None, :, None] * tables[types]).sum(2)


def pair_coefficients(weights, coefficients, types, receiver, sender, *, trial=None):
    """Evaluate w_iᵀ T[Zi, Zj] w_j on an arbitrary directed edge list."""
    # More than two groups save even the temporary blocks used by cat.
    # A 3-D query keeps the new workload distinct from old rectangular timings.
    if (trial is not None and coefficients.shape[1] > 2 and coefficients.device.type == "cpu"
            and not torch.compiler.is_compiling() and not torch.jit.is_scripting() and not torch.jit.is_tracing()):
        from ...mp.ops.attention import _dense_cpu_scores

        out = _dense_cpu_scores(coefficients, weights, receiver, sender, trial, groups=types)
        if out is not None:
            return out.squeeze(-1)
        trial = None
    rows = receiver * coefficients.shape[1] + types[sender]
    return sparse_head_dot(coefficients.flatten(0, 1), weights, rows, sender, 1, trial=trial).squeeze(-1)
