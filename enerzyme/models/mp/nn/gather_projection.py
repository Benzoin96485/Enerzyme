"""Project repeated node or edge features before broadcasting them to larger domains."""

import torch
from torch import nn
from torch.nn import functional as F

from ..backend_precision import full_precision_matmul
from ..ops import gather_sender
from .guards import can_inline
from .md_kernels import allow_eager_kernels


def _expand(x, rows):
    if rows is None:
        return x
    return x[rows] if rows.ndim == 2 else gather_sender(x, rows)


def _can_project(layer, columns):
    first = columns[0]
    return (
        type(layer) is nn.Linear and can_inline(layer) and not torch.jit.is_tracing()
        and allow_eager_kernels() and not torch.are_deterministic_algorithms_enabled()
        and first.device.type in ("cpu", "cuda") and first.dtype in (torch.float32, torch.float64)
        and all(t.dtype == layer.weight.dtype for t in columns) and not torch.is_autocast_enabled(first.device.type)
        and (first.dtype != torch.float32 or full_precision_matmul())
    )


def _plain(layer, columns, rows):
    if not torch.compiler.is_compiling():
        from ..fusion_cost import declined

        declined("recipe_contractions")
    return layer(torch.cat([_expand(x, index) for x, index in zip(columns, rows, strict=True)], dim=-1))


def gather_concat_projection(layer, left, right, left_rows, right_rows):
    """Evaluate W [x_i, y_j] + b, with either side optionally already on edges.

    The original Linear owns both views of W. The bias belongs to the first
    node projection. Padded grids and sparse edges share the same flat GEMMs.
    """
    if (left_rows is None and right_rows is None) or not _can_project(layer, (left, right)):
        return _plain(layer, (left, right), (left_rows, right_rows))

    return project_gathered_rows(layer, left, right, left_rows, right_rows)


def project_gathered_rows(layer, left, right, left_rows, right_rows):
    """Shared by checked concat projections and endpoint expert logits."""
    a, b = layer.weight.split((left.shape[-1], right.shape[-1]), dim=1)
    if left_rows is None:
        left, right, left_rows, right_rows, a, b = right, left, right_rows, None, b, a
    mapped = F.linear(left, a, layer.bias)
    if right_rows is not None and left_rows.ndim == 1:
        return gather_sender(mapped, left_rows) + gather_sender(F.linear(right, b), right_rows)
    first = gather_sender(mapped, left_rows.reshape(-1))
    if right_rows is None:
        result = torch.addmm(first, right.reshape(-1, right.shape[-1]), b.t())
    else:
        result = first + gather_sender(F.linear(right, b), right_rows.reshape(-1))
    return result.reshape(*left_rows.shape, layer.out_features)


def triplet_projection(layer, columns, rows):
    """Distribute an affine map over scalar edge gathers and local triplet terms."""
    if not _can_project(layer, columns):
        return _plain(layer, columns, rows)

    weights = layer.weight.split([x.size(-1) for x in columns], dim=1)
    # Sum terms on the smallest common domain. Multiple columns that use
    # the same triplet leg need just one gather and one indexed backward.
    parts = {}
    for i, (column, weight, index) in enumerate(zip(columns, weights, rows, strict=True)):
        term = F.linear(column, weight, layer.bias if i == 0 else None)
        parts[index] = parts[index] + term if index in parts else term
    result = None
    for index, value in parts.items():
        term = _expand(value, index)
        result = term if result is None else result + term
    return result
