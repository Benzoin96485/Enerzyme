"""Project a concatenation of radial features and species lookups."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from ..backend_precision import full_precision_matmul
from .guards import can_inline
from .md_kernels import allow_eager_kernels
from .radial_mlp import RadialFunction, RadialMLP


# RadialFunction inherits the plain MLP forward. Other subclasses may
# expand coefficients or apply a different postprocessing step.
_PLAIN_MLP = (RadialMLP, RadialFunction)


def _eligible(projection, tables, rbf):
    if (
        torch.compiler.is_compiling()
        or torch.jit.is_tracing()
        or not allow_eager_kernels()
        or rbf.device.type not in ("cpu", "cuda")
        or rbf.dtype not in (torch.float32, torch.float64)
        or torch.is_autocast_enabled(rbf.device.type)
        or (rbf.dtype == torch.float32 and not full_precision_matmul())
        or torch.are_deterministic_algorithms_enabled()
        or not can_inline(projection)
    ):
        return False
    if type(projection) in _PLAIN_MLP:
        if (
            type(projection.net) is not nn.Sequential
            or not can_inline(projection.net)
            or projection.offset is not None
        ):
            return False
        linear = projection.net[0]
    elif type(projection) is nn.Sequential and len(projection):
        linear = projection[0]
    else:
        linear = projection
    if type(linear) is not nn.Linear or not can_inline(linear) or linear.weight.dtype != rbf.dtype:
        return False
    if any(
        type(t) is not nn.Embedding
        or t.weight.dtype != rbf.dtype
        or t.scale_grad_by_freq
        or t.padding_idx is not None
        or t.max_norm is not None
        or t.sparse
        or not can_inline(t)
        for t in tables
    ):
        return False
    # Project fewer rows than in the original affine map. Bound the projected
    # tables by the storage of the edge embeddings that would be materialized.
    edges = rbf.shape[0]
    return all(
        t.num_embeddings < edges and t.num_embeddings * linear.out_features <= edges * t.embedding_dim
        for t in tables
    )


def species_projection(rbf, tables, indices, projection, order, enabled=True):
    """Use W [r, e(z)] = W_r r + (W_e e)(z) without changing parameter keys.

    Tables stay in definition order for module calls. The column order can
    differ, including an RBF in the middle of a nested concatenation.
    """
    if not enabled or not _eligible(projection, tables, rbf):
        if enabled and not torch.compiler.is_compiling():
            from ..fusion_cost import declined

            declined("recipe_contractions")
        features = (rbf, *(table(z) for table, z in zip(tables, indices)))
        return projection(torch.cat([features[k] for k in order], dim=-1))
    network = projection.net if type(projection) in _PLAIN_MLP else projection
    linear = network[0] if type(network) is nn.Sequential else network
    widths = (rbf.shape[-1], *(t.embedding_dim for t in tables))
    parts = linear.weight.split([widths[k] for k in order], dim=1)
    weights = dict(zip(order, parts))
    x = F.linear(rbf, weights[0], linear.bias)
    for k, (table, z) in enumerate(zip(tables, indices), 1):
        projected = F.linear(table.weight, weights[k])
        x = x + projected.index_select(0, z)
    if type(network) is nn.Sequential:
        for i in range(1, len(network)):
            x = network[i](x)
    return x
