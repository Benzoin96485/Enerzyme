"""Multi-head attention over directed edges with independently sized node banks.

Weights have shape [edges, heads]. The last value axis packs contiguous
per-head channels. Any intervening axes (e.g. magnetic components) share
the same weights. Receiver and sender indices need no sorting or padding.
"""

from __future__ import annotations

import math
from functools import lru_cache

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..nn.md_kernels import allow_eager_kernels
from .scatter import gather_sender, scatter_sum
from .contraction import component_head_dot
from .softmax import segment_envelope_gated_softmax, segment_softmax


# A COO gather saves one edge-sized temporary per node endpoint. The
# edge-value path already has one operand on edges and saves less traffic.
# See test/fixtures/validation/attention_program.json for the size sweep.
MIN_COO_BYTES = 24 << 20


def _channels(x: Tensor, heads: int) -> int:
    if x.ndim < 2 or heads <= 0 or x.shape[-1] <= 0 or x.shape[-1] % heads:
        raise ValueError("The final feature axis must be divisible by a positive number of heads")
    return x.shape[-1] // heads


def _check_index(index: Tensor, edges: int) -> None:
    if index.shape != (edges,) or index.dtype not in (torch.int32, torch.int64):
        raise ValueError("Expected one integer index per edge")


def _check_weights(weights: Tensor, values: Tensor, edges: int) -> int:
    if weights.ndim != 2 or weights.shape[0] != edges:
        raise ValueError("Expected one row of head weights per edge")
    if weights.device != values.device:
        raise ValueError("Head weights and values must be on the same device")
    return _channels(values, weights.shape[1])


def head_dot(query: Tensor, key: Tensor, heads: int) -> Tensor:
    """Dot corresponding heads of two [edges, heads * dim] tensors."""
    if query.ndim != 2 or query.shape != key.shape:
        raise ValueError("Queries and keys must be matrices of equal shape")
    dim = _channels(query, heads)
    return (query * key).unflatten(-1, (heads, dim)).sum(-1)


def head_mul(weights: Tensor, values: Tensor) -> Tensor:
    """Multiply each value head by its scalar weight, preserving all value axes."""
    if values.ndim < 2:
        raise ValueError("Values must have row and channel axes")
    dim = _check_weights(weights, values, values.shape[0])
    if torch.compiler.is_compiling() and values.device.type == "cpu" and values.ndim == 2:
        # Flatten edge and head together. CPU Inductor can otherwise try
        # to split the gather backward and head broadcast along incompatible
        # dimensions when forming a joint force graph.
        return (values.reshape(-1, dim) * weights.reshape(-1, 1)).reshape_as(values)
    heads = weights.shape[1]
    shape = (weights.shape[0],) + (1,) * (values.ndim - 2) + (heads, 1)
    return (values.unflatten(-1, (heads, dim)) * weights.reshape(shape)).flatten(-2)


def attention_weights(
    logits: Tensor,
    receiver: Tensor,
    num_nodes: int,
    *,
    normalization: str = "softmax",
    cutoff: Tensor | None = None,
    eta: Tensor | None = None,
    null_mass: float | Tensor | None = None,
    eps: float | None = None,
    softcap: float | None = None,
    exp_dropout: nn.Module | None = None,
    weight_dropout: nn.Module | None = None,
    detach_max: bool = True,
    ordered_sum: bool = False,
    graph_softmax: nn.Module | None = None,
    src_weight: Tensor | None = None,
    edge_mask: Tensor | None = None,
    preserve_fp64: bool = False,
) -> Tensor:
    """Convert edge logits into weights using the selected receiver convention.

    Standard softmax puts the cutoff and optional positive null mass inside
    the normalization, as in E2Former-V3. Graph softmax scales exponentials
    before dropout and repeats the cutoff after normalization. Its optional
    GraphSoftmax module owns softcap, epsilon and exponential dropout.
    Softplus applies the Flash gate without normalization. DPA4 uses the
    original FP32 envelope rule with a raw learned null bias per focus/head
    unless a precision policy retains double inputs.
    """
    if logits.ndim < 2:
        raise ValueError("Attention logits require edge and head axes")
    _check_index(receiver, logits.shape[0])
    if cutoff is not None and cutoff.shape not in ((logits.shape[0],), (logits.shape[0], 1), logits.shape):
        raise ValueError("Expected cutoff weights per edge or per head")
    if normalization == "dpa4":
        if cutoff is None or not isinstance(null_mass, Tensor):
            raise ValueError("DPA4 requires an envelope and a raw null-bias tensor")
        if logits.ndim not in (2, 3) or cutoff.numel() != logits.shape[0]:
            raise ValueError("DPA4 requires one cutoff per edge and logits with at most one focus axis")
        fields = logits.unsqueeze(1) if logits.ndim == 2 else logits
        weights = segment_envelope_gated_softmax(
            fields, cutoff, receiver, num_nodes, null_mass, eps=1e-6 if eps is None else eps,
            src_weight=src_weight, edge_mask=edge_mask, ordered_sum=ordered_sum, preserve_fp64=preserve_fp64,
        )
        return weights.reshape_as(logits)
    if logits.ndim != 2:
        raise ValueError("Expected attention logits with shape [edges, heads]")
    if eps is not None and eps < 0:
        raise ValueError("Attention epsilon must be nonnegative")
    if src_weight is not None or edge_mask is not None:
        raise ValueError("Source weighting and masks require DPA4 normalization")
    if normalization == "softplus" and (null_mass is not None or exp_dropout is not None):
        raise ValueError("Flash softplus has no normalization denominator or exponential dropout")
    if eta is not None and (normalization != "softplus" or eta.shape != logits.shape):
        raise ValueError("Flash eta requires one gate per edge and head")
    if cutoff is not None and cutoff.ndim == 1:
        cutoff = cutoff.unsqueeze(-1)
    graph = normalization == "graph_softmax"
    if graph_softmax is not None and not graph:
        raise ValueError("A GraphSoftmax module requires graph_softmax normalization")
    if graph and graph_softmax is not None:
        weights = graph_softmax(logits, receiver, num_nodes=num_nodes, exp_rescale=cutoff)
    else:
        if softcap is not None:
            if softcap <= 0:
                raise ValueError("softcap must be positive")
            logits = torch.tanh(logits / softcap) * softcap
        if normalization == "softplus":
            weights = F.softplus(logits)
            if eta is not None:
                weights = weights * eta
            if cutoff is not None:
                weights = weights * cutoff
        elif graph or normalization == "softmax":
            null_logit = None
            if isinstance(null_mass, Tensor):
                null_logit = null_mass.log()
            elif null_mass is not None:
                if null_mass <= 0:
                    raise ValueError("Null mass must be positive")
                null_logit = logits.new_full((), math.log(null_mass))
            if eps is None:
                eps = 1e-16 if graph else 0.0
            weights = segment_softmax(
                logits, receiver, num_nodes, eps=eps, detach_max=detach_max,
                envelope=None if graph else cutoff, exp_rescale=cutoff if graph else None,
                null_logit=null_logit, dropout=exp_dropout, ordered_sum=ordered_sum,
            )
        else:
            raise ValueError(f"Unknown attention normalization {normalization!r}")
    if graph and cutoff is not None:
        weights = weights * cutoff
    if weight_dropout is not None:
        # Preserve the Equiformer-V3 dropout module's input layout and hooks.
        if graph:
            weights = weight_dropout(weights[:, None, :, None]).reshape_as(weights)
        else:
            weights = weight_dropout(weights)
    return weights


@lru_cache(maxsize=1)
def _cuda_backend():
    try:
        from ._attention_cuda import fused
    except ImportError:
        return None
    return fused


def _coo(first: Tensor, second: Tensor, receiver: Tensor | None, sender: Tensor | None,
         size: int, *, dot: bool, optimize: bool = True) -> Tensor:
    # A missing index means that the corresponding operand is already on
    # edges. The two contractions are also each other's backward operations.
    if (optimize and first.is_cuda and not torch.jit.is_scripting() and not torch.compiler.is_compiling()):
        edges = receiver.numel() if receiver is not None else sender.numel()
        row_bytes = second.element_size() * (second.numel() // max(1, second.shape[0]))
        threshold = MIN_COO_BYTES * (2 if receiver is None or sender is None else 1)
        if edges * row_bytes >= threshold and allow_eager_kernels():
            backend = _cuda_backend()
            if backend is not None:
                result = backend(first, second, receiver, sender, size, dot)
                if result is not None:
                    return result
    right = second if sender is None else gather_sender(second, sender)
    if dot:
        left = first if receiver is None else first.index_select(0, receiver)
        if right.ndim == 2:
            return head_dot(left, right, size)
        return component_head_dot(left, right, size)
    messages = head_mul(first, right)
    return messages if receiver is None else scatter_sum(messages, receiver, size)


def weighted_sum(weights: Tensor, values: Tensor, receiver: Tensor, num_nodes: int, *,
                 optimize: bool = True) -> Tensor:
    """Weight edge values and reduce them to receiver rows."""
    if values.ndim < 2:
        raise ValueError("Values must have row and channel axes")
    _check_index(receiver, values.shape[0])
    _check_weights(weights, values, values.shape[0])
    return _coo(weights, values, receiver, None, num_nodes, dot=False, optimize=optimize)


def _padded_index(table, sources, targets, edges, device):
    index = table.index
    if (index.ndim != 2 or index.shape[0] != targets or table.slots.shape != (edges,)
            or table.slots.device != device or table.slots.dtype != torch.long
            or index.dtype not in (torch.int32, torch.int64) or index.device != device or sources <= 0):
        raise ValueError("Incompatible padded attention table")
    # The tiled kernels gather using raw int32 indices.
    safe = index.clamp(0, min(sources - 1, 2**31 - 1))
    torch._assert_async((safe == index).all(), "Padded attention index outside source bank")
    return safe


def _dense_cpu_scores(query, key, receiver, sender, trial, *, groups=None):
    """Score a dense rectangular bank once and select the original directed edges."""
    edges, width = receiver.numel(), query.shape[-1]
    cells = len(query) * len(key)
    # At most four times the dot work. Bound the matrix and both
    # input copies by the footprint of the two omitted edge gathers.
    copies = query.numel() + key.numel()
    if groups is not None:
        # Concatenate grouped products and restore the directed edge order.
        # Include the live blocks, flat edge addresses, permutations and key sort.
        copies += cells + edges + 4 * len(key) + query.shape[1]
        if key.dtype == torch.float32:
            copies += (key.numel() + 1) // 2
    if edges < 4096 or not cells or cells > 4 * edges or cells + copies > edges * width:
        return
    from ..backend_precision import full_precision_matmul
    from .triton_support import is_batched

    if (query.dtype != key.dtype or query.dtype not in (torch.float32, torch.float64)
            or not allow_eager_kernels() or torch.is_autocast_enabled("cpu")
            or torch._C._are_functorch_transforms_active()
            or torch.are_deterministic_algorithms_enabled() or not full_precision_matmul()
            or getattr(torch.autograd.forward_ad, "_current_level", -1) >= 0
            or any(type(t) not in (Tensor, nn.Parameter) or t.device.type != "cpu" or t.layout != torch.strided
                   for t in (query, key, receiver, sender))
            or is_batched(query, key, receiver, sender) or receiver.min() < 0 or sender.min() < 0):
        return
    if groups is not None and (
            type(groups) is not Tensor or groups.device.type != "cpu" or groups.layout != torch.strided
            or groups.dtype != torch.long or groups.shape != (len(key),) or groups.min() < 0
            or query.ndim != 3 or groups.max() >= query.shape[1] or key.shape != (len(query), width)
            or receiver.max() >= len(query) or sender.max() >= len(key)
            or receiver.shape != (edges,) or sender.shape != (edges,)
            or any(i.dtype not in (torch.int32, torch.int64) for i in (receiver, sender))):
        return
    # An unused NaN would propagate into dense VJPs even with a zero
    # cotangent. Also avoid changing the overflow behavior of edge dots.
    qmin, qmax = map(float, torch.aminmax(query.detach()))
    kmin, kmax = map(float, torch.aminmax(key.detach()))
    peak = max(-qmin, qmax) * max(-kmin, kmax)
    info = torch.finfo(query.dtype)
    if not peak <= info.max / (2 * width):
        return
    # If positive and negative terms sum to P and -N, the absolute
    # sum is |P-N| + 2 min(P,N). Bound both signs to screen out dots
    # at risk of losing half the working precision to cancellation.
    positive = max(0., qmin * kmin, qmax * kmax)
    negative = max(0., -qmin * kmax, -qmax * kmin)
    condition = max(1., 2 * width * min(positive, negative))
    if width * info.eps * condition > math.sqrt(info.eps) / 2:
        return
    # This screen covers the dot, not cancellation in its cotangent.
    # A layer can request this order only after comparing derivatives.
    workspace = 8 * (cells + copies + (edges if query.dtype == torch.float32 else 0))
    if not trial.choose(query, key, receiver, sender, workspace):
        return
    # The VJP can run under a different autocast policy from the forward.
    # Like the gathered operands, keep independent values for a delayed
    # VJP even if a caller updates the original FP64 banks in-place.
    if groups is None:
        left = query.to(dtype=torch.float64, copy=True)
        right = key.to(dtype=torch.float64, copy=True)
        matrix = left @ right.T
        result = matrix[receiver, sender, None].to(query.dtype)
    else:
        # Q[i, group[j]] dot K[j]. Sort only the key rows. Group order
        # may change at every invocation, including same-size replays.
        order = groups.argsort(stable=True)
        sizes = groups.bincount(minlength=query.shape[1]).tolist()
        left = query.transpose(0, 1).to(dtype=torch.float64, copy=True, memory_format=torch.contiguous_format)
        right = key.index_select(0, order).to(torch.float64)
        blocks = [x @ y.T for x, y in zip(left.unbind(), right.split(sizes), strict=True)]
        matrix = torch.cat(blocks, dim=1)
        indices = order.argsort().index_select(0, sender).add_(receiver, alpha=len(key))
        result = matrix.reshape(-1).index_select(0, indices)[:, None].to(query.dtype)
    trial.used = True
    return result


def sparse_head_dot(
    query: Tensor, key: Tensor, receiver: Tensor, sender: Tensor, heads: int, *,
    gate: Tensor | None = None, scale: float = 1.0, optimize: bool = True, table=None, trial=None,
) -> Tensor:
    """Score pairs drawn from two node banks, optionally using an existing padded table."""
    if query.ndim != 2 or key.ndim != 2 or query.shape[1] != key.shape[1]:
        raise ValueError("Queries and keys must be matrices of equal width")
    if query.device != key.device or (gate is not None and gate.device != query.device):
        raise ValueError("Queries, keys and gates must be on the same device")
    _check_index(receiver, sender.numel())
    _check_index(sender, receiver.numel())
    if gate is not None and gate.shape != (receiver.numel(), heads):
        raise ValueError("Expected one score gate per edge and head")
    dim = _channels(query, heads)
    if optimize and table is not None:
        from ..equivariant.kernels import sparse_qk

        if gate is None:
            gate = query.new_ones((receiver.numel(), heads))
        index = _padded_index(table, key.shape[0], query.shape[0], receiver.numel(), query.device)
        padded = sparse_qk(query.unflatten(-1, (heads, dim)), key.unflatten(-1, (heads, dim)),
                           index, table.pad(gate), scale=scale)
        return padded.flatten(0, 1).index_select(0, table.slots)
    logits = None
    if (trial is not None and optimize and heads == 1 and query.device.type == "cpu"
            and not torch.jit.is_scripting() and not torch.jit.is_tracing() and not torch.compiler.is_compiling()):
        logits = _dense_cpu_scores(query, key, receiver, sender, trial)
    if logits is None:
        logits = _coo(query, key, receiver, sender, heads, dot=True, optimize=optimize)
    if gate is not None:
        logits = logits * gate
    return logits * scale if scale != 1.0 else logits


def sparse_weighted_sum(
    weights: Tensor, values: Tensor, receiver: Tensor, sender: Tensor, num_nodes: int, *,
    optimize: bool = True, table=None,
) -> Tensor:
    """Gather node values, apply head weights, then sum at each receiver."""
    _check_index(receiver, sender.numel())
    _check_index(sender, receiver.numel())
    dim = _check_weights(weights, values, receiver.numel())
    if optimize and table is not None:
        from ..equivariant.kernels import sparse_v_agg

        heads = weights.shape[1]
        # Existing padded kernels store heads on the innermost axis.
        source = values.unflatten(-1, (heads, dim)).transpose(-2, -1).flatten(1, -2)
        index = _padded_index(table, values.shape[0], num_nodes, receiver.numel(), values.device)
        result = sparse_v_agg(source, table.pad(weights), index)
        result = result.reshape(num_nodes, *values.shape[1:-1], dim, heads)
        return result.transpose(-2, -1).flatten(-2)
    return _coo(weights, values, receiver, sender, num_nodes, dot=False, optimize=optimize)
