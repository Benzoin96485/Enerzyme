"""Sparse operations for a fixed graph in receiver order.

Construct the two CSR indices once, before recording a CUDA graph. A layout
never reorders the edge state. The optional CUDA backend is for frozen
FP32 models with a single coordinate derivative. Native PyTorch operations
support force training, CPU, and other dtypes.
"""

import torch
from torch.nn import functional as F

from ..graph import receiver_csr
from ..nn.field_norm import mixed_rms
from .attention import head_dot, sparse_head_dot, sparse_weighted_sum


def edge_swiglu(graph, gate, value, left_gate, right_gate, left_value, right_value):
    """Gather node terms into the two branches of an edge SwiGLU."""
    g = gate + graph.left(left_gate) + graph.right(right_gate)
    if left_value is not None:
        value = value + graph.left(left_value)
    return F.silu(g) * (value + graph.right(right_value))


def anchored_weights(
    graph, scores, bias, distance, envelope, decay, anchor, *, cap=8.0, anchor_cap=4.0
):
    """Normalize per-head edge scores with positive, learned on-site mass."""
    logits = cap * torch.tanh((scores + bias) / cap) - distance[:, None] * decay
    numerator = envelope[:, None] * logits.exp()
    mass = (anchor_cap * torch.tanh(anchor / anchor_cap)).exp()
    return numerator / graph.left(mass + graph.sum(numerator))


def head_columns(widths, heads, device=None):
    """Repeat the head ordering separately within each packed feature bank."""
    if heads <= 0 or not widths or any(n <= 0 or n % heads for n in widths):
        raise ValueError("each feature bank must divide evenly into heads")
    ids = torch.arange(heads, device=device)
    return torch.cat([ids.repeat_interleave(n // heads) for n in widths])


class FrozenCSR:
    """Index both orientations while leaving every edge tensor in its input order."""

    def __init__(self, i, j, size, *, triton=False, allow_unsorted=False):
        if (
            i.ndim != 1
            or j.shape != i.shape
            or size < 0
            or i.device != j.device
            or i.dtype not in (torch.long, torch.int32)
            or j.dtype != i.dtype
        ):
            raise ValueError("expected equally sized integer edge indices")
        unsorted = bool((i[1:] < i[:-1]).any())
        if i.numel() and (
            (unsorted and not allow_unsorted)
            or i.min() < 0
            or i.max() >= size
            or j.min() < 0
            or j.max() >= size
        ):
            raise ValueError("expected valid node indices in receiver order")
        # Both advanced indexing and raw pointers can miss the negative
        # bit of an already contiguous integer view.
        self.i = i.long().contiguous().resolve_neg()
        self.j = j.long().contiguous().resolve_neg()
        self.size = size
        self.perm = None
        if unsorted:
            _, self.offsets, self.perm = receiver_csr(self.i, size)
        else:
            self.offsets = torch.searchsorted(
                self.i, torch.arange(size + 1, device=i.device)
            )
        _, self.reverse_offsets, self.reverse_perm = receiver_csr(self.j, size)
        self.backend = None
        if triton:
            if not i.is_cuda:
                raise ValueError("Triton CSR requires CUDA indices")
            from . import _csr_cuda

            self.backend = _csr_cuda

    def use_triton(self, *values, atomic=False, tuples=False):
        """Check the execution mode at dispatch, even for a prebuilt layout."""
        if self.backend is None or not self.i.numel():
            return False
        if any(
            x.device != self.i.device or x.dtype != torch.float32
            for x in values
            if x is not None
        ):
            raise ValueError("expected FP32 inputs on the CSR device")
        if tuples and not self.backend.DEVICE_TUPLES:
            return False
        return not (atomic and torch.are_deterministic_algorithms_enabled())

    def left(self, x):
        return x.index_select(0, self.i)

    def right(self, x):
        return x.index_select(0, self.j)

    def sum(self, values):
        if values.shape[0] != len(self.i):
            raise ValueError("expected one value per edge")
        if self.use_triton(values) and values.numel():
            return self.backend.SegmentSum.apply(values, self)
        return values.new_zeros((self.size, *values.shape[1:])).index_add(
            0, self.i, values
        )

    def swiglu(self, gate, value, gi, gj, vi, vj):
        if (
            gate.ndim != 2
            or gate.shape[0] != len(self.i)
            or gate.shape != value.shape
            or not gate.size(1)
            or any(
                x.shape != (self.size, gate.size(1))
                for x in (gi, gj, vj) + (() if vi is None else (vi,))
            )
        ):
            raise ValueError("expected edge and node matrices of the same width")
        if self.use_triton(gate, value, gi, gj, vi, vj):
            return self.backend.EdgeSwiGLU.apply(gate, value, gi, gj, vi, vj, self)
        return edge_swiglu(self, gate, value, gi, gj, vi, vj)

    def head_dot(self, query, key, heads, *, features=None):
        if (
            query.ndim != 2
            or query.size(0) != self.size
            or key.shape != query.shape
            or heads <= 0
            or not query.size(1)
            or query.size(1) % heads
        ):
            raise ValueError("expected node queries and keys divisible into heads")
        width = query.size(1) // heads
        if features is not None and features.shape != (len(self.i), query.size(1)):
            raise ValueError("expected one full channel filter per edge")
        if self.use_triton(query, key, features) and heads <= 16 and width <= 1024:
            return self.backend.HeadDot.apply(
                query.unflatten(-1, (heads, width)),
                key.unflatten(-1, (heads, width)),
                self,
                None if features is None else features.contiguous(),
            )
        if features is not None:
            return head_dot(self.left(query) * self.right(key), features, heads)
        return sparse_head_dot(query, key, self.i, self.j, heads, optimize=False)

    def weighted_sum(self, weights, values):
        """Sum head-weighted sender values with one scalar per edge and head."""
        if (
            weights.ndim != 2
            or len(weights) != len(self.i)
            or not weights.size(1)
            or values.ndim < 2
            or len(values) != self.size
            or not values.size(-1)
            or values.size(-1) % weights.size(1)
        ):
            raise ValueError("expected corresponding edge weights and node value heads")
        heads = weights.size(1)
        width = values.size(-1) // heads
        if (
            values.ndim == 2
            and heads <= 16
            and width <= 1024
            and self.use_triton(weights, values)
        ):
            return self.backend.WeightedSum.apply(
                weights, values.unflatten(-1, (heads, width)), self
            ).flatten(-2)
        return sparse_weighted_sum(
            weights, values, self.i, self.j, self.size, optimize=False
        )

    def rms(self, x, weight, eps, mix):
        """Normalize all components in a row with one scale per last-axis channel."""
        if x.ndim < 2 or weight.shape != x.shape[-1:] or not 0 <= mix <= 1:
            raise ValueError("expected a channel scale and mix in [0, 1]")
        if (
            self.use_triton(x, weight)
            and x.numel()
            and x.numel() <= x.size(0) * 1024
            and not weight.requires_grad
        ):
            return self.backend.FrozenRMS.apply(x, weight.contiguous(), eps, mix)
        return mixed_rms(x, weight, eps, mix)


class HeadBanks:
    """Pack arbitrary feature groups, restarting head numbering within every field."""

    def __init__(self, groups, heads, device=None):
        self.widths = tuple(map(sum, groups))
        if not self.widths or min(self.widths) < 1:
            raise ValueError("expected nonempty groups of channels")
        self.heads = heads
        self.columns = head_columns(
            [width for group in groups for width in group], heads, device
        )

    def scale(self, raw, weights, *, triton=False):
        if (
            raw.shape != (weights.size(0), sum(self.widths))
            or weights.shape != (raw.size(0), self.heads)
            or raw.device != weights.device
            or self.columns.device != raw.device
        ):
            raise ValueError(
                "expected one row per edge with the declared widths and heads"
            )
        if (
            triton
            and raw.is_cuda
            and raw.dtype == weights.dtype == torch.float32
            and raw.size(0)
            and len(self.widths) == 3
            and raw.size(1) <= 1024
            and self.heads <= 16
        ):
            from ._csr_cuda import ScaleBanks

            return ScaleBanks.apply(raw, weights, self.columns, self.widths)
        return (raw * weights.index_select(1, self.columns)).split(self.widths, -1)
