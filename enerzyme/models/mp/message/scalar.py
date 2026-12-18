"""Invariant continuous-filter messages (SchNet, PhysNet, SpookyNet s-channel, PaiNN scalar path)."""

from __future__ import annotations

from typing import Callable, Optional

import torch
from torch import Tensor, nn

from ..block import BlockState
from ..graph import GraphContext
from ..nn.activation import ShiftedSoftplus
from ..nn.guards import can_inline
from ..nn.md_kernels import md_cuda_enabled


def large_md_filter(weight: Tensor, min_bytes: int = 8 * 1024 * 1024) -> bool:
    # On small graphs native indexing is cheaper than a custom kernel launch.
    return (weight.is_cuda and not torch.compiler.is_compiling() and weight.ndim == 2
            and weight.numel() * weight.element_size() >= min_bytes
            and md_cuda_enabled(weight))


@torch.jit.unused
def md_filtered_sender(x, weight, sender, envelope=None, *, wrap=False, receiver=None):
    from .filtered_sender import filtered_sender
    return filtered_sender(x, weight, sender, envelope, wrap=wrap, receiver=receiver)


class FilterMessage(nn.Module):
    """``m_ij = pre(x)[sender] * (filter(rbf_ij) * envelope(d_ij))``.

    ``filter`` maps the radial basis to feature space, ``pre`` transforms the
    sender features before gathering, and ``envelope(dist)`` multiplies the
    filter row-wise. The filter is formed before the product with the gathered
    features so the association order matches PyG's CFConv.
    """

    @property
    def precision_projections(self):
        return ("pre",) if self.pre is not None else ()

    @property
    def precision_fields(self):
        return ("rbf", "dist") if self.envelope is not None else ("rbf",)

    def __init__(
        self,
        filter: nn.Module,
        pre: Optional[nn.Module] = None,
        envelope: Optional[Callable[[Tensor], Tensor]] = None,
        edge_envelope: bool = False,
    ) -> None:
        super().__init__()
        self.filter = filter
        self.pre = pre
        if edge_envelope and envelope is not None:
            raise ValueError("choose one source for the edge envelope")
        self.edge_envelope = edge_envelope
        self.envelope = envelope

    def radial_projection(self):
        """Expose just the affine prefix of a pointwise filter."""
        net = self.filter
        if (type(self) is FilterMessage and type(net) is nn.Sequential and len(net) == 3
                and type(net[0]) is nn.Linear and type(net[1]) is ShiftedSoftplus and type(net[2]) is nn.Linear
                and can_inline(self) and all(can_inline(m) for m in net.modules())):
            return net[0]
        return None

    def forward(self, state: BlockState, ctx: GraphContext) -> Tensor:
        projected = None
        if not torch.compiler.is_compiling() and "_projection_group" in ctx.cache:
            first = self.radial_projection()
            if first is not None:
                projected = ctx.cache.get(("radial_projection", first))
        if projected is None:
            weight = self.filter(ctx.rbf)
        else:
            weight = self.filter[2](self.filter[1](projected))
        envelope = state.edge if self.edge_envelope else None
        if self.edge_envelope and envelope is None:
            raise ValueError("FilterMessage requires an edge envelope in BlockState.edge")
        if self.envelope is not None:
            envelope = self.envelope(ctx.dist).view(-1, 1)
        if not torch.jit.is_scripting() and not self.training and large_md_filter(weight):
            x = state.scalar if self.pre is None else self.pre(state.scalar)
            return md_filtered_sender(x, weight, ctx.sender, envelope)
        if envelope is not None:
            weight = weight * envelope
        x = state.scalar if self.pre is None else self.pre(state.scalar)
        # index_select backpropagates through index_add_; x[sender] would use the much slower accumulating index_put_ on CPU.
        return x.index_select(0, ctx.sender) * weight
