"""SO3LR-style charge / spin embedding (Unke et al., Nat. Commun. 2021).

Architecture-agnostic pre-core layer used by SO3LR stacks. Distinct from
SpookyNet :class:`ElectronicEmbedding`.
"""

from __future__ import annotations

from typing import Callable, Literal, Optional

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.nn import Linear, Module, Parameter, Sequential, SiLU
from ..mp.backend_precision import full_precision_matmul
from ..mp.nn.guards import can_inline
from ..mp.ops import batch_size_from_counts, one_hot, scatter_sum

from . import BaseFFLayer


class ChargeSpinEmbeddingLayer(BaseFFLayer):
    """Graph-level charge or spin → per-atom embedding (SO3LR / SpookyNet paper).

    Expects Enerzyme fields:
    - ``Q``: total molecular charge (when ``attribute='charge'``)
    - ``S``: unpaired-electron count / multiplicity−1 (when ``attribute='spin'``)

    Outputs ``charge_embedding`` or ``spin_embedding`` for
    :class:`GatherAtomEmbedding`.
    """

    def __init__(
        self,
        dim_embedding: int,
        max_Za: int = 118,
        attribute: Literal["charge", "spin"] = "charge",
        activation_fn: Optional[Callable[[], Module]] = None,
    ) -> None:
        if attribute not in {"charge", "spin"}:
            raise ValueError("attribute must be 'charge' or 'spin'")
        input_fields = {"Za", "batch_seg", "N", "Q" if attribute == "charge" else "S"}
        output_field = f"{attribute}_embedding"
        super().__init__(input_fields=input_fields, output_fields={output_field})
        self.attribute = attribute
        self.dim_embedding = dim_embedding
        self.max_Za = max_Za
        # So3krates-torch / SO3LR: z_table = [1..num_elements], one-hot index = Za - 1.
        self.num_elements = max_Za
        act = SiLU if activation_fn is None else activation_fn

        self.Wq = Linear(self.num_elements, dim_embedding, bias=False)
        self.Wk = Parameter(torch.empty(2, dim_embedding))
        self.Wv = Parameter(torch.empty(2, dim_embedding))
        self.sqrt_dim = dim_embedding ** 0.5
        self.mlp = Sequential(
            act(),
            Linear(dim_embedding, dim_embedding, bias=False),
            act(),
            Linear(dim_embedding, dim_embedding, bias=False),
        )
        self.reset_parameters()
        self.reset_field_name(**{output_field: output_field})

    def reset_parameters(self) -> None:
        std = 1.0 / (self.Wq.out_features ** 0.5)
        torch.nn.init.normal_(self.Wq.weight, mean=0.0, std=std)
        std_k = 1.0 / (self.Wk.size(1) ** 0.5)
        torch.nn.init.normal_(self.Wk, mean=0.0, std=std_k)
        torch.nn.init.normal_(self.Wv, mean=0.0, std=std_k)
        for m in self.mlp:
            if isinstance(m, Linear):
                std_m = 1.0 / (m.in_features ** 0.5)
                torch.nn.init.normal_(m.weight, mean=0.0, std=std_m)

    def _embed(self, Za: Tensor, psi: Optional[Tensor], batch_seg: Optional[Tensor], counts=None) -> Tensor:
        if batch_seg is None:
            batch_seg = torch.zeros(Za.shape[0], dtype=torch.long, device=Za.device)
        if psi is None:
            size = batch_size_from_counts(counts)
            if size is None:
                size = int(batch_seg.max()) + 1 if batch_seg.numel() else 1
            psi = self.Wq.weight.new_zeros(size, device=Za.device)
        else:
            psi = psi.to(dtype=self.Wq.weight.dtype)
        # Index 0 ↔ Z=1 (H), matching So3krates-torch AtomicNumberTable([1..N]).
        z_idx = (Za.long() - 1).clamp(min=0, max=self.num_elements - 1)
        # Use the second row only for negative totals. Floor division by
        # infinity can round a negative value to -0 in compiled kernels.
        idx = (psi < 0).long()
        single = psi.ndim == 1 and psi.shape[0] == 1
        if (psi.ndim == 1 and Za.ndim == 1 and type(self.Wq) is Linear
                and self.Wq.bias is None and can_inline(self.Wq)
                and psi.dtype in (torch.float32, torch.float64)
                and not torch.is_autocast_enabled(psi.device.type)
                and (psi.dtype == torch.float64 or full_precision_matmul())):
            # Each query is exactly one column of Wq. Contract both sign keys
            # against those columns once, retaining the graph for training.
            table = self.Wk @ self.Wq.weight
            if (len(psi) > 0 and len(Za) >= 4 * self.num_elements * len(psi)
                    and (not single or Za.device.type == "cpu")
                    and type(self.mlp) is Sequential and can_inline(self.mlp)
                    and all(type(m) in (SiLU, Linear) and can_inline(m) for m in self.mlp)):
                # Within a graph every atom of the same species has identical
                # attention and state. Keep multiplicities in the denominator.
                # A single CUDA graph is faster with the broadcast below.
                y = F.softplus(table[idx] / self.sqrt_dim)
                denom = scatter_sum(y[batch_seg, z_idx], batch_seg, len(psi)) + 1e-6
                att = psi[:, None] * y / denom[:, None]
                state = att[..., None] * self.Wv[idx][:, None]
                return (state + self.mlp(state))[batch_seg, z_idx]
            rows = idx if single else idx[batch_seg]
            y = F.softplus(table[rows, z_idx] / self.sqrt_dim)
            v = self.Wv[rows]
        else:
            # In autocast the original linear only rounds the query.
            q = self.Wq(one_hot(z_idx, self.num_elements, psi.dtype))
            rows = idx[batch_seg]
            y = F.softplus((q * self.Wk[rows]).sum(dim=-1) / self.sqrt_dim)
            v = self.Wv[rows]
        denom = scatter_sum(y, batch_seg, psi.shape[0]) + 1e-6
        if single:
            att = psi * y / denom
        else:
            att = psi[batch_seg] * y / denom[batch_seg]
        v_att = att[:, None] * v
        return v_att + self.mlp(v_att)

    def get_output(
        self,
        Za: Tensor,
        batch_seg: Optional[Tensor] = None,
        Q: Optional[Tensor] = None,
        S: Optional[Tensor] = None,
        N=None,
    ):
        psi = Q if self.attribute == "charge" else S
        emb = self._embed(Za, psi, batch_seg, N)
        return {f"{self.attribute}_embedding": emb}


class AtomicStateEmbeddingLayer(BaseFFLayer):
    """Element lookup and linear conditioning on Q/N and S/N.

    Optionally project a separate chemical embedding and include extensive
    charge/spin features. Downstream blocks can reuse the graph statistics.
    """

    def __init__(self, dim_embedding: int, max_Za: int, chemical_width: Optional[int] = None,
                 include_totals: bool = False):
        super().__init__({"Za", "batch_seg", "N", "Q", "S"},
                         {"atom_embedding", "element_embedding", "graph_state", "electronic_state"})
        self.element = torch.nn.Embedding(max_Za + 1, chemical_width or dim_embedding)
        torch.nn.init.normal_(self.element.weight, std=0.32)
        self.project = Linear(chemical_width, dim_embedding) if chemical_width else torch.nn.Identity()
        self.include_totals = include_totals
        self.condition = Linear(4 if include_totals else 2, dim_embedding, bias=False)

    def get_output(self, Za, batch_seg=None, N=None, Q=None, S=None):
        chem = self.element(Za.long())
        batch = torch.zeros_like(Za, dtype=torch.long) if batch_seg is None else batch_seg.long()
        size = batch_size_from_counts(N)
        if size is None:
            size = Q.numel() if Q is not None else S.numel() if S is not None else None
        counts = scatter_sum(chem.new_ones(len(Za)), batch, size).clamp_min(1)
        totals = torch.stack([torch.zeros_like(counts) if x is None else x.to(chem).reshape_as(counts)
                              for x in (Q, S)], -1)
        density = totals / counts[:, None]
        state = torch.cat((density, 0.25 * totals), -1)
        shift = self.condition(state if self.include_totals else density)
        return {"atom_embedding": self.project(chem) + shift[batch], "element_embedding": chem,
                "graph_state": torch.cat((totals, counts.log1p()[:, None]), -1),
                "electronic_state": state[batch]}
