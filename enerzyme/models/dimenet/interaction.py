"""DimeNet embedding, residual, interaction, and atom-side RBF readout.

Directional message passing lives here. Property MLPs stay in shared
:class:`~enerzyme.models.layers.readout.HierachicalReadout`.
``DimeNetPP*`` blocks are the DimeNet++ Hadamard bottleneck (arXiv:2011.14115);
the bilinear blocks are original DimeNet.
"""

from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor
from torch.nn import Module, ModuleList, Parameter

from ..mp.nn.activation import ACTIVATION_KEY_TYPE, ACTIVATION_PARAM_TYPE
from ..mp.nn.mlp import DenseLayer
from ..mp.nn.pair import bilinear
from ..mp.ops import gather_sender, scatter_sum
from .grouped import grouped_message


_SWISH_PARAMS: ACTIVATION_PARAM_TYPE = {
    "dim_feature": 1,
    "initial_alpha": 1.0,
    "initial_beta": 1.0,
    "learnable": False,
}


def _act_params(
    activation_params: Optional[ACTIVATION_PARAM_TYPE],
) -> ACTIVATION_PARAM_TYPE:
    return dict(_SWISH_PARAMS if not activation_params else activation_params)


def _project_rbf(layer: DenseLayer, rbf: Tensor, projected: Optional[Tensor]) -> Tensor:
    """Reuse the first linear map on the graph basis when a layer plan supplied it."""
    return layer(rbf) if projected is None else projected


class DimeNetResidualLayer(Module):
    """Official residual: ``x + Dense_act(Dense_act(x))`` (Glorot-orthogonal)."""

    def __init__(
        self,
        dim_embedding: int,
        activation_fn: ACTIVATION_KEY_TYPE = "swish",
        activation_params: Optional[ACTIVATION_PARAM_TYPE] = None,
    ) -> None:
        super().__init__()
        params = _act_params(activation_params)
        self.dense1 = DenseLayer(
            dim_embedding,
            dim_embedding,
            activation_fn=activation_fn,
            activation_params=params,
            initial_weight="semi_orthogonal_glorot",
        )
        self.dense2 = DenseLayer(
            dim_embedding,
            dim_embedding,
            activation_fn=activation_fn,
            activation_params=params,
            initial_weight="semi_orthogonal_glorot",
        )

    def forward(self, x: Tensor) -> Tensor:
        return x + self.dense2(self.dense1(x))


class DimeNetEmbeddingBlock(Module):
    """Initial directed messages from pre-core atom embeddings and RBF.

    Official concat is ``[h_i || h_j || Dense(rbf)]`` (receiver, sender), which
    differs from the paper's ``[h_j || h_i || e]`` typesetting.
    """

    def __init__(
        self,
        dim_embedding: int,
        num_rbf: int,
        activation_fn: ACTIVATION_KEY_TYPE = "swish",
        activation_params: Optional[ACTIVATION_PARAM_TYPE] = None,
    ) -> None:
        super().__init__()
        params = _act_params(activation_params)
        self.dense_rbf = DenseLayer(
            num_rbf,
            dim_embedding,
            activation_fn=activation_fn,
            activation_params=params,
            initial_weight="semi_orthogonal_glorot",
        )
        self.dense = DenseLayer(
            3 * dim_embedding,
            dim_embedding,
            activation_fn=activation_fn,
            activation_params=params,
            initial_weight="semi_orthogonal_glorot",
        )

    def forward(
        self,
        atom_embedding: Tensor,
        rbf: Tensor,
        idx_i: Tensor,
        idx_j: Tensor,
    ) -> Tensor:
        rbf_h = self.dense_rbf(rbf)
        return self.dense(
            torch.cat(
                [gather_sender(atom_embedding, idx_i), gather_sender(atom_embedding, idx_j), rbf_h], dim=-1
            )
        )


class DimeNetInteractionBlock(Module):
    """Original DimeNet interaction (bilinear SBF, not DimeNet++ Hadamard)."""

    def __init__(
        self,
        dim_embedding: int,
        num_bilinear: int,
        num_sbf: int,
        num_rbf: int,
        num_before_skip: int = 1,
        num_after_skip: int = 2,
        activation_fn: ACTIVATION_KEY_TYPE = "swish",
        activation_params: Optional[ACTIVATION_PARAM_TYPE] = None,
    ) -> None:
        super().__init__()
        params = _act_params(activation_params)
        self.dense_rbf = DenseLayer(
            num_rbf,
            dim_embedding,
            use_bias=False,
            initial_weight="semi_orthogonal_glorot",
        )
        self.dense_sbf = DenseLayer(
            num_sbf,
            num_bilinear,
            use_bias=False,
            initial_weight="semi_orthogonal_glorot",
        )
        self.dense_ji = DenseLayer(
            dim_embedding,
            dim_embedding,
            activation_fn=activation_fn,
            activation_params=params,
            initial_weight="semi_orthogonal_glorot",
        )
        self.dense_kj = DenseLayer(
            dim_embedding,
            dim_embedding,
            activation_fn=activation_fn,
            activation_params=params,
            initial_weight="semi_orthogonal_glorot",
        )
        self.W = Parameter(torch.empty(dim_embedding, num_bilinear, dim_embedding))
        torch.nn.init.normal_(self.W, mean=0.0, std=2.0 / dim_embedding)
        self.layers_before_skip = ModuleList(
            [
                DimeNetResidualLayer(dim_embedding, activation_fn, params)
                for _ in range(num_before_skip)
            ]
        )
        self.final_before_skip = DenseLayer(
            dim_embedding,
            dim_embedding,
            activation_fn=activation_fn,
            activation_params=params,
            initial_weight="semi_orthogonal_glorot",
        )
        self.layers_after_skip = ModuleList(
            [
                DimeNetResidualLayer(dim_embedding, activation_fn, params)
                for _ in range(num_after_skip)
            ]
        )

    def forward(
        self,
        x: Tensor,
        rbf: Tensor,
        sbf: Optional[Tensor] = None,
        idx_kj: Optional[Tensor] = None,
        idx_ji: Optional[Tensor] = None,
        *, grouped=None, projected_rbf: Optional[Tensor] = None,
    ) -> Tensor:
        rbf_h = _project_rbf(self.dense_rbf, rbf, projected_rbf)
        sbf_h = self.dense_sbf(sbf) if grouped is None else None
        x_ji = self.dense_ji(x)
        x_kj = self.dense_kj(x) * rbf_h
        if grouped is not None:
            x_kj_sum = grouped_message(x_kj, grouped, self.dense_sbf.weight, self.W)
        elif idx_kj.numel() == 0:
            x_kj_sum = x.new_zeros(x.shape)
        else:
            # One incoming edge table, unlike an atom pair with two endpoint
            # gradients. Preserve row-wise accumulation in the mixed backward.
            x_kj = bilinear(sbf_h, x_kj.index_select(0, idx_kj), self.W)
            x_kj_sum = scatter_sum(x_kj, idx_ji, x.shape[0])
        hidden = x_ji + x_kj_sum
        for layer in self.layers_before_skip:
            hidden = layer(hidden)
        hidden = self.final_before_skip(hidden) + x
        for layer in self.layers_after_skip:
            hidden = layer(hidden)
        return hidden


class DimeNetAtomReadout(Module):
    """RBF-gated scatter of messages onto atoms (output-block first half)."""

    def __init__(self, num_rbf: int, dim_embedding: int) -> None:
        super().__init__()
        self.dense_rbf = DenseLayer(
            num_rbf,
            dim_embedding,
            use_bias=False,
            initial_weight="semi_orthogonal_glorot",
        )

    def forward(
        self,
        messages: Tensor,
        rbf: Tensor,
        idx_i: Tensor,
        num_nodes: int,
        *, projected_rbf: Optional[Tensor] = None,
    ) -> Tensor:
        gated = _project_rbf(self.dense_rbf, rbf, projected_rbf) * messages
        return scatter_sum(gated, idx_i, num_nodes)


class DimeNetPPInteractionBlock(Module):
    """DimeNet++ interaction: Hadamard basis products and a down/up bottleneck.

    Matches ``InteractionPPBlock`` in PyG / ``gasteigerjo/dimenet``. The radial
    filter and the Swish down-projection run on every edge; triplets are
    gathered only for the spherical Hadamard product, the scatter, and the
    up-projection. Basis projections are bias-free and linear.
    """

    def __init__(
        self,
        dim_embedding: int,
        num_rbf: int,
        num_sbf: int,
        int_emb_size: int,
        basis_emb_size: int,
        num_before_skip: int,
        num_after_skip: int,
        activation_fn: ACTIVATION_KEY_TYPE = "swish",
        activation_params: Optional[ACTIVATION_PARAM_TYPE] = None,
    ) -> None:
        super().__init__()
        params = _act_params(activation_params)
        linear = dict(use_bias=False, initial_weight="semi_orthogonal_glorot")
        activated = dict(
            activation_fn=activation_fn,
            activation_params=params,
            initial_weight="semi_orthogonal_glorot",
        )
        self.dense_rbf1 = DenseLayer(num_rbf, basis_emb_size, **linear)
        self.dense_rbf2 = DenseLayer(basis_emb_size, dim_embedding, **linear)
        self.dense_sbf1 = DenseLayer(num_sbf, basis_emb_size, **linear)
        self.dense_sbf2 = DenseLayer(basis_emb_size, int_emb_size, **linear)
        self.dense_ji = DenseLayer(dim_embedding, dim_embedding, **activated)
        self.dense_kj = DenseLayer(dim_embedding, dim_embedding, **activated)
        self.down = DenseLayer(
            dim_embedding, int_emb_size, use_bias=False, **activated
        )
        self.up = DenseLayer(
            int_emb_size, dim_embedding, use_bias=False, **activated
        )
        self.layers_before_skip = ModuleList(
            [
                DimeNetResidualLayer(dim_embedding, activation_fn, params)
                for _ in range(num_before_skip)
            ]
        )
        self.final_before_skip = DenseLayer(dim_embedding, dim_embedding, **activated)
        self.layers_after_skip = ModuleList(
            [
                DimeNetResidualLayer(dim_embedding, activation_fn, params)
                for _ in range(num_after_skip)
            ]
        )

    def forward(
        self,
        x: Tensor,
        rbf: Tensor,
        sbf: Optional[Tensor] = None,
        idx_kj: Optional[Tensor] = None,
        idx_ji: Optional[Tensor] = None,
        *, grouped=None, projected_rbf: Optional[Tensor] = None,
    ) -> Tensor:
        x_ji = self.dense_ji(x)
        rbf_h = self.dense_rbf2(_project_rbf(self.dense_rbf1, rbf, projected_rbf))
        x_kj = self.down(self.dense_kj(x) * rbf_h)
        if grouped is not None:
            x_kj_sum = grouped_message(x_kj, grouped, self.dense_sbf1.weight, self.dense_sbf2.weight)
        elif idx_kj.numel() == 0:
            x_kj_sum = x.new_zeros(x.shape[0], x_kj.shape[-1])
        else:
            sbf_h = self.dense_sbf2(self.dense_sbf1(sbf))
            x_kj_sum = scatter_sum(x_kj.index_select(0, idx_kj) * sbf_h, idx_ji, x.shape[0])
        hidden = x_ji + self.up(x_kj_sum)
        for layer in self.layers_before_skip:
            hidden = layer(hidden)
        hidden = self.final_before_skip(hidden) + x
        for layer in self.layers_after_skip:
            hidden = layer(hidden)
        return hidden


class DimeNetPPAtomReadout(Module):
    """RBF-gated atom scatter plus the bias-free DimeNet++ up-projection.

    Official ``OutputPPBlock`` maps ``emb_size → out_emb_size`` with no bias
    and no activation, then hands the wider features to the property MLP.
    That MLP is :class:`~enerzyme.models.layers.readout.HierachicalReadout`.
    """

    def __init__(
        self, num_rbf: int, dim_embedding: int, out_emb_size: int
    ) -> None:
        super().__init__()
        self.dim_embedding = dim_embedding
        self.out_emb_size = out_emb_size
        self.dense_rbf = DenseLayer(
            num_rbf,
            dim_embedding,
            use_bias=False,
            initial_weight="semi_orthogonal_glorot",
        )
        self.up = DenseLayer(
            dim_embedding,
            out_emb_size,
            use_bias=False,
            initial_weight="semi_orthogonal_glorot",
        )

    def forward(
        self,
        messages: Tensor,
        rbf: Tensor,
        idx_i: Tensor,
        num_nodes: int,
        *, projected_rbf: Optional[Tensor] = None,
    ) -> Tensor:
        if messages.shape[0] == 0:
            hidden = messages.new_zeros(num_nodes, self.dim_embedding)
        else:
            gated = _project_rbf(self.dense_rbf, rbf, projected_rbf) * messages
            hidden = scatter_sum(gated, idx_i, num_nodes)
        return self.up(hidden)
