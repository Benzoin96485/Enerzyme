from typing import Optional, Union
import numpy as np
import torch
from torch import Tensor
from torch.nn import Dropout, Parameter
from ..mp.block import BlockState
from ..mp.graph import GraphContext
from ..mp.ops import scatter_sum
from ..mp.message.scalar import large_md_filter, md_filtered_sender
from ..mp.nn.activation import ACTIVATION_KEY_TYPE, ACTIVATION_PARAM_TYPE
from ..mp.nn.guards import can_inline
from ..mp.nn.mlp import DenseLayer as _DenseLayer
from ..mp.nn.mlp import ResidualStack as _ResidualStack
from ..mp.nn.mlp import INITIAL_WEIGHT_TYPE, INITIAL_BIAS_TYPE, NeuronLayer, ResidualMLP


DEFAULT_TYPE = Optional[Union[Tensor, np.ndarray, str]]


def weight_default(initial_weight: DEFAULT_TYPE=None) -> INITIAL_WEIGHT_TYPE:
    return "semi_orthogonal_glorot" if initial_weight is None else initial_weight


def bias_default(initial_weight: DEFAULT_TYPE=None) -> INITIAL_BIAS_TYPE:
    return "zero" if initial_weight is None else initial_weight


def DenseLayer(
    dim_feature_in: int, 
    dim_feature_out: int, 
    activation_fn: Optional[ACTIVATION_KEY_TYPE]=None,
    activation_params: ACTIVATION_PARAM_TYPE=dict(),
    initial_weight: DEFAULT_TYPE=None,
    initial_bias: DEFAULT_TYPE=None,
    use_bias: bool=True
) -> _DenseLayer:
    return _DenseLayer(
        dim_feature_in=dim_feature_in,
        dim_feature_out=dim_feature_out,
        activation_fn=activation_fn,
        activation_params=activation_params,
        initial_weight=weight_default(initial_weight),
        initial_bias=bias_default(initial_bias),
        use_bias=use_bias
    )


def ResidualStack(
    dim_feature: int,
    num_residual: int,
    activation_fn: Optional[ACTIVATION_KEY_TYPE]=None,
    activation_params: ACTIVATION_PARAM_TYPE=dict(),
    initial_weight: Optional[Union[Tensor, np.ndarray]]=None,
    initial_bias: Optional[Union[Tensor, np.ndarray]]=None,
    use_bias: bool=True,
    dropout_rate: float=0.0
) -> _ResidualStack:
    default_initial_weight = weight_default(initial_weight)
    return _ResidualStack(
        dim_feature=dim_feature,
        num_residual=num_residual,
        activation_fn=activation_fn,
        activation_params=activation_params,
        initial_weight1=default_initial_weight,
        initial_weight2=default_initial_weight,
        initial_bias=bias_default(initial_bias),
        use_bias=use_bias,
        dropout_rate=dropout_rate
    )


class InteractionLayer(NeuronLayer):
    def __str__(self) -> str:
         return "Interaction layer: " + super().__str__()
    
    def __init__(
        self, num_rbf, dim_embedding, num_residual, 
        activation_fn: Optional[ACTIVATION_KEY_TYPE]=None, 
        activation_params: ACTIVATION_PARAM_TYPE=dict(),
        dropout_rate=0.0) -> None:
        super().__init__(num_rbf, dim_embedding, activation_fn, activation_params)
        self.dropout = Dropout(dropout_rate)
        #transforms radial basis functions to feature space
        self.k2f = DenseLayer(num_rbf, dim_embedding, initial_weight="zero", use_bias=False)
        #rearrange feature vectors for computing the "message"
        self.dense_i = DenseLayer(dim_embedding, dim_embedding, activation_fn, activation_params) # central atoms
        self.dense_j = DenseLayer(dim_embedding, dim_embedding, activation_fn, activation_params) # neighbouring atoms
        #for performing residual transformation on the "message"
        self.residual_stack = ResidualStack(dim_embedding, num_residual, activation_fn, activation_params, dropout_rate=dropout_rate)
        #for performing the final update to the feature vectors
        self.dense = DenseLayer(dim_embedding, dim_embedding)
        self.u = Parameter(torch.ones([dim_embedding]))

    def forward(self, x: Tensor, rbf: Tensor, idx_i: Tensor, idx_j: Tensor) -> Tensor:
        return self._interact(x, rbf, idx_i, idx_j, None)

    def _interact(self, x: Tensor, rbf: Tensor, idx_i: Tensor, idx_j: Tensor,
                  projected: Optional[Tensor]) -> Tensor:
        #pre-activation
        if self.activation_fn is not None: 
            xa = self.dropout(self.activation_fn(x))
        else:
            xa = self.dropout(x)
        #calculate feature mask from radial basis functions
        g = self.k2f(rbf) if projected is None else projected
        #calculate contribution of neighbors and central atom
        xi = self.dense_i(xa)
        source = self.dense_j(xa)
        # Direct receiver sums pay off on larger radial filters than SchNet's enveloped messages.
        if (not torch.jit.is_scripting() and not self.training
                and large_md_filter(g, 64 * 1024 * 1024) and source.size(0) == xi.size(0)):
            xj = md_filtered_sender(source, g, idx_j, wrap=True, receiver=idx_i)
        else:
            xj = scatter_sum(g * source[idx_j], idx_i, xi.shape[0])
        #add contributions to get the "message" 
        m = xi + xj
        m = self.residual_stack(m)
        if self.activation_fn is not None: 
            m = self.activation_fn(m)
        x = self.u * x + self.dense(m)
        return x


class InteractionBlock(NeuronLayer):
    def __str__(self) -> str:
        return "Interaction Block: " + super().__str__()

    def __init__(
        self, num_rbf: int, dim_embedding: int, num_residual_atomic: int, num_residual_interaction: int, 
        activation_fn: ACTIVATION_KEY_TYPE=None, activation_params: ACTIVATION_PARAM_TYPE=dict(), dropout_rate: float=0.0
    ) -> None:
        super().__init__(num_rbf, dim_embedding)
        #interaction layer
        self.interaction = InteractionLayer(num_rbf, dim_embedding, num_residual_interaction, activation_fn=activation_fn, activation_params=activation_params, dropout_rate=dropout_rate)

        #residual layers
        self.residual_stack = ResidualStack(dim_embedding, num_residual_atomic, activation_fn, activation_params, dropout_rate=dropout_rate)

    def radial_projection(self) -> Optional[_DenseLayer]:
        """Expose only an uninstrumented linear map on the unmodified graph basis."""
        if type(self) is not InteractionBlock or type(self.interaction) is not InteractionLayer:
            return None
        layer = self.interaction.k2f
        if (type(layer) is _DenseLayer and layer.bias is None and layer.activation_fn is None
                and layer.shallow_ensemble_size == 1 and can_inline(self)
                and can_inline(self.interaction) and can_inline(layer)):
            return layer
        return None

    def forward(self, state: BlockState, ctx: GraphContext) -> BlockState:
        if hasattr(self, "fn"):
            from ..mp.recipe.bind_physnet import step

            result = step(self, state, ctx)
            if result is not None:
                return result
        projected = None
        if ctx.cache and not torch.compiler.is_compiling() and type(self.interaction) is InteractionLayer:
            projected = ctx.cache.get(("radial_projection", self.interaction.k2f))
        if projected is None:
            x = self.interaction(state.scalar, ctx.rbf, ctx.receiver, ctx.sender)
        else:
            x = self.interaction._interact(state.scalar, ctx.rbf, ctx.receiver, ctx.sender, projected)
        return state._replace(scalar=self.residual_stack(x))
    

def OutputBlock(
    dim_embedding: int, num_residual: int, 
    activation_fn: ACTIVATION_KEY_TYPE=None, activation_params: ACTIVATION_PARAM_TYPE=dict(),
    dropout_rate: float=0.0, shallow_ensemble_size: int=1
) -> ResidualMLP:
    default_initial_weight = weight_default()
    return ResidualMLP(
        dim_feature_in=dim_embedding, dim_feature_out=2, num_residual=num_residual,
        activation_fn=activation_fn, activation_params=activation_params,
        initial_weight1=default_initial_weight, initial_weight2=default_initial_weight, initial_weight_out="zero",
        initial_bias_residual=bias_default(), use_bias_out=False, dropout_rate=dropout_rate, shallow_ensemble_size=shallow_ensemble_size
    )
