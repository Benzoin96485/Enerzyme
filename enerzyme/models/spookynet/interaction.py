import math
from typing import Optional, Tuple
import torch
from torch.nn import Module, Linear, init
from torch.utils.checkpoint import checkpoint
from ..mp.block import BlockState
from ..mp.graph import GraphContext
from ..mp.ops import scatter_sum
from ..mp.nn.guards import can_inline
from ..mp.nn.md_kernels import md_cuda_enabled
from ..mp.nn.radial_projection import projection_key
from ..mp.nn.activation import ACTIVATION_KEY_TYPE
from ..layers.electron_embedding import ResidualMLP
from ..mp.nn.mlp import ResidualStack as _ResidualStack
from ..mp.nonlocal_ import Performer
from ..mp.nonlocal_.performer import molecule_mask
from ..mp.nonlocal_ import EFABlock


def ResidualStack(
    dim_embedding: int, num_residual: int, 
    activation_fn: ACTIVATION_KEY_TYPE,
    use_bias: bool=True, zero_init: bool=True
) -> _ResidualStack:
    return _ResidualStack(
        dim_feature=dim_embedding,
        num_residual=num_residual,
        activation_fn=activation_fn,
        activation_params = {
            "dim_feature": dim_embedding,
            "learnable": True
        },
        initial_weight1="orthogonal", initial_weight2="zero" if zero_init else "orthogonal",
        use_bias=use_bias
    )


def _plain_radial(layers):
    return all(type(layer) is Linear and layer.bias is None and can_inline(layer) for layer in layers)


class LocalInteraction(Module):
    """
    Block for updating atomic features through local interactions with
    neighboring atoms (message-passing).

    Arguments:
        num_features (int):
            Dimensions of feature space.
        num_basis_functions (int):
            Number of radial basis functions.
        num_residual_pre_i (int):
            Number of residual blocks applied to atomic features in i branch
            (central atoms) before computing the interaction.
        num_residual_pre_j (int):
            Number of residual blocks applied to atomic features in j branch
            (neighbouring atoms) before computing the interaction.
        num_residual_post (int):
            Number of residual blocks applied to interaction features.
        activation (str):
            Kind of activation function. Possible values:
            'swish': Swish activation function.
            'ssp': Shifted softplus activation function.
    """

    def __init__(
        self,
        dim_embedding: int,
        num_rbf: int,
        num_residual_x: int,
        num_residual_s: int,
        num_residual_p: int,
        num_residual_d: int,
        num_residual: int,
        activation_fn: ACTIVATION_KEY_TYPE="swish",
    ) -> None:
        """ Initializes the LocalInteraction class. """
        super().__init__()
        self.radial_s = Linear(num_rbf, dim_embedding, bias=False)
        self.radial_p = Linear(num_rbf, dim_embedding, bias=False)
        self.radial_d = Linear(num_rbf, dim_embedding, bias=False)
        self.resblock_x = ResidualMLP(dim_embedding, num_residual_x, activation_fn, zero_init=False)
        self.resblock_s = ResidualMLP(dim_embedding, num_residual_s, activation_fn, zero_init=False)
        self.resblock_p = ResidualMLP(dim_embedding, num_residual_p, activation_fn, zero_init=False)
        self.resblock_d = ResidualMLP(dim_embedding, num_residual_d, activation_fn, zero_init=False)
        self.projection_p = Linear(dim_embedding, 2 * dim_embedding, bias=False)
        self.projection_d = Linear(dim_embedding, 2 * dim_embedding, bias=False)
        self.resblock = ResidualMLP(
            dim_embedding, num_residual, activation_fn, zero_init=False
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """ Initialize parameters. """
        init.orthogonal_(self.radial_s.weight)
        init.orthogonal_(self.radial_p.weight)
        init.orthogonal_(self.radial_d.weight)
        init.orthogonal_(self.projection_p.weight)
        init.orthogonal_(self.projection_d.weight)

    def forward(
        self,
        x: torch.Tensor,
        rbf: torch.Tensor,
        pij: torch.Tensor,
        dij: torch.Tensor,
        idx_i: torch.Tensor,
        idx_j: torch.Tensor,
        offsets: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Evaluate interaction block.
        N: Number of atoms.
        P: Number of atom pairs.

        x (FloatTensor [N, num_features]):
            Atomic feature vectors.
        rbf (FloatTensor [P, num_basis_functions]):
            Values of the radial basis functions for the pairwise distances.
        idx_i (LongTensor [P]):
            Index of atom i for all atomic pairs ij. Each pair must be
            specified as both ij and ji.
        idx_j (LongTensor [P]):
            Same as idx_i, but for atom j.
        """
        if not torch.jit.is_scripting() and offsets is not None:
            return self._md_forward(x, rbf, pij, dij, idx_j, offsets)
        # interaction functions
        gs = self.radial_s(rbf)
        gp = self.radial_p(rbf)
        gd = self.radial_d(rbf)
        return self._from_projected(x, pij, dij, idx_i, idx_j, gs, gp, gd)

    def _from_projected(self, x, pij, dij, idx_i, idx_j, gs, gp, gd):
        # atom featurizations
        xx = self.resblock_x(x)
        xs = self.resblock_s(x)
        xp = self.resblock_p(x)
        xd = self.resblock_d(x)
        # collect neighbors
        if x.device.type == "cpu":  # indexing is faster on CPUs
            xs = xs[idx_j]  # L=0
            xp = xp[idx_j]  # L=1
            xd = xd[idx_j]  # L=2
        else:  # gathering is faster on GPUs
            j = idx_j.view(-1, 1).expand(-1, x.shape[-1])  # index for gathering
            xs = torch.gather(xs, 0, j)  # L=0
            xp = torch.gather(xp, 0, j)  # L=1
            xd = torch.gather(xd, 0, j)  # L=2
        # sum over neighbors
        N = len(x)
        s = xx + scatter_sum(gs * xs, idx_i, N)
        # Contract the two scalar channels before expanding them over the
        # angular basis, so the backward saves only one edge-by-channel product.
        p = scatter_sum((gp * xp).unsqueeze(-2) * pij.unsqueeze(-1), idx_i, N)
        d = scatter_sum((gd * xd).unsqueeze(-2) * dij.unsqueeze(-1), idx_i, N)
        return self._project(s, p, d)

    def _project(self, s, p, d):
        # project tensorial features to scalars
        pa, pb = torch.split(self.projection_p(p), p.shape[-1], dim=-1)
        da, db = torch.split(self.projection_d(d), d.shape[-1], dim=-1)
        return self.resblock(s + (pa * pb).sum(-2) + (da * db).sum(-2))

    @torch.jit.unused
    def _md_forward(self, x, rbf, pij, dij, idx_j, offsets):
        from .fused import fused_local_message

        radial = self._md_radial(rbf)
        xx = self.resblock_x(x)
        scalar, p, d = fused_local_message(
            radial, pij, dij, self.resblock_s(x), self.resblock_p(x),
            self.resblock_d(x), idx_j, offsets,
        )
        return self._project(xx + scalar, p, d)

    def _md_radial(self, rbf):
        layers = (self.radial_s, self.radial_p, self.radial_d)
        if not _plain_radial(layers):
            return torch.cat([layer(rbf) for layer in layers], dim=-1)
        # Keep independently checkpointed weights, project all three in one GEMM.
        return torch.nn.functional.linear(rbf, torch.cat([layer.weight for layer in layers]))


class NonlocalInteraction(Module):
    """
    Block for updating atomic features through nonlocal interactions with all
    atoms.

    Arguments:
        num_features (int):
            Dimensions of feature space.
        num_basis_functions (int):
            Number of radial basis functions.
        num_residual_pre_i (int):
            Number of residual blocks applied to atomic features in i branch
            (central atoms) before computing the interaction.
        num_residual_pre_j (int):
            Number of residual blocks applied to atomic features in j branch
            (neighbouring atoms) before computing the interaction.
        num_residual_post (int):
            Number of residual blocks applied to interaction features.
        activation (str):
            Kind of activation function. Possible values:
            'swish': Swish activation function.
            'ssp': Shifted softplus activation function.
    """
    def __init__(
        self,
        dim_embedding: int,
        num_residual_q: int,
        num_residual_k: int,
        num_residual_v: int,
        activation_fn: ACTIVATION_KEY_TYPE="swish",
    ) -> None:
        """ Initializes the NonlocalInteraction class. """
        super().__init__()
        self.resblock_q = ResidualMLP(
            dim_embedding, num_residual_q, activation_fn, zero_init=True
        )
        self.resblock_k = ResidualMLP(
            dim_embedding, num_residual_k, activation_fn, zero_init=True
        )
        self.resblock_v = ResidualMLP(
            dim_embedding, num_residual_v, activation_fn, zero_init=True
        )
        self.attention = Performer(dim_embedding, dim_embedding)

    def forward(
        self,
        x: torch.Tensor,
        num_batch: int,
        batch_seg: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Evaluate interaction block.
        N: Number of atoms.

        x (FloatTensor [N, num_features]):
            Atomic feature vectors.
        """
        q = self.resblock_q(x)  # queries
        k = self.resblock_k(x)  # keys
        v = self.resblock_v(x)  # values
        return self.attention(q, k, v, num_batch, batch_seg, mask)


_SQRT2 = math.sqrt(2.0)


def edge_orbitals(ctx: GraphContext, use_irreps: bool) -> Tuple[torch.Tensor, torch.Tensor]:
    """Unit vectors ``pij`` (p channel) and the d-channel angular functions.

    ``use_irreps`` gives the five real d harmonics in chemistry order; otherwise
    the six reducible Cartesian products ``x², y², z², √2xy, √2xz, √2yz``.
    """
    def build() -> Tuple[torch.Tensor, torch.Tensor]:
        pij = ctx.vec / ctx.dist.unsqueeze(-1)
        if use_irreps:
            from ..mp.basis.angular import spherical_harmonics

            dij = spherical_harmonics(pij, degrees=[2], layout="spookynet_d", normalize_input=False)
        else:
            dij = torch.stack(
                [
                    pij[:, 0] * pij[:, 0],
                    pij[:, 1] * pij[:, 1],
                    pij[:, 2] * pij[:, 2],
                    _SQRT2 * pij[:, 0] * pij[:, 1],
                    _SQRT2 * pij[:, 0] * pij[:, 2],
                    _SQRT2 * pij[:, 1] * pij[:, 2],
                ],
                dim=-1,
            )
        return pij, dij

    return ctx.cached(("spookynet_orbitals", bool(use_irreps)), build)


def _sorted_orbitals(ctx, pij, dij):
    # A caller may supply edges in arbitrary order (especially periodic images).
    # Cache one sorted copy of the edge inputs for every local block in this graph.
    csr = ctx.csr()
    perm = csr.perm
    return (ctx.rbf.index_select(0, perm), pij.index_select(0, perm), dij.index_select(0, perm),
            ctx.receiver.index_select(0, perm), ctx.sender.index_select(0, perm), csr.offsets)


class InteractionModule(Module):
    """
    InteractionModule of SpookyNet, which computes a single iteration.

    Arguments:
        num_features (int):
            Dimensions of feature space.
        num_basis_functions (int):
            Number of radial basis functions.
        num_residual_pre (int):
            Number of residual blocks applied to atomic features before
            interaction with neighbouring atoms.
        num_residual_post (int):
            Number of residual blocks applied to atomic features after
            interaction with neighbouring atoms.
        num_residual_pre_local_i (int):
            Number of residual blocks applied to atomic features in i branch
            (central atoms) before computing the local interaction.
        num_residual_pre_local_j (int):
            Number of residual blocks applied to atomic features in j branch
            (neighbouring atoms) before computing the local interaction.
        num_residual_post_local (int):
            Number of residual blocks applied to interaction features.
        num_residual_output (int):
            Number of residual blocks applied to atomic features in output
            branch.
        activation (str):
            Kind of activation function. Possible values:
            'swish': Swish activation function.
            'ssp': Shifted softplus activation function.
    """

    def __init__(
        self,
        dim_embedding: int,
        num_rbf: int,
        num_residual_pre: int,
        num_residual_local_x: int,
        num_residual_local_s: int,
        num_residual_local_p: int,
        num_residual_local_d: int,
        num_residual_local: int,
        num_residual_nonlocal_q: int,
        num_residual_nonlocal_k: int,
        num_residual_nonlocal_v: int,
        num_residual_post: int,
        num_residual_output: int,
        activation_fn: ACTIVATION_KEY_TYPE="swish",
        use_irreps: bool = True,
        use_efa: bool = False,
        efa_lebedev_num: int = 146,
        efa_max_frequency: Optional[float] = None,
        efa_max_length: float = 10.0,
        efa_num_features_qk: Optional[int] = None,
        efa_num_features_v: Optional[int] = None,
        efa_integration: str = "lebedev",
    ) -> None:
        """ Initializes the InteractionModule class. """
        super().__init__()
        self.use_irreps = bool(use_irreps)
        self.use_efa = bool(use_efa)
        # initialize modules
        self.local_interaction = LocalInteraction(
            dim_embedding=dim_embedding,
            num_rbf=num_rbf,
            num_residual_x=num_residual_local_x,
            num_residual_s=num_residual_local_s,
            num_residual_p=num_residual_local_p,
            num_residual_d=num_residual_local_d,
            num_residual=num_residual_local,
            activation_fn=activation_fn,
        )
        if self.use_efa:
            qk = efa_num_features_qk if efa_num_features_qk is not None else dim_embedding
            if qk % 2 != 0:
                qk = qk + 1
            # Do not register ``nonlocal_interaction`` so EFA mode has a distinct
            # parameter tree; default ``use_efa=False`` keeps the pre-EFA layout.
            self.efa_nonlocal = EFABlock(
                dim_embedding,
                num_features_qk=qk,
                num_features_v=efa_num_features_v or dim_embedding,
                lebedev_num=efa_lebedev_num,
                max_frequency=efa_max_frequency,
                max_length=efa_max_length,
                integration=efa_integration,
                as_delta=True,
            )
        else:
            # Exact pre-EFA submodule set / state_dict keys (checkpoint compatible).
            self.nonlocal_interaction = NonlocalInteraction(
                dim_embedding=dim_embedding,
                num_residual_q=num_residual_nonlocal_q,
                num_residual_k=num_residual_nonlocal_k,
                num_residual_v=num_residual_nonlocal_v,
                activation_fn=activation_fn,
            )
        self.residual_pre = ResidualStack(dim_embedding, num_residual_pre, activation_fn)
        self.residual_post = ResidualStack(dim_embedding, num_residual_post, activation_fn)
        self.resblock = ResidualMLP(
            dim_embedding, num_residual_output, activation_fn=activation_fn
        )

    def radial_projections(self):
        local = self.local_interaction
        if (type(self) is not InteractionModule or type(local) is not LocalInteraction
                or not can_inline(self) or not can_inline(local)):
            return ()
        layers = (local.radial_s, local.radial_p, local.radial_d)
        if not _plain_radial(layers):
            return ()
        # CUDA MD sorts edges by receiver before computing a contiguous
        # [s | p | d] matrix. The graph-wide projection uses input edge order.
        if not self.training and self.use_irreps and md_cuda_enabled(local.radial_s.weight):
            return ()
        return layers

    @torch.jit.unused
    def _cached_radial(self, ctx):
        layers = self.radial_projections()
        if layers:
            projected = tuple(ctx.cache.get(projection_key(layer, "rbf")) for layer in layers)
            if all(value is not None for value in projected):
                return projected
        return None

    @torch.jit.unused
    def _md_local(self, x, ctx, pij, dij):
        from .fused import TRITON_AVAILABLE

        if TRITON_AVAILABLE:
            args = ctx.cached("spookynet_sorted_orbitals", lambda: _sorted_orbitals(ctx, pij, dij))
            return self.local_interaction(x, *args)
        return self.local_interaction(x, ctx.rbf, pij, dij, ctx.receiver, ctx.sender)

    @torch.jit.unused
    def _recipe_step(self, state, ctx):
        from ..mp.recipe.bind_spookynet import step

        return step(self, state, ctx)

    def forward(self, state: BlockState, ctx: GraphContext) -> BlockState:
        """One SpookyNet module: ``x`` is updated in place; ``aux["y"]`` is its output contribution."""
        if not torch.jit.is_scripting() and hasattr(self, "fn"):
            result = self._recipe_step(state, ctx)
            if result is not None:
                return result
        x = self.residual_pre(state.scalar)
        pij, dij = edge_orbitals(ctx, self.use_irreps)
        if (torch.compiler.is_compiling() and x.is_cuda and not self.training
                and not torch._C._are_functorch_transforms_active()):
            # Rebuild private edge features during the force pullback. The
            # returned energy can be differentiated again using the same inputs.
            local = checkpoint(
                self.local_interaction, x, ctx.rbf, pij, dij, ctx.receiver, ctx.sender,
                use_reentrant=False, preserve_rng_state=False,
            )
        elif (not torch.jit.is_scripting() and not torch.compiler.is_compiling() and not self.training and self.use_irreps
              and md_cuda_enabled(x) and ctx.rbf.dtype == x.dtype == pij.dtype == dij.dtype
              and 0 < x.shape[-1] <= 128 and not torch.are_deterministic_algorithms_enabled()):
            local = self._md_local(x, ctx, pij, dij)
        else:
            projected = None
            if not torch.jit.is_scripting() and not torch.compiler.is_compiling() and "_projection_group" in ctx.cache:
                projected = self._cached_radial(ctx)
            if projected is None:
                local = self.local_interaction(x, ctx.rbf, pij, dij, ctx.receiver, ctx.sender)
            else:
                local = self.local_interaction._from_projected(x, pij, dij, ctx.receiver, ctx.sender, *projected)
        if self.use_efa:
            Ra = ctx.inputs.get("Ra")
            if Ra is None:
                raise ValueError("Ra (absolute positions) is required when use_efa=True")
            batch_seg = ctx.batch
            if batch_seg is None:
                batch_seg = torch.zeros(x.shape[0], dtype=torch.long, device=x.device)
            nonlocal_update = self.efa_nonlocal(x, Ra, batch_seg)
        else:
            num_batch, mask = molecule_mask(ctx, x.dtype)
            nonlocal_update = self.nonlocal_interaction(x, num_batch, ctx.batch, mask)
        x = self.residual_post(x + local + nonlocal_update)
        return state._replace(scalar=x).with_aux(y=self.resblock(x))
