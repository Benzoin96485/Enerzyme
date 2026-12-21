import math
from typing import Optional
import torch
from torch.nn import Module
import numpy as np
from ..ops import batch_size_from_counts
from ..ops.scatter import scatter_reduce


def molecule_mask(ctx, dtype: torch.dtype):
    """Share the molecule membership mask across Performer calls on this graph."""
    def build():
        batch = ctx.batch
        if batch is None or not batch.numel():
            return 1, None
        count = batch_size_from_counts(ctx.inputs.get("N"))
        if count is None:
            count = int(batch.max()) + 1
        return count, (batch[:, None] == batch).to(dtype) if count > 1 else None

    return ctx.cached(("molecule_mask", dtype), build)


def _molecule_max(scores: torch.Tensor, batch: torch.Tensor, count: int) -> torch.Tensor:
    """Reduce all columns of all member rows, keeping the maximum in AD.

    The additive epsilons make this shift observable. A flat reduction also
    shares the subgradient equally between tied entries as in torch.max.
    """
    labels = batch[:, None].expand_as(scores).reshape(-1)
    maxima = scatter_reduce(scores.reshape(-1), labels, count, fill=-torch.inf, include_self=True)
    return maxima.index_select(0, batch).unsqueeze(1)


class Performer(Module):
    """
    Efficient (linear scaling) approximation for attention described in
    Choromanski, K., et al. "Rethinking Attention with Performers.".

    Arguments:
        dim_qk (int):
            Dimension of query/key vectors.
        dim_v (int):
            Dimension of value vectors.
        num_random_features (int):
            Number of random features for approximating attention matrix. If
            this is None, the exact attention matrix is computed.
    """

    def __init__(
        self, dim_qk: int, num_random_features: Optional[int] = None
    ) -> None:
        """ Initializes the Attention class. """
        super().__init__()
        self.num_random_features = num_random_features
        if self.num_random_features is not None:
            omega = self._omega(num_random_features, dim_qk)
        else:
            omega = []
        self.register_buffer("omega", torch.tensor(omega, dtype=torch.float64))

    def _omega(self, nrows: int, ncols: int) -> np.ndarray:
        """ Return a (nrows x ncols) random feature matrix. """
        nblocks = int(nrows / ncols)
        blocks = []
        for i in range(nblocks):
            block = np.random.normal(size=(ncols, ncols))
            q, _ = np.linalg.qr(block)
            blocks.append(np.transpose(q))
        missing_rows = nrows - nblocks * ncols
        if missing_rows > 0:
            block = np.random.normal(size=(ncols, ncols))
            q, _ = np.linalg.qr(block)
            blocks.append(np.transpose(q)[:missing_rows])
        norm = np.linalg.norm(  # renormalize rows so they still follow N(0,1)
            np.random.normal(size=(nrows, ncols)), axis=1, keepdims=True
        )
        return (norm * np.vstack(blocks)).T

    def _phi(
        self,
        X: torch.Tensor,
        is_query: bool,
        num_batch: int,
        batch_seg: torch.Tensor,
        eps: float = 1e-4,
    ) -> torch.Tensor:
        """ Normalize X and project into random feature space. """
        d = X.shape[-1]
        m = self.omega.shape[-1]
        U = torch.matmul(X / d ** 0.25, self.omega.type_as(X))
        h = torch.sum(X ** 2, dim=-1, keepdim=True) / (2 * d ** 0.5)  # OLD
        # determine maximum (is subtracted to prevent numerical overflow)
        if is_query:
            maximum, _ = torch.max(U, dim=-1, keepdim=True)
        elif num_batch > 1:
            maximum = _molecule_max(U, batch_seg, num_batch)
        else:
            maximum = torch.max(U)
        return (torch.exp(U - h - maximum) + eps) / math.sqrt(m)

    def _exact_attention(
        self,
        Q: torch.Tensor,
        K: torch.Tensor,
        V: torch.Tensor,
        num_batch: int,
        batch_seg: torch.Tensor,
        eps: float = 1e-8,
    ):
        """ Compute exact attention. """
        d = Q.shape[-1]
        dot = Q @ K.T  # dot product
        if num_batch > 1:
            # A cross-molecule dot must never enter the shift or exponential.
            dot = dot.masked_fill(batch_seg[:, None] != batch_seg[None, :], -torch.inf)
            maximum = _molecule_max(dot, batch_seg, num_batch)
        else:
            maximum = torch.max(dot)
        A = torch.exp((dot - maximum) / d ** 0.5)
        norm = torch.sum(A, -1, keepdim=True) + eps
        return (A / norm) @ V

    def _approximate_attention(
        self,
        Q: torch.Tensor,
        K: torch.Tensor,
        V: torch.Tensor,
        num_batch: int,
        batch_seg: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        eps: float = 1e-8,
    ) -> torch.Tensor:
        """ Compute approximate attention. """
        Q = self._phi(Q, True, num_batch, batch_seg)  # random projection of Q
        K = self._phi(K, False, num_batch, batch_seg)  # random projection of K
        if num_batch > 1:
            d = Q.shape[-1]

            # compute norm
            idx = batch_seg.unsqueeze(-1).expand(-1, d)
            tmp = K.new_zeros(num_batch, d).scatter_add_(0, idx, K)
            norm = torch.gather(Q @ tmp.T, -1, batch_seg.unsqueeze(-1)) + eps

            if mask is None:
                mask = batch_seg[:, None] == batch_seg[None, :]
            return ((mask * (K @ Q.transpose(-1, -2))).transpose(-1, -2) @ V) / norm
        else:
            norm = Q @ torch.sum(K, 0, keepdim=True).T + eps
            return (Q @ (K.T @ V)) / norm

    def forward(
        self,
        Q: torch.Tensor,
        K: torch.Tensor,
        V: torch.Tensor,
        num_batch: int,
        batch_seg: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute attention for the given query, key and value vectors.
        N: Number of input values.
        dim_qk: Dimension of query/key vectors.
        dim_v: Dimension of value vectors.

        Arguments:
            Q (FloatTensor [N, dim_qk]):
                Matrix of N query vectors.
            K (FloatTensor [N, dim_qk]):
                Matrix of N key vectors.
            V (FloatTensor [N, dim_v]):
                Matrix of N value vectors.
            num_batch (int):
                Number of different batches in the input values.
            batch_seg (LongTensor [N]):
                Index for each input that specifies to which batch it belongs.
                For example, when the input consists of a sequence of size 3 and
                another sequence of size 5, batch_seg would be
                [0, 0, 0, 1, 1, 1, 1, 1] (num_batch would be 2 then).
        Returns:
            y (FloatTensor [N, dim_v]):
                Attention-weighted sum of value vectors.
        """
        if self.num_random_features is None:
            return self._exact_attention(Q, K, V, num_batch, batch_seg)
        else:
            return self._approximate_attention(Q, K, V, num_batch, batch_seg, mask)
