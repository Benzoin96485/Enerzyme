"""XequiNet embedding on the supplied, untrimmed directed edge list."""

import torch

from ._base_layer import BaseFFLayer


def _md_basis(embedding, harmonics, positions, receiver, sender, shifts):
    vec = positions[receiver] - positions[sender]
    if shifts is not None:
        vec = vec - shifts
    distance = torch.linalg.vector_norm(vec, dim=-1, keepdim=True)
    lmax, layout = harmonics
    directions = torch.nn.functional.normalize(vec[:, [1, 2, 0]], dim=-1)
    values = embedding.sph_harm.sph_func(lmax, *directions.unbind(dim=-1))
    # All channels of a given degree share the same angular basis. Broadcast
    # multiplicities so the backward needs one reduction per irrep group.
    parts = [values[:, None, ell * ell:(ell + 1) ** 2].expand(-1, mul, -1).flatten(1)
             for mul, ell in layout]
    return embedding.rbf(distance), embedding.cutoff_fn(distance), torch.cat(parts, dim=-1)


class XPaiNNEmbeddingLayer(BaseFFLayer):
    """Bind the optional upstream embedding once its model config is resolved."""

    def __init__(self, dim_embedding=None, num_rbf=None, cutoff_sr=None, edge_irreps=None,
                 embed_basis="gfn2-xtb", aux_basis="aux56", rbf_kernel="bessel", cutoff_fn="cosine"):
        super().__init__(
            input_fields={"Ra", "Za", "idx_i", "idx_j", "offsets", "_md_xpainn_harmonics"},
            output_fields={"atom_embedding", "rbf", "edge_envelope_weight", "edge_harmonics"},
        )

        # The native preset binds its own embedding. A standalone layer
        # constructs only XEmbedding, without any message blocks.
        if edge_irreps is not None:
            if dim_embedding is None or num_rbf is None or cutoff_sr is None:
                raise ValueError("XPaiNNEmbedding needs dim_embedding, num_rbf and cutoff_sr")
            try:
                from xequinet.nn.xpainn import XEmbedding
            except ImportError as exc:
                raise ImportError("XPaiNNEmbedding requires XequiNet and its optional dependencies") from exc

            self.embedding = XEmbedding(
                node_dim=dim_embedding, edge_irreps=edge_irreps, num_basis=num_rbf, cutoff=cutoff_sr,
                embed_basis=embed_basis, aux_basis=aux_basis, rbf_kernel=rbf_kernel, cutoff_fn=cutoff_fn,
            )
            self.num_rbf = num_rbf

    def get_output(self, Ra, Za, idx_i, idx_j, offsets=None, _md_xpainn_harmonics=None):
        if _md_xpainn_harmonics is None:
            shifts = Ra.new_zeros((idx_i.numel(), 3)) if offsets is None else offsets
            scalar, rbf, cutoff, harmonics = self.embedding(Za, Ra, torch.stack((idx_i, idx_j)), shifts)
        else:
            scalar = self.embedding.node_lin(self.embedding.int2c1e(Za))
            rbf, cutoff, harmonics = _md_basis(self.embedding, _md_xpainn_harmonics, Ra, idx_i, idx_j, offsets)
        return dict(atom_embedding=scalar, rbf=rbf, edge_envelope_weight=cutoff, edge_harmonics=harmonics)
