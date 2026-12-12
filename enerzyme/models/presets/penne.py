"""Composable virtual-site message passing."""

import math

from ..mp.core import ComposableCore, FieldEmbed
from ..mp.graph import GraphRequires
from ..penne.interaction import ChargeFeatureHead, SiteInteraction


def penne(dim_embedding=64, vector_channels=8, num_rbf=16, cutoff_sr=6.,
          layer_cutoffs=(6., 6., 6., 4.), message_hidden=(256, 128),
          dim_interaction=None, prune_edges=True, route_experts=True, chunk_size=65536,
          Bohr_in_R=0.5291772108):
    if not math.isclose(Bohr_in_R, 0.5291772108, rel_tol=1.e-6):
        raise ValueError("PENNe geometry and virtual sites require positions in angstroms")
    dim = dim_embedding if dim_interaction is None else dim_interaction
    if min(dim_embedding, vector_channels, num_rbf, dim, *message_hidden) < 1 or chunk_size < 0:
        raise ValueError("PENNe needs positive dimensions and nonnegative chunk_size")
    if not layer_cutoffs or not math.isfinite(cutoff_sr) or any(not 0 < r <= cutoff_sr for r in layer_cutoffs):
        raise ValueError("PENNe layer_cutoffs must be positive and within cutoff_sr")
    blocks = [
        SiteInteraction(dim_embedding, vector_channels, num_rbf, dim, message_hidden, r,
                        t == 0, prune_edges and r < cutoff_sr, route_experts, chunk_size)
        for t, r in enumerate(layer_cutoffs)
    ]
    return ComposableCore(
        FieldEmbed(width=dim_embedding, vector_channels=vector_channels), blocks, ChargeFeatureHead(),
        GraphRequires(rbf=False, optional_cutoff_values=False, fields=("Za", "initial_charge", "initial_core")),
        architecture="penne", is_parity=True, dim_embedding=dim_embedding, dim_feature_out=dim_embedding,
        vector_channels=vector_channels, cutoff_sr=cutoff_sr, feature_irreps=f"{dim_embedding}x0e",
    )
