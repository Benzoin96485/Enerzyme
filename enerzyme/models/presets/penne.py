"""Composable virtual-site message passing."""

import math

from ..layers.penne_radial import PENNeRadialLayer
from ..mp.core import ComposableCore, FieldEmbed
from ..mp.graph import GraphRequires
from ..mp.radial_stack import build_radial_stack, producer, register_radial_inputs
from ..penne.interaction import ChargeFeatureHead, SiteInteraction


def penne(dim_embedding=64, vector_channels=8, num_rbf=16, cutoff_sr=6.,
          layer_cutoffs=(6., 6., 6., 4.), message_hidden=(256, 128),
          dim_interaction=None, prune_edges=True, route_experts=True, chunk_size=65536,
          Bohr_in_R=0.5291772108, built_layers=None):
    if not math.isclose(Bohr_in_R, 0.5291772108, rel_tol=1.e-6):
        raise ValueError("PENNe geometry and virtual sites require positions in angstroms")
    dim = dim_embedding if dim_interaction is None else dim_interaction
    if min(dim_embedding, vector_channels, num_rbf, dim, *message_hidden) < 1 or chunk_size < 0:
        raise ValueError("PENNe needs positive dimensions and nonnegative chunk_size")
    if not layer_cutoffs or not math.isfinite(cutoff_sr) or any(not 0 < r <= cutoff_sr for r in layer_cutoffs):
        raise ValueError("PENNe layer_cutoffs must be positive and within cutoff_sr")
    cutoffs = tuple(dict.fromkeys(layer_cutoffs))
    radial_width = num_rbf * len(cutoffs)
    radial = producer(built_layers, "rbf")
    if radial is None:
        radial = PENNeRadialLayer(cutoff_sr)
    native = isinstance(radial, PENNeRadialLayer)
    if native:
        radial.bind_core(cutoffs, num_rbf, chunk_size)
    if (getattr(radial, "num_rbf", radial_width) != radial_width
            or getattr(radial, "cutoff_sr", cutoff_sr) != cutoff_sr):
        raise ValueError(f"PENNe needs {radial_width} radial channels and cutoff_sr={cutoff_sr}")
    blocks = [
        SiteInteraction(dim_embedding, vector_channels, num_rbf, dim, message_hidden, r,
                        t == 0, prune_edges and r < cutoff_sr, route_experts, chunk_size,
                        cutoffs.index(r) * num_rbf, radial_width, native)
        for t, r in enumerate(layer_cutoffs)
    ]
    core = ComposableCore(
        FieldEmbed(width=dim_embedding, vector_channels=vector_channels), blocks, ChargeFeatureHead(),
        GraphRequires(optional_cutoff_values=False, fields=("Za", "initial_charge", "initial_core")),
        builder=build_radial_stack, num_rbf=radial_width, modes_per_cutoff=num_rbf,
        architecture="penne", is_parity=True, dim_embedding=dim_embedding, dim_feature_out=dim_embedding,
        vector_channels=vector_channels, cutoff_sr=cutoff_sr, feature_irreps=f"{dim_embedding}x0e",
    )
    return register_radial_inputs(core, radial, {})
