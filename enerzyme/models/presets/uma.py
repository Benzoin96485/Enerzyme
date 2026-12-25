"""UMA's OMol inference core, assembled from the native eSEN interactions."""
import torch
from torch import nn
from torch.nn import functional as F

from .so2 import esen
from ..mp.basis.envelope import polynomial_envelope
from ..mp.basis.radial import GaussianSmearing
from ..mp.block import BlockState, FnBlock
from ..mp.core import ComposableCore, Embed
from ..mp.equivariant.rotation.so3_rotation import DegreeRotation
from ..mp.graph import GraphRequires
from ..mp.head import Head
from ..mp.message.receiver_tiles import receiver_tiles


def _messages(function, x, state):
    edge, aux = state.edge, state.aux

    def local(edges, nodes, radial, distance, wigner):
        rotation = [DegreeRotation((wigner, wigner.transpose(1, 2)), 2, mapping=aux["mapping"])]
        return function(nodes, radial, distance, edges, rotation)

    fields = (aux["radial"], aux["distance"], aux["wigner"])
    if aux["tile_edges"] and edge.shape[1] > aux["tile_edges"]:
        return receiver_tiles(local, edge, (x,), fields, edge_limit=aux["tile_edges"])
    return local(edge, x, *fields)


class UMAEmbed(Embed):
    def __init__(self, base, tile_edges):
        super().__init__()
        self.source, self.target, self.degree = base.source, base.target, base.degree
        self.mapping = base.mapping
        self.tile_edges = tile_edges
        self.sphere = nn.Embedding(100, 128)
        self.basis = GaussianSmearing(0., 6., 32, 2.)
        self.packed = False
        self.register_buffer("element_types", None, persistent=False)
        self.register_buffer("degree_table", None, persistent=False)

    def forward(self, inputs, ctx):
        z, condition = inputs["Za"], inputs["condition"]
        x = F.pad((self.sphere(z) + condition).unsqueeze(1), (0, 0, 0, 8))
        src, dst = ctx.sender, ctx.receiver
        if not ctx.num_edges:
            return BlockState(equi=x, edge=torch.stack((src, dst)),
                              aux={"condition": condition, "charge": inputs["Q"]})
        d = ctx.edge_length()
        wigner, _ = ctx.edge_rotation(2, "cg")
        state = BlockState(equi=x, edge=torch.stack((src, dst)), aux=dict(
            distance=d, wigner=wigner, mapping=self.mapping.to(x.device), tile_edges=self.tile_edges,
            condition=condition, charge=inputs["Q"],
        ))

        if self.packed:
            state.aux["packed_rotation"] = wigner.index_select(1, self.mapping.to_m.argmax(1))
            state.aux["envelope"] = polynomial_envelope(d, 6., 5)
            # Both table-based kernels scatter with unordered atomic adds.
            # The streamed path below recomputes the radial fields directly.
            if self.element_types is not None and not torch.are_deterministic_algorithms_enabled():
                # Four retained edge blocks plus the geometry, VJP and GEMM workspace.
                required = 38000 * len(src) + 4 * 2**30
                available = (torch.cuda.mem_get_info(x.device)[0] + torch.cuda.memory_reserved(x.device)
                             - torch.cuda.memory_allocated(x.device)) if x.is_cuda else float("inf")
                if required < available:
                    types = self.element_types[z]
                    state.aux["pair"] = types[src] * self.num_types + types[dst]

        if x.is_cuda and "pair" in state.aux and getattr(self, "degree_table", None) is not None:
            from ..esen.uma_degree import DegreeScatter
            degree_sum = DegreeScatter.apply(state.aux["packed_rotation"], state.aux["envelope"], dst,
                                             d, state.aux["pair"], self.degree_table, len(x))
            return state._replace(equi=x + degree_sum)

        state.aux["radial"] = torch.cat((self.basis(d), self.source(z[src]), self.target(z[dst])), -1)

        def degree(nodes, radial, distance, edges, rotation):
            return self.degree(radial, distance, edges, rotation, nodes.shape[0])

        return state._replace(equi=x + _messages(degree, x, state))


def conditioned_esen(block, state, ctx):
    x = state.equi
    if ctx.num_edges:
        normalized = block.norm_1(x)
        normalized = torch.cat((normalized[:, :1] + state.aux["condition"], normalized[:, 1:]), 1)
        plan = getattr(block, "packed_plan", None)
        if plan is None:
            x = x + _messages(block.edge_wise, normalized, state)
        else:
            from ..esen.uma_edges import stream_convolution
            x = x + stream_convolution(plan, normalized, state)
    x = x + block.atom_wise(block.norm_2(x))
    # Each of UMA's three latent charge channels must sum to the molecular charge.
    channels = x[:, 0, :3]
    balanced = channels + (state.aux["charge"] - channels.sum(0)) / x.shape[0]
    scalar = torch.cat((balanced, x[:, 0, 3:]), -1)
    return state._replace(equi=torch.cat((scalar[:, None], x[:, 1:]), 1))


class MolecularEnergy(Head):
    output_fields = ("Ea",)

    def __init__(self, norm):
        super().__init__()
        self.norm = norm
        self.mlp = nn.Sequential(nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 128),
                                 nn.SiLU(), nn.Linear(128, 1))

    def forward(self, state, ctx, taps, inputs):
        return {"Ea": self.mlp(self.norm(state.equi)[:, 0]).squeeze(-1)}


def uma_omol(tile_edges=8192):
    base = esen(128, 32, max_Za=99, sphere_channels=128, hidden_channels=128, edge_channels=128,
                num_layers=4, rescale_factor=5)
    return ComposableCore(
        UMAEmbed(base.embed, tile_edges),
        [FnBlock(b.module, conditioned_esen) for b in base.blocks],
        MolecularEnergy(base.head.norm),
        GraphRequires(distances=False, rbf=False, fields=("Q", "condition"), optional_cutoff_values=False),
        node_field="Za", architecture="uma-s-1p2p1", cutoff_sr=6.0,
    )
