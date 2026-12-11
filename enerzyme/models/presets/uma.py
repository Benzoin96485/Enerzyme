"""UMA's OMol inference core, assembled from the native eSEN interactions."""
import torch
from torch import nn
from torch.nn import functional as F

from .so2 import esen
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
        self.register_buffer("centers", torch.linspace(0, 6, 32), persistent=False)

    def forward(self, inputs, ctx):
        z, condition = inputs["Za"], inputs["condition"]
        x = F.pad((self.sphere(z) + condition).unsqueeze(1), (0, 0, 0, 8))
        src, dst = ctx.sender, ctx.receiver
        d = ctx.edge_length()
        basis = torch.exp((-0.5 / (2 * 6 / 31)**2) * (d[:, None] - self.centers).square())
        wigner, _ = ctx.edge_rotation(2, "cg")
        state = BlockState(equi=x, edge=torch.stack((src, dst)), aux=dict(
            radial=torch.cat((basis, self.source(z[src]), self.target(z[dst])), -1),
            distance=d, wigner=wigner, mapping=self.mapping.to(x.device), tile_edges=self.tile_edges,
            condition=condition, charge=inputs["Q"],
        ))

        def degree(nodes, radial, distance, edges, rotation):
            return self.degree(radial, distance, edges, rotation, nodes.shape[0])

        return state._replace(equi=x + _messages(degree, x, state))


def conditioned_esen(block, state, ctx):
    x = state.equi
    normalized = block.norm_1(x)
    normalized = torch.cat((normalized[:, :1] + state.aux["condition"], normalized[:, 1:]), 1)
    x = x + _messages(block.edge_wise, normalized, state)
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
