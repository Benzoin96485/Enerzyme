"""Initial orbital density and recursive coefficient/message blocks for both REANN models."""

from __future__ import annotations

from itertools import combinations_with_replacement

import torch
from torch import nn

from ..mp.block import BlockState
from ..mp.core import Embed
from ..mp.ops.powers import packed_power_density
from ..equireann.message import add_neighbor_orbital
from .density import (
    aggregate_weighted_orbitals,
    angular_momentum_index,
    invariant_orbital_density,
    lift_orbitals,
)
from .network import SpeciesMLP


class OrbitalEmbed(Embed):
    input_fields = ("atom_embedding", "Za", "edge_envelope_weight")

    def __init__(self, dim_embedding, lmax, nwave, n_orbit, coeff_init, radial):
        super().__init__()
        self.dim_embedding = dim_embedding
        self.lmax = lmax
        self.nwave = nwave
        self.n_orbit = n_orbit
        self.coeff_init = coeff_init
        self.register_buffer(
            "l_of_channel",
            angular_momentum_index(self.lmax),
            persistent=False,
        )
        # Compatibility for callers inspecting embed.rs and embed.inta. Only
        # the pipeline registers these tensors and owns their checkpoint keys.
        object.__setattr__(self, "_radial", radial)
        hyper = torch.empty(self.nwave, self.n_orbit)
        nn.init.xavier_uniform_(hyper)
        self.hyper = nn.Parameter(hyper.unsqueeze(0).repeat(self.lmax + 1, 1, 1))
        self.coeff = nn.Linear(self.dim_embedding, self.nwave)
        nn.init.zeros_(self.coeff.weight)
        nn.init.constant_(self.coeff.bias, self.coeff_init)

    @property
    def rs(self):
        return self._radial.rs

    @property
    def inta(self):
        return self._radial.inta

    def enable_orbital_messages(self, iterations):
        """EquiREANN uses a separately learned contraction at every iteration."""
        from ..mp.equivariant.body_order import multinomial

        # Products differing only by an axis permutation transform together and
        # all subsequent orbital messages are linear in those products. Keep
        # one representative, scaled by sqrt(multiplicity) before the final norm.
        representatives, multiplicities, shells = [], [], []
        for degree in range(self.lmax + 1):
            offset = (3 ** degree - 1) // 2
            for axes in combinations_with_replacement(range(3), degree):
                index = 0
                for axis in axes:
                    index = 3 * index + axis
                representatives.append(offset + index)
                multiplicities.append(multinomial(axes.count(0), axes.count(1), axes.count(2)))
                shells.append(degree)
        self.register_buffer("representatives", torch.tensor(representatives), persistent=False)
        self.register_buffer("multiplicities", torch.tensor(multiplicities), persistent=False)
        self.register_buffer("packed_shells", torch.tensor(shells), persistent=False)
        base = torch.empty(self.nwave, self.n_orbit)
        nn.init.xavier_uniform_(base)
        self.hyper = nn.Parameter(
            base.view(1, 1, self.nwave, self.n_orbit).repeat(
                iterations + 1, self.lmax + 1, 1, 1
            )
        )

    def forward(self, inputs, ctx):
        atom_embedding, Za = inputs["atom_embedding"], inputs["Za"]
        if atom_embedding.ndim != 2 or atom_embedding.shape[-1] != self.dim_embedding:
            raise ValueError(
                f"atom_embedding must have shape [N, {self.dim_embedding}], "
                f"got {tuple(atom_embedding.shape)}"
            )
        species = Za.reshape(-1).long()
        if species.shape[0] != atom_embedding.shape[0]:
            raise ValueError(
                f"Za has {species.shape[0]} atoms but atom_embedding has {atom_embedding.shape[0]}"
            )
        if ctx.rbf is None or ctx.rbf.shape != (ctx.num_edges, self.nwave):
            raise ValueError(f"orbital rbf must have shape [edges, {self.nwave}]")
        window = inputs.get("edge_envelope_weight")
        if window is None or window.shape not in ((ctx.num_edges,), (ctx.num_edges, 1)):
            raise ValueError("edge_envelope_weight requires one scalar per edge")
        window = window.reshape(-1).to(ctx.vec)
        coeff = self.coeff(atom_embedding)
        if ctx.receiver.numel() == 0:
            return BlockState(scalar=atom_embedding.new_zeros(ctx.num_nodes, self.n_orbit), equi=(coeff, species, None))
        pass_orbitals = self.hyper.ndim == 4
        # CPU Inductor needs the ordered shells for correct coordinate
        # derivatives. CUDA force inference can share permutation-equivalent
        # channels without saving the repeated edge orbitals for backward.
        packed = pass_orbitals and (
            not torch.compiler.is_compiling()
            or (ctx.vec.is_cuda and not self.training and not torch._C._are_functorch_transforms_active())
        )
        pair = lift_orbitals(
            ctx.vec, ctx.rbf, window, self.lmax,
            symmetric_channels=(self.representatives, self.multiplicities) if packed else None,
        )
        psi = aggregate_weighted_orbitals(pair, coeff, ctx.receiver, ctx.sender, ctx.num_nodes)
        shell = self.packed_shells if packed else self.l_of_channel
        first = self.hyper[0] if pass_orbitals else self.hyper
        density = _project_orbitals(psi, first, shell, packed)
        return BlockState(scalar=density, equi=(coeff, species, psi), edge=(pair, window, self.hyper, shell, packed))


def _project_orbitals(psi, hyper, shell, packed):
    if packed:
        return packed_power_density(psi, hyper, shell)
    return invariant_orbital_density(psi, hyper, shell, ordered_shells=True)


class OrbitalUpdate(SpeciesMLP):
    def __init__(self, nwave, atomic_numbers, network, orbital_step):
        super().__init__(nwave, atomic_numbers, network)
        self.orbital_step = orbital_step

    def forward(self, state, ctx):
        if hasattr(self, "fn"):
            from ..mp.recipe.bind_orbital import step

            result = step(self, state, ctx)
            if result is not None:
                return result
        coeff, species, psi = state.equi
        coeff = coeff + super().forward(state.scalar, species)
        if state.edge is None:
            return BlockState(scalar=state.scalar, equi=(coeff, species, None))
        pair, window, hyper, shell, packed = state.edge
        if self.orbital_step is None:
            contraction = hyper
        else:
            pair = add_neighbor_orbital(pair, psi, ctx.sender, window)
            contraction = hyper[self.orbital_step]
        psi = aggregate_weighted_orbitals(pair, coeff, ctx.receiver, ctx.sender, ctx.num_nodes)
        density = _project_orbitals(psi, contraction, shell, packed)
        return BlockState(scalar=density, equi=(coeff, species, psi), edge=(pair, window, hyper, shell, packed))


def orbital_inputs(built_layers, max_Za, cutoff, nwave, default_width):
    """Bind an explicit basis and window, including legacy stacks without either."""
    from ..layers.geometry import EdgeEnvelopeLayer
    from ..layers.rbf import SpeciesGaussianRBFLayer
    from ..mp.radial_stack import producer

    basis = producer(built_layers, "rbf")
    window = producer(built_layers, "edge_envelope_weight")
    width = int(nwave if nwave is not None else (getattr(basis, "num_rbf", None) or default_width))
    if basis is None:
        basis = SpeciesGaussianRBFLayer(max_Za, cutoff, width)
    elif isinstance(basis, SpeciesGaussianRBFLayer) and basis.num_rbf is None:
        basis.bind_width(width)
    elif getattr(basis, "num_rbf", width) != width:
        raise ValueError("nwave must match the radial layer width")
    if window is None:
        window = EdgeEnvelopeLayer(cutoff, kind="squared_cosine")
    for layer in (basis, window):
        if abs(getattr(layer, "cutoff_sr", cutoff) - cutoff) > 1e-4:
            raise ValueError("orbital input layers must match cutoff_sr")
    return width, basis, window
