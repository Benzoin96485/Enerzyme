"""MACE-POLAR-1 long-range layer.

The short-range Core is unchanged. This layer reads its per-layer equivariant
features and adds the polarizable electrostatics from Batatia et al. (2026):

1. A linear map of every layer is summed into a spin-resolved Gaussian multipole.
2. Fukui weights from the last layer equilibrate the monopoles to
   ``(Q ± S) / 2``. ``Q`` is the molecular charge and ``S`` is the multiplicity
   minus one, the same convention as :class:`NeuralSpinChargeEquilibrationLayer`.
3. For ``num_update`` iterations the Coulomb potential of each spin density is
   projected onto atom-centered Gaussians, a local equivariant update adds a
   correction to every multipole component, and the monopoles are equilibrated
   again. Higher multipoles are not rescaled.
4. The Coulomb energy uses the final total density ``p↑ + p↓``. The nonlocal
   MLP uses that same density and the potential recomputed from it.

An external applied field is not an input of this layer (``v_app = 0``).
Open boundaries only: a ``pbc`` tensor with any true entry raises
``NotImplementedError``. Real-space molecules do not need graph_electrostatics.
"""

from __future__ import annotations

from functools import partial
from typing import Dict, List, NamedTuple, Optional
import warnings

import torch
from e3nn import o3
from torch import Tensor, nn
from torch.nn.modules import module as nn_module

from ..mp.ops import scatter_sum
from ..mp.nn.guards import can_inline
from ..layers._base_layer import BaseFFLayer
from ..layers.atom_embedding import one_hot_species
from ..layers.compiled_grad import has_module_hooks
from ..layers.gto_electrostatics import (
    GaussianMultipoleEnergy, GaussianPotentialFeatures, PairIndices, _pair_index, _use_md_projection,
)
from .blocks import (
    GatedIrrepsMLP,
    InvariantChannelDot,
    ScalarModulation,
    SiLUMLP,
    feature_spec,
    stack_node_features,
    uniform_multiplicity,
)


# Same small message-passing stack as plain MACE, plus the polarizable field.
# Published MACE-POLAR-1-M / L use 512 channels, correlation 3, max_ell 3,
# r_max 6 Å, and 2 (M) or 3 (L) interactions. σ_charge = 1.5 Å, field widths
# 1.5 Å and 2.0 Å, l ≤ 1, two density updates. Energies of the Coulomb term
# are eV when Ra is Å. A Hartree dataset sets energy_scale: 0.0367493
# (1/27.211386245988). Set avg_num_neighbors to the dataset mean.
DEFAULT_BUILD_PARAMS_POLAR = {
    "dim_embedding": 32,
    "num_rbf": 8,
    "max_Za": 94,
    "cutoff_sr": 5.0,
    "avg_num_neighbors": 8.0,
}
DEFAULT_LAYER_PARAMS_POLAR = [
    {"name": "RangeSeparation"},
    {
        "name": "BesselRBF",
        "params": {"flavor": "mace", "trainable": False, "polynomial_p": 5},
    },
    {"name": "RandomAtomEmbedding"},
    {
        "name": "Core",
        "params": {
            "max_ell": 2,
            "additional_hidden_irreps": "32x1o",
            "correlation": 2,
            "num_interactions": 2,
            "output_mode": "layers",
            "keep_last_layer_irreps": True,
        },
    },
    {"name": "MACEEnergyReadout"},
    {
        "name": "AtomicAffine",
        "params": {
            "shifts": {"Ea": {"values": 0.0, "learnable": True}},
            "scales": {"Ea": {"values": 1.0, "learnable": True}},
        },
    },
    {"name": "PolarField", "params": {"electrostatics_backend": "auto"}},
    {"name": "EnergyReduce"},
    {"name": "Force"},
]


def _spin_irreps(max_l: int) -> o3.Irreps:
    spherical = o3.Irreps.spherical_harmonics(max_l)
    # Concatenate, do not simplify: e3nn stores this as two SH blocks, and
    # view(N, 2, (l+1)^2) is then [spin, lm].
    return spherical + spherical


def _field_irreps(max_l: int, n_radial: int) -> o3.Irreps:
    spherical = o3.Irreps.spherical_harmonics(max_l)
    return (spherical * n_radial).sort()[0].simplify()


class _LayerLinearSum(nn.Module):
    def __init__(self, irreps_in, irreps_out, n_layers: int) -> None:
        super().__init__()
        self.linears = nn.ModuleList(
            [o3.Linear(irreps_in, irreps_out) for _ in range(n_layers)]
        )

    def forward(self, layers: Tensor) -> Tensor:
        total = self.linears[0](layers[:, :, 0])
        for index, linear in enumerate(self.linears[1:], start=1):
            total = total + linear(layers[:, :, index])
        return total


class OneBodyFieldUpdate(nn.Module):
    """Local equivariant correction of the spin density, plus a new Fukui pair.

    ``V`` is a bias-carrying linear mix of the potential, the mixed node
    features, and the current spin density. An invariant channel dot of the
    node features with ``V`` is concatenated with a linear map of the species
    one-hot and passed through a SiLU MLP. Those scalars modulate the node
    features, and a two-layer gated readout emits ``Δp`` then ``(f↑, f↓)``.
    """

    def __init__(
        self,
        node_irreps: o3.Irreps,
        spin_irreps: o3.Irreps,
        potential_irreps: o3.Irreps,
        max_Za: int,
        readout_irreps: str = "64x0e+32x1o",
        mlp_hidden: int = 64,
    ) -> None:
        super().__init__()
        self.node_irreps = o3.Irreps(node_irreps)
        self.spin_irreps = o3.Irreps(spin_irreps)
        self.n_channels = uniform_multiplicity(self.node_irreps)
        self.embed_potential = o3.Linear(potential_irreps, self.node_irreps)
        self.embed_features = o3.Linear(self.node_irreps, self.node_irreps)
        self.embed_charges = o3.Linear(self.spin_irreps, self.node_irreps)
        self.species = o3.Linear(
            o3.Irreps(f"{max_Za + 1}x0e"),
            o3.Irreps(f"{self.n_channels}x0e"),
        )
        self.dot = InvariantChannelDot(self.node_irreps)
        hidden = int(mlp_hidden)
        self.mlp = SiLUMLP(
            [2 * self.n_channels, hidden, hidden, hidden, self.n_channels]
        )
        self.modulate = ScalarModulation(self.node_irreps)
        hidden_irreps = o3.Irreps(readout_irreps)
        if self.node_irreps.lmax == 0:
            hidden_irreps = o3.Irreps(
                [(mul, ir) for mul, ir in hidden_irreps if ir.l == 0]
            )
            if hidden_irreps.dim == 0:
                hidden_irreps = o3.Irreps("16x0e")
        self.readout = GatedIrrepsMLP(
            self.node_irreps,
            hidden_irreps,
            self.spin_irreps + o3.Irreps("2x0e"),
        )

    def forward(
        self,
        node_features: Tensor,
        node_attrs: Tensor,
        potential: Tensor,
        spin_flat: Tensor,
    ) -> Tensor:
        mixed = (
            self.embed_potential(potential)
            + self.embed_features(node_features)
            + self.embed_charges(spin_flat)
        )
        invariants = self.dot(node_features, mixed)
        species = self.species(node_attrs)
        scales = self.mlp(torch.cat([invariants, species], dim=-1))
        hidden = self.modulate(node_features, scales)
        return self.readout(hidden)


class NonlocalEnergyHead(nn.Module):
    """Invariant MLP of the final density and the final potential.

    The density argument is the final spin density only. Adding the initial
    density again would count the baseline twice.
    """

    def __init__(
        self,
        node_irreps: o3.Irreps,
        spin_irreps: o3.Irreps,
        potential_irreps: o3.Irreps,
        hidden: int = 128,
    ) -> None:
        super().__init__()
        self.node_irreps = o3.Irreps(node_irreps)
        n_channels = uniform_multiplicity(self.node_irreps)
        self.embed_density = o3.Linear(spin_irreps, self.node_irreps)
        self.embed_potential = o3.Linear(potential_irreps, self.node_irreps)
        self.dot_density = InvariantChannelDot(self.node_irreps)
        self.dot_potential = InvariantChannelDot(self.node_irreps)
        width = int(hidden)
        self.mlp = SiLUMLP([2 * n_channels, width, width, width, 1])

    def forward(self, node_features: Tensor, spin_flat: Tensor, potential: Tensor) -> Tensor:
        density_invariants = self.dot_density(node_features, self.embed_density(spin_flat))
        potential_invariants = self.dot_potential(
            node_features, self.embed_potential(potential)
        )
        return self.mlp(torch.cat([density_invariants, potential_invariants], dim=-1)).squeeze(-1)


class _PolarPairs(NamedTuple):
    """Open-boundary pair indices for the Coulomb energy and Gaussian projections."""

    batch: Tensor
    n_graphs: int
    energy: PairIndices
    potential: PairIndices


class PolarFieldLayer(BaseFFLayer):
    """Use analytic Cartesian fields in new auto presets and replay saved kernels.

    Explicit choices always take precedence. The standalone layer retains
    its original default for custom stacks and converted publisher weights.
    """

    # Prepare molecular membership and image pairs before tracing retained
    # inference, exactly as for the differentiable force training graph.
    _joint_cpu_force_inference_if_fx = True
    # Spin-specific Fukui sums can nearly cancel. A small FP32 change in
    # the numerator then affects many force-loss gradients even with FP64
    # field kernels. The functional coordinate VJP changes the accumulation
    # order even without Inductor. Preserve eager mixed derivatives on both
    # CPU and CUDA when a float32 force loss crosses the field updates.
    _native_force_training_dtype = torch.float32
    # Preserve both subsequent coordinate derivatives on charged systems.
    _force_inference_backends = {("cpu", torch.float32): "aot_eager"}
    _force_pair_fields = ("Ra", "batch_seg", "pbc")

    def _prepare_force_pairs(self, Ra: Tensor, batch_seg: Optional[Tensor], pbc: Optional[Tensor]) -> _PolarPairs:
        """Reuse integer pairs across field updates while differentiating positions in the VJP."""
        self._check_boundary(pbc)
        batch = self._batch(Ra, batch_seg)
        n_graphs = int(batch.max()) + 1 if batch.numel() else 0
        displaced = self.electrostatics_backend == "displaced"
        energy_images = 4 if displaced and self.density_max_l else 1
        potential_images = 4 if displaced and (self.density_max_l or self.field_max_l) else 1
        energy = _pair_index(batch, energy_images)
        potential = energy if potential_images == energy_images else _pair_index(batch, potential_images)
        return _PolarPairs(batch, n_graphs, energy, potential)

    @staticmethod
    def _batch(positions: Tensor, batch: Optional[Tensor]) -> Tensor:
        if batch is None:
            return torch.zeros(positions.shape[0], dtype=torch.long, device=positions.device)
        return batch.to(dtype=torch.long, device=positions.device)

    @staticmethod
    def _check_boundary(pbc: Optional[Tensor]) -> None:
        if pbc is not None and torch.as_tensor(pbc).bool().any():
            raise NotImplementedError(
                "MACE-POLAR-1 periodic evaluation is not implemented. "
                "Open-boundary molecules omit pbc. Periodic k-space needs "
                "graph_electrostatics (https://github.com/WillBaldwin0/graph_electrostatics)."
            )

    def __init__(
        self,
        max_Za: int,
        built_layers=None,
        feature_irreps: Optional[str] = None,
        num_output_blocks: Optional[int] = None,
        density_max_l: int = 1,
        density_smearing_width: float = 1.5,
        field_max_l: int = 1,
        field_smearing_widths: Optional[List[float]] = None,
        num_update: int = 2,
        include_self_interaction: bool = True,
        include_feature_self_interaction: bool = False,
        add_nonlocal_energy: bool = True,
        readout_irreps: str = "64x0e+32x1o",
        fukui_irreps: str = "16x0e",
        mlp_hidden: int = 64,
        nonlocal_hidden: int = 128,
        energy_scale: float = 1.0,
        energy_offset: float = 0.02,
        feature_offset: float = 0.1,
        field_feature_norms: Optional[List[float]] = None,
        electrostatics_backend: str = "displaced",
        published_s_readout: bool = False,
        scalar_md: bool = True,
        displaced_precision: str = "native",
    ) -> None:
        super().__init__(
            input_fields={"atom_feature", "Za", "Ra", "batch_seg", "Q", "S", "pbc"},
            output_fields={
                "E_nonlocal_a",
                "E_coulomb_a",
                "Qa",
                "Sa",
                "dipole",
                "spin_multipole",
            }
        )
        if electrostatics_backend not in ("auto", "displaced", "analytic"):
            raise ValueError(f"unknown electrostatics_backend {electrostatics_backend!r}")
        self.scalar_md = scalar_md
        self.published_s_readout = published_s_readout
        self._auto_field = electrostatics_backend == "auto"
        if self._auto_field:
            electrostatics_backend = "analytic"
        self.electrostatics_backend = electrostatics_backend
        if displaced_precision not in ("native", "mixed", "float64"):
            raise ValueError("displaced_precision must be native, mixed or float64")
        if electrostatics_backend != "displaced" and displaced_precision != "native":
            raise ValueError("displaced_precision applies only to the displaced electrostatics backend")
        self.displaced_precision = displaced_precision
        self.max_Za = int(max_Za)
        self.node_irreps, self.num_output_blocks = feature_spec(
            built_layers, feature_irreps, num_output_blocks
        )
        uniform_multiplicity(self.node_irreps)
        if field_smearing_widths is None:
            field_smearing_widths = [1.5, 2.0]
        self.density_max_l = int(density_max_l)
        self.field_max_l = int(field_max_l)
        self.num_update = int(num_update)
        if self.num_update < 0:
            raise ValueError(f"num_update must be >= 0, got {num_update}")
        self.add_nonlocal_energy = bool(add_nonlocal_energy)
        self.spin_irreps = _spin_irreps(self.density_max_l)
        self.spin_width = self.spin_irreps.dim
        self.node_width = self.node_irreps.dim
        self.nlm = (self.density_max_l + 1) ** 2
        self.field_irreps = _field_irreps(self.field_max_l, len(field_smearing_widths))
        self.potential_irreps = self.field_irreps + self.field_irreps
        self.sources = _LayerLinearSum(
            self.node_irreps, self.spin_irreps, self.num_output_blocks
        )
        self.mixer = _LayerLinearSum(
            self.node_irreps, self.node_irreps, self.num_output_blocks
        )
        self.fukui = GatedIrrepsMLP(self.node_irreps, fukui_irreps, "2x0e")
        self.updates = nn.ModuleList(
            [
                OneBodyFieldUpdate(
                    self.node_irreps,
                    self.spin_irreps,
                    self.potential_irreps,
                    self.max_Za,
                    readout_irreps=readout_irreps,
                    mlp_hidden=mlp_hidden,
                )
                for _ in range(self.num_update)
            ]
        )
        self.nonlocal_head = NonlocalEnergyHead(
            self.node_irreps,
            self.spin_irreps,
            self.potential_irreps,
            hidden=nonlocal_hidden,
        )
        self.potential = GaussianPotentialFeatures(
            density_max_l=self.density_max_l,
            density_sigma=density_smearing_width,
            projection_max_l=self.field_max_l,
            projection_sigmas=field_smearing_widths,
            include_self=include_feature_self_interaction,
            offset=feature_offset,
        )
        if self.potential.out_dim != self.field_irreps.dim:
            raise RuntimeError(
                "Potential feature dimension "
                f"{self.potential.out_dim} does not match {self.field_irreps}."
            )
        self.coulomb = GaussianMultipoleEnergy(
            max_l=self.density_max_l,
            sigma=density_smearing_width,
            include_self=include_self_interaction,
            offset=energy_offset,
            energy_scale=energy_scale,
        )
        if field_feature_norms is None:
            norms = torch.ones(self.potential_irreps.dim)
        else:
            norms = torch.tensor([float(value) for value in field_feature_norms])
            if int(norms.numel()) != self.potential_irreps.dim:
                raise ValueError(
                    f"field_feature_norms has length {norms.numel()}, "
                    f"expected {self.potential_irreps.dim}."
                )
        if electrostatics_backend == "analytic":
            self._check_field_scales(norms)
        self.register_buffer("field_feature_norms", norms)
        # Checkpoints often lose PyTorch state_dict metadata when exported.
        # A scalar buffer survives tensor-only exports and never participates
        # in forward execution or introduces a device synchronization there.
        self.register_buffer("_analytic_field", torch.tensor(electrostatics_backend == "analytic"))

    def _check_field_scales(self, norms):
        for sl, (mul, ir) in zip(self.potential_irreps.slices(), self.potential_irreps):
            scales = norms[sl].reshape(mul, ir.dim)
            if not torch.equal(scales, scales[:, :1].expand_as(scales)):
                raise ValueError("an equivariant field scale must be constant within each irrep")

    def _save_to_state_dict(self, destination, prefix, keep_vars):
        super()._save_to_state_dict(destination, prefix, keep_vars)
        destination[prefix + "_analytic_field"] = self.field_feature_norms.new_tensor(
            self.electrostatics_backend == "analytic", dtype=torch.bool
        )

    def _load_from_state_dict(self, state_dict, prefix, *args):
        key = prefix + "_analytic_field"
        marker = state_dict.get(key)
        if marker is not None and (
            not isinstance(marker, Tensor) or marker.ndim != 0 or marker.dtype != torch.bool
        ):
            raise ValueError(f"{key} must be a scalar boolean")
        if self._auto_field:
            if marker is None and prefix + "field_feature_norms" in state_dict:
                warnings.warn(
                    "Unmarked PolarField checkpoint. Replaying the legacy displaced kernel, "
                    "which may break rotation symmetry. Set electrostatics_backend explicitly "
                    "if these weights were trained with the analytic kernel.",
                    UserWarning, stacklevel=3,
                )
                self.electrostatics_backend = "displaced"
            elif marker is not None:
                self.electrostatics_backend = "analytic" if bool(marker) else "displaced"
        analytic = self.electrostatics_backend == "analytic"
        state_dict[key] = self._analytic_field.new_tensor(analytic)
        super()._load_from_state_dict(state_dict, prefix, *args)
        if analytic:
            self._check_field_scales(self.field_feature_norms)

    def _graph_total(
        self, value: Optional[Tensor], batch: Tensor, n_graphs: int, dtype: torch.dtype
    ) -> Tensor:
        if value is None:
            return torch.zeros(n_graphs, dtype=dtype, device=batch.device)
        flat = torch.as_tensor(value, device=batch.device, dtype=dtype).reshape(-1)
        if flat.numel() == 1:
            return flat.expand(n_graphs)
        if flat.numel() == n_graphs:
            return flat
        if flat.numel() == batch.numel():
            order = torch.arange(batch.numel(), device=batch.device)
            first = torch.full(
                (n_graphs,), batch.numel(), dtype=torch.long, device=batch.device
            )
            first.scatter_reduce_(0, batch, order, reduce="amin", include_self=True)
            return flat[first]
        raise ValueError(
            f"Q and S must be a scalar, one value per molecule, or one value per atom. "
            f"Got {flat.numel()} values for {n_graphs} molecules and {batch.numel()} atoms."
        )

    def _normalize_fukui(self, fukui: Tensor, batch: Tensor, n_graphs: int) -> Tensor:
        totals = scatter_sum(fukui.double(), batch, n_graphs)
        denom = totals[batch].to(dtype=fukui.dtype)
        denom = torch.where(denom == 0, torch.ones_like(denom), denom)
        return fukui / denom

    def _equilibrate(
        self,
        density: Tensor,
        fukui: Tensor,
        charge: Tensor,
        spin: Tensor,
        batch: Tensor,
    ) -> Tensor:
        n_graphs = int(charge.shape[0])
        weights = self._normalize_fukui(fukui, batch, n_graphs)
        predicted = scatter_sum(density[:, :, 0].double(), batch, n_graphs)
        predicted = predicted[batch].to(dtype=density.dtype)
        target_up = (0.5 * (charge + spin))[batch]
        target_down = (0.5 * (charge - spin))[batch]
        updated = density.clone()
        updated[:, 0, 0] = density[:, 0, 0] + weights[:, 0] * (target_up - predicted[:, 0])
        updated[:, 1, 0] = density[:, 1, 0] + weights[:, 1] * (target_down - predicted[:, 1])
        return updated

    def _share_projection(self, positions, pairs):
        return (not torch.compiler.is_compiling() and type(self) is PolarFieldLayer
                and self.electrostatics_backend == "displaced" and "_spin_potential" not in vars(self)
                and (positions.dtype == torch.float64 or getattr(self, "displaced_precision", "native") != "native")
                and type(self.potential) is GaussianPotentialFeatures and can_inline(self.potential)
                and not _use_md_projection(self.potential, positions, pairs))

    def _spin_potential(self, density: Tensor, positions: Tensor, batch: Tensor,
                        pairs: Optional[PairIndices] = None, *, scalar_only=False, projection=None) -> Tensor:
        if (projection is None and self.electrostatics_backend == "displaced" and type(self.potential) is GaussianPotentialFeatures
                and _use_md_projection(self.potential, positions, pairs)
                and "forward" not in self.potential.__dict__ and self.potential._compiled_call_impl is None
                and not (nn_module._global_forward_hooks or nn_module._global_forward_pre_hooks
                         or nn_module._global_backward_hooks or nn_module._global_backward_pre_hooks)
                and not has_module_hooks(self.potential)):
            if scalar_only:
                projected = self.potential.md_features(density, positions, batch, scalar_only=True).flatten(1)
            else:
                projected = self.potential.md_features(density, positions, batch).flatten(1)
            return projected / self.field_feature_norms.to(dtype=projected.dtype)
        promote = getattr(self, "displaced_precision", "native") == "float64"
        source = density.double() if promote else density
        if projection is not None:
            up = self.potential.project(source[:, 0, :], projection)
            down = self.potential.project(source[:, 1, :], projection)
        else:
            project = self.potential.analytic_features if self.electrostatics_backend == "analytic" else self.potential
            extra = {} if pairs is None else {"pairs": pairs}
            up = project(source[:, 0, :], positions, batch, **extra)
            down = project(source[:, 1, :], positions, batch, **extra)
        if promote:
            up, down = up.to(density.dtype), down.to(density.dtype)
        return torch.cat((up, down), dim=-1) / self.field_feature_norms.to(dtype=up.dtype)

    def _dipole(self, total_density: Tensor, positions: Tensor, batch: Tensor, n_graphs: int) -> Tensor:
        moment = positions * total_density[:, :1]
        dipole = scatter_sum(moment, batch, n_graphs)
        if total_density.shape[-1] > 1:
            angular = scatter_sum(total_density[:, 1:4], batch, n_graphs)
            if self.electrostatics_backend == "displaced":
                angular = angular[:, [2, 0, 1]]
            dipole = dipole + angular
        return dipole

    def get_output(
        self,
        atom_feature: Tensor,
        Za: Tensor,
        Ra: Tensor,
        batch_seg: Optional[Tensor] = None,
        Q: Optional[Tensor] = None,
        S: Optional[Tensor] = None,
        pbc: Optional[Tensor] = None,
        _pair_indices: Optional[_PolarPairs] = None,
    ) -> Dict[str, Tensor]:
        if _pair_indices is None:
            self._check_boundary(pbc)
            batch_seg = self._batch(Ra, batch_seg)
        else:
            batch_seg = _pair_indices.batch
        n_atoms = int(Ra.shape[0])
        if n_atoms == 0:
            empty = Ra.new_zeros(0)
            return {
                "E_nonlocal_a": empty,
                "E_coulomb_a": empty,
                "Qa": empty,
                "Sa": empty,
                "dipole": Ra.new_zeros(0, 3),
                "spin_multipole": Ra.new_zeros(0, 2, self.nlm),
            }
        n_graphs = int(batch_seg.max().item()) + 1 if _pair_indices is None else _pair_indices.n_graphs
        potential_pairs = None if _pair_indices is None else _pair_indices.potential
        energy_pairs = None if _pair_indices is None else _pair_indices.energy
        charge = self._graph_total(Q, batch_seg, n_graphs, Ra.dtype)
        spin = self._graph_total(S, batch_seg, n_graphs, Ra.dtype)
        layers = stack_node_features(atom_feature, self.num_output_blocks)
        if layers.shape[1] != self.node_width:
            raise ValueError(
                f"atom_feature width {layers.shape[1]} does not match {self.node_irreps} "
                f"(dim {self.node_width})."
            )
        mixed = self.mixer(layers)
        raw = self.sources(layers).view(n_atoms, 2, self.nlm)
        initial_fukui = self.fukui(layers[:, :, -1])
        density = self._equilibrate(raw, initial_fukui, charge, spin, batch_seg)
        if torch.compiler.is_compiling():
            one_hot = one_hot_species(Za.long(), self.max_Za + 1, layers.dtype)
        else:
            one_hot = torch.nn.functional.one_hot(Za.long(), num_classes=self.max_Za + 1).to(layers.dtype)
        # Scalar node irreps generate only monopoles and consume only l=0 fields.
        # Keep the full public layout and self-overlap buffers for old checkpoints.
        scalar_only = (not torch.compiler.is_compiling() and type(self) is PolarFieldLayer
                       and getattr(self, "scalar_md", True) and self.node_irreps.lmax == 0
                       and self.electrostatics_backend == "displaced" and _pair_indices is None
                       and type(self.potential) is GaussianPotentialFeatures
                       and type(self.coulomb) is GaussianMultipoleEnergy
                       and _use_md_projection(self.potential, Ra, None)
                       and not (nn_module._global_forward_hooks or nn_module._global_forward_pre_hooks
                                or nn_module._global_backward_hooks or nn_module._global_backward_pre_hooks)
                       and type(self.sources) is _LayerLinearSum and type(self.nonlocal_head) is NonlocalEnergyHead
                       and all(type(u) is OneBodyFieldUpdate and type(u.readout) is GatedIrrepsMLP
                               for u in self.updates)
                       and not any("forward" in vars(m) and not isinstance(m.forward, torch.ScriptMethod)
                                   for m in self.modules())
                       and not has_module_hooks(self))
        spin_potential = partial(self._spin_potential, scalar_only=True) if scalar_only else self._spin_potential
        precision = getattr(self, "displaced_precision", "native")
        field_positions = Ra.double() if precision == "float64" else Ra
        if self._share_projection(field_positions, potential_pairs):
            # Both spins and every density update use the same geometry. Keep
            # its graph attached for coordinate forces and the force loss.
            projection = self.potential.prepare_projection(field_positions, batch_seg, potential_pairs)
            spin_potential = partial(self._spin_potential, projection=projection)
        initial_density = density
        for update in self.updates:
            potential = spin_potential(density, field_positions, batch_seg, potential_pairs)
            correction = update(
                mixed,
                one_hot,
                potential,
                density.reshape(n_atoms, self.spin_width),
            )
            delta = correction[:, : self.spin_width].view(n_atoms, 2, self.nlm)
            next_fukui = correction[:, self.spin_width :]
            density = self._equilibrate(density + delta, next_fukui, charge, spin, batch_seg)
        # The released S checkpoint uses the field that drove the last update
        # and the sum of its initial and final equilibrated densities.
        if self.published_s_readout and len(self.updates):
            final_potential = potential
            readout_density = initial_density + density
        else:
            final_potential = spin_potential(density, field_positions, batch_seg, potential_pairs)
            readout_density = density
        if self.add_nonlocal_energy:
            nonlocal_energy = self.nonlocal_head(
                layers[:, :, -1],
                readout_density.reshape(n_atoms, self.spin_width),
                final_potential,
            )
        else:
            nonlocal_energy = Ra.new_zeros(n_atoms)
        total_density = density.sum(dim=1)
        energy = self.coulomb.analytic_energy if self.electrostatics_backend == "analytic" else self.coulomb.atomic_energy
        if precision != "native" and not _use_md_projection(self.coulomb, Ra, energy_pairs):
            # Finite differences of charges separated by the small energy
            # offset amplify cancellation. Form the sites in FP64 as well.
            coulomb = energy(total_density.double(), Ra.double(), batch_seg, pairs=energy_pairs).to(total_density.dtype)
        elif scalar_only:
            coulomb = energy(total_density, Ra, batch_seg, scalar_only=True)
        elif energy_pairs is None:
            coulomb = energy(total_density, Ra, batch_seg)
        else:
            coulomb = energy(total_density, Ra, batch_seg, pairs=energy_pairs)
        return {
            "E_nonlocal_a": nonlocal_energy,
            "E_coulomb_a": coulomb,
            "Qa": total_density[:, 0],
            "Sa": density[:, 0, 0] - density[:, 1, 0],
            "dipole": self._dipole(total_density, Ra, batch_seg, n_graphs),
            "spin_multipole": density,
        }
