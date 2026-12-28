import importlib
import os
import pathlib
import sys
from typing import Dict, Optional, Any
from torch.nn import Module
import numpy as np
import ase
import torch
from ase.calculators.calculator import Calculator, all_changes
from ase import units
from ase.units import Bohr, Hartree
from ..data.datatype import ase_electronic_inputs
from ..data.transform import Transform
from ..data.neighbor_list import CachedCutoffNeighborList, cutoff_neighbor_list, full_neighbor_list
from ..models.layers.gradient import molecular_dynamics_output
from ..models.mp.nn.md_kernels import md_inference_kernels
from .md_pairs import MOLECULAR_TAIL_HEADS, MolecularNeighborList, molecular_pair_cutoff
from .trainer import _decorate_batch_output, _decorate_batch_input, _to_device


def _init_patch_module(patch_path: str) -> None:
    p = pathlib.Path(patch_path).expanduser().resolve()
    if not p.exists():
        raise FileNotFoundError(p)
    if p.suffix != ".py":
        raise ValueError(f"Plugin must be a .py file, got: {p}")

    # Hash the patch file to get a unique module name
    module_name = f"plugin_{p.stem}_{abs(hash(str(p)))}"
    spec = importlib.util.spec_from_file_location(module_name, str(p))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot create module spec for {patch_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module

class ASECalculator(Calculator):
    implemented_properties = ["energy", "forces", "dipole", "charges", "polarizability"]

    def __init__(
        self,
        model: Optional[Module]=None,
        restart: Optional[str]=None,
        label: Optional[str]=None,
        atoms: Optional[ase.Atoms]=None,
        device: Optional[torch.device]=None,
        dtype: Optional[torch.dtype]=None,
        transform: Optional[Transform]=None,
        neighbor_list_type: Optional[str]="full",
        Hartree_in_E: Optional[float]=None,
        internal_calculator_weight: float=1.0,
        uncertainty_calculator_config: Optional[Dict[str, Any]]=None,
        external_calculator: Optional[Calculator]=None,
        external_calculator_config: Optional[Dict[str, Any]]=None,
        neighbor_list_cutoff: Optional[float]=None,
        neighbor_list_skin: float=0.0,
        use_fused_kernels: bool=True,
        Bohr_in_R: Optional[float]=None,
        md_edge_limit: int=0,
        **params: Dict[str, Any]
    ) -> None:
        Calculator.__init__(
            self, restart=restart, label=label, atoms=atoms, **params
        )
        self.model = model
        self._force_replay = None
        self._joint_stress = False
        self.positions = None
        self._full_input_key = None
        self._full_static_input = {}
        self.device = device
        self.pbc = np.array([False])
        self.cell = None
        self.cell_offsets = None
        self.dtype = dtype
        self.neighbor_list_type = neighbor_list_type
        self.neighbor_list_cutoff = neighbor_list_cutoff
        if not np.isfinite(neighbor_list_skin) or neighbor_list_skin < 0:
            raise ValueError("neighbor_list_skin must be finite and nonnegative")
        self._cutoff_neighbors = CachedCutoffNeighborList()
        self.neighbor_list_skin = neighbor_list_skin
        if type(md_edge_limit) is not int or md_edge_limit < 0:
            raise ValueError("md_edge_limit must be a nonnegative integer")
        self.md_edge_limit = md_edge_limit
        self.use_fused_kernels = use_fused_kernels
        self._md_neighbors = None
        self.transform = transform
        if Hartree_in_E is None:
            Hartree_in_E = getattr(model, "Hartree_in_E", 1.0)
            # inverse_transform restores the original dataset energy unit.
            if isinstance(transform, Transform) and transform.transform_args:
                conversion = transform.transform_args.get("energy_unit_conversion")
                if conversion:
                    Hartree_in_E = Hartree / getattr(units, conversion["old_unit"])
        self.Hartree_in_E = float(Hartree_in_E)
        self.Bohr_in_R = float(getattr(model, "Bohr_in_R", Bohr) if Bohr_in_R is None else Bohr_in_R)
        for name, value in (("Hartree_in_E", self.Hartree_in_E), ("Bohr_in_R", self.Bohr_in_R)):
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        self.E_conversion_factor = Hartree / self.Hartree_in_E
        # Older Å presets round the Bohr constant to ten decimal places.
        if np.isclose(self.Bohr_in_R, Bohr, rtol=1e-8, atol=0.0):
            self.Bohr_in_R = Bohr
        self.model_lengths_per_angstrom = self.Bohr_in_R / Bohr
        self.F_conversion_factor = self.E_conversion_factor * self.model_lengths_per_angstrom
        self.internal_calculator_weight = internal_calculator_weight
        self.external_calculator = external_calculator
        if self.external_calculator is None:
            self.external_calculator_weight = None
            self.use_external_calculator = False
        else:
            self.external_calculator_weight = external_calculator_config.get("weight", 0.0)
            self.use_external_calculator = True
        self.uncertainty_calculator_config = uncertainty_calculator_config
        self.use_internal_calculator = (
            self.internal_calculator_weight != 0 or self.uncertainty_calculator_config is not None
        )
        if self.use_internal_calculator and self.model is None:
            raise ValueError(
                "Internal calculator is required (non-zero internal_calculator_weight "
                "or uncertainty_calculator) but model is None"
            )
        if self.use_internal_calculator and neighbor_list_type == "cutoff":
            if neighbor_list_cutoff is None or not np.isfinite(neighbor_list_cutoff) or neighbor_list_cutoff <= 0:
                raise ValueError("neighbor_list='cutoff' requires a finite positive neighbor_list_cutoff")
        if not self.use_internal_calculator and not self.use_external_calculator:
            raise ValueError(
                "No calculator is active: set a non-zero internal_calculator_weight "
                "and/or provide an external_calculator"
            )

    def __copy__(self):
        if self._force_replay is not None:
            raise TypeError("Capture each trajectory separately from the original calculator.")
        # ASE simulations can share the weights across independent trajectories.
        other = type(self).__new__(type(self))
        other.__dict__ = self.__dict__.copy()
        other._cutoff_neighbors = CachedCutoffNeighborList()
        other._md_neighbors = None
        other._full_input_key = None
        other._full_static_input = {}
        return other

    def with_stress(self):
        """Return a calculator for joint energy, forces and periodic stress.

        Supply a cutoff list and a fully periodic cell. ASE returns tensile
        stress in eV/Å³ in (xx, yy, zz, yz, xz, xy) order. Use this copy
        directly or call its with_force_replay() for a CUDA snapshot.
        Replay excludes models reading charge, spin or auxiliary inputs.
        Stress supports affine energy transforms, not Q/S prior pipelines.
        """
        from copy import copy
        from ..data.transform import AtomicEnergyTransform, EnergyUnitConversionTransform, TotalEnergyNormalization
        from ..models.layers.gradient import _terminal_force
        from ..models.mp.fusion import direct_range
        from ..models.mp.recipe.continuity import explain_continuity

        if (not self.use_internal_calculator or self.use_external_calculator or self.md_edge_limit
                or self.uncertainty_calculator_config is not None or self.model.training
                or _terminal_force(self.model) is None):
            raise ValueError("Stress needs one eval potential with a terminal Force layer and no MD tiling.")
        prefix = direct_range(self.model, allow_added_self=True)
        if (self.neighbor_list_type != "cutoff" or prefix is None
                or self.neighbor_list_cutoff < prefix[1].cutoff_sr):
            raise ValueError("Stress needs a cutoff list covering the model's distance cutoff.")
        # A local Core can still have a wider electrostatic or dispersion head.
        boundary = explain_continuity(self.model)
        if boundary.get("molecular_pair_outputs"):
            raise ValueError("Molecular all-pair terms do not include periodic images.")
        for reader in boundary.get("input_pair_consumers", ()):
            if (reader.get("requires") == "one_direction_per_pair"
                    or not 0 < (reader.get("radius") or 0) <= self.neighbor_list_cutoff):
                raise ValueError(f"The periodic cutoff list must cover both directions for {reader['layer']}.")
        t = self.transform
        if t is not None and (
                type(t) is not Transform or t.qs_deltas or t.xtb_qs_priors or t.pyscf_nao_qs_priors or t.uniform_qs_inits
                or any(type(op) is not AtomicEnergyTransform for op in t.shifts)
                or any(type(op) is not EnergyUnitConversionTransform for op in t.scales)
                or any(type(op) is not TotalEnergyNormalization for op in t.normalizations)):
            raise ValueError("Use simulation_mode with only atomic energy, unit and normalization transforms for stress.")
        other = copy(self)
        other.reset()
        other._joint_stress = True
        other.implemented_properties = ["energy", "forces", "stress"]
        return other

    def with_force_replay(self, atoms, *, edge_capacity, active_capacity=None):
        """Return an independent, frozen CUDA calculator for one species sequence.

        Choose a positive candidate-edge capacity including the neighbor skin.
        Optionally specify active_capacity for just the rows inside the cutoff.
        Current pairs and periodic offsets are still rebuilt as usual. Crossing
        either limit uses eager evaluation on the same snapshot. Use the original
        calculator for other properties or after changing the weights. Serialize
        calls and capture each concurrent trajectory independently.
        """
        from copy import copy
        from ..models.mp.replay import PeriodicStressReplay, RadiusGraphReplay

        if (self.device is None or torch.device(self.device).type != "cuda" or type(edge_capacity) is not int
                or edge_capacity <= 0 or self.md_edge_limit or self.uncertainty_calculator_config is not None
                or not self.use_internal_calculator or self.use_external_calculator
                or (self.transform is not None and type(self.transform) is not Transform)):
            raise ValueError("Replay needs one CUDA potential, a positive edge capacity and no other MD schedules.")
        other = copy(self)
        other.reset()
        batch = other._prepare_input(atoms)
        # The masked schedule checks all actual readers before allowing an
        # snapshot. Models consuming charge or topology inputs are ineligible.
        inputs = {k: batch[k] for k in ("Ra", "Za", "idx_i", "idx_j", "batch_seg", "N", "offsets") if k in batch}
        if self._joint_stress:
            inputs.update(cell=batch["cell"], pbc=batch["pbc"])
            with md_inference_kernels(enabled=other.use_fused_kernels):
                replay = PeriodicStressReplay(self.model, inputs, edge_capacity=edge_capacity,
                                              active_capacity=active_capacity)
        else:
            other.use_fused_kernels = False
            replay = RadiusGraphReplay(self.model, inputs, edge_capacity=edge_capacity, active_capacity=active_capacity)
        if replay.energy.numel() != 1 or replay.forces.shape != batch["Ra"].shape:
            raise ValueError("Force replay requires one energy and one Cartesian force per atom.")
        if (self.neighbor_list_type == "cutoff"
                and self.neighbor_list_cutoff < self.model.pre_sequence[1].cutoff_sr):
            raise ValueError("The neighbor list must cover the model's cutoff.")
        other.model = replay._model
        other._force_replay = replay
        other._replay_numbers = atoms.numbers.copy()
        if not self._joint_stress:
            other.implemented_properties = ["energy", "forces"]
        return other

    @property
    def force_replay_counts(self):
        """Return successful replays and eager retries since capture."""
        return (self._force_replay.hits, self._force_replay.misses) if self._force_replay is not None else (0, 0)

    def freeze_inference_weights(self):
        """Disable parameter gradients for a model owned by a molecular simulation."""
        policy = getattr(getattr(self.model, "layer_plan", None), "policy", None)
        if self.model is not None and self.uncertainty_calculator_config is None and (
                self.md_edge_limit or molecular_pair_cutoff(self.model) is not None or getattr(policy, "md_inference", False)):
            self.model.requires_grad_(False)

    def _calculate_UDD(self, output: Dict[str, Any], A: float, B: float) -> Dict[str, Any]:
        '''
        E_bias = A * (exp(-E_var / (2 * NA * B)) - 1) and F_bias = -dE_bias/dR, where E_var is
        the unbiased ensemble variance of the total energy and NA is the number of atoms.
        B is the squared width of the per-atom uncertainty sqrt(E_var / NA).
        '''
        results, biases = dict(), dict()
        
        if "E_var_grad" in output:
            E_var = output["E_var"][0]
            E_var_grad = output["E_var_grad"][0]
            E_mean = output["E"][0]
            F_mean = output["Fa"][0]
        else:
            NM = output["E"][0].shape[-1]
            E_mean = np.mean(output["E"][0], axis=-1, keepdims=True) # shape: (1, 1)
            E_dev = output["E"][0] - E_mean # shape: (1, NM)
            E_var = (np.sum(E_dev**2, axis=-1) / (NM - 1)).squeeze()
            F_mean = np.mean(output["Fa"][0], axis=-1, keepdims=True) # shape: (NA, 3, 1)
            F_dev = output["Fa"][0] - F_mean # shape: (NA, 3, NM)
            E_var_grad = -2 * np.sum(F_dev * E_dev, axis=-1) / (NM - 1) # shape: (NA, 3)
        NA = E_var_grad.shape[0]

        scale = 1 / (2 * NA * B)
        exp_neg_scaled_var = np.exp(-E_var * scale)
        E_bias = A * (exp_neg_scaled_var - 1)
        F_bias = A * scale * exp_neg_scaled_var * E_var_grad # shape: (NA, 3)

        results["energy"] = E_mean.squeeze() * self.E_conversion_factor
        biases["energy"] = E_bias * self.E_conversion_factor
        results["forces"] = F_mean.squeeze() * self.F_conversion_factor
        biases["forces"] = F_bias * self.F_conversion_factor
        if "M2" in output:
            results["dipole"] = output["M2"][0]
        if "Qa" in output:
            results["charges"] = output["Qa"][0]
        if "polarizability" in output:
            results["polarizability"] = output["polarizability"][0]
        return results, biases

    def _topology_array(self, atoms, field):
        if atoms is not None and field in getattr(self.model, "_input_fields", ()):
            return atoms.arrays.get(field)
        return None

    def _initial_charges(self, atoms):
        if atoms is not None and any("Q_init_a" in getattr(layer, "_input_fields", ())
                                     for layer in getattr(self.model, "pre_sequence", ())):
            return atoms.arrays.get("Q_init_a")
        return None

    def check_state(self, atoms, tol=1e-15):
        changes = super().check_state(atoms, tol)
        # ASE does not compare atoms.info. In particular, changing the
        # electronic state can change both energy and forces at fixed Ra.
        if self.use_internal_calculator and self.atoms is not None and self.results:
            old, new = ase_electronic_inputs(self.atoms.info), ase_electronic_inputs(atoms.info)
            # Missing charge can mean the sum of Q_init_a, distinct from zero.
            if old.get("S", 0) != new.get("S", 0) or not np.array_equal(old.get("Q"), new.get("Q")):
                changes.append("electronic_state")
        # ASE compares standard arrays only. A different partition can
        # change the energy even at fixed coordinates.
        for field in ("cluster_ids", "hoh_o_mask"):
            old = self._topology_array(self.atoms, field)
            new = self._topology_array(atoms, field)
            if old is not new and (
                old is None or new is None or old.dtype != new.dtype or not np.array_equal(old, new)
            ):
                changes.append(field)
        if not np.array_equal(self._initial_charges(self.atoms), self._initial_charges(atoms)):
            changes.append("Q_init_a")
        return changes

    def _model_lengths(self, angstroms):
        if self.model_lengths_per_angstrom == 1.0:
            return angstroms
        return angstroms * self.model_lengths_per_angstrom

    def _prepare_input(self, atoms: ase.Atoms) -> Dict[str, Any]:
        if self._joint_stress and not atoms.pbc.all():
            # The captured PBC flags stay fixed even when the lattice changes.
            raise ValueError("Stress needs a fully periodic cell.")
        initial = self._initial_charges(atoms)
        state = ase_electronic_inputs(atoms.info)
        charge = state.get("Q", 0)
        if initial is not None and "Q" not in state:
            charge = initial.sum(dtype=np.float64)
        spin = state.get("S", 0)
        if (self.neighbor_list_type in ("full", "full_pairs") and not atoms.pbc.any()
                and np.isscalar(charge) and np.isscalar(spin)):
            net_input = self._molecular_input(atoms, charge, spin)
        else:
            net_input = self._neighbor_input(atoms, charge, spin)
        if initial is not None:
            # Preserve the source precision for the per-structure charge check.
            net_input["Q_init_a"] = torch.as_tensor(initial, device=self.device)
        labels = self._topology_array(atoms, "cluster_ids")
        if labels is not None:
            if labels.size != len(atoms) or not np.issubdtype(labels.dtype, np.integer):
                raise ValueError("cluster_ids must contain one integer fragment label per atom")
            net_input["cluster_ids"] = torch.as_tensor(labels.reshape(-1), device=self.device, dtype=torch.long)
        mask = self._topology_array(atoms, "hoh_o_mask")
        if mask is not None:
            if mask.size != len(atoms) or mask.dtype.kind not in "biu":
                raise ValueError("hoh_o_mask must contain one boolean or integer per atom")
            net_input["hoh_o_mask"] = torch.as_tensor(mask.reshape(-1), device=self.device, dtype=torch.long)
        return net_input

    def _neighbor_input(self, atoms, charge, spin):
        self._full_input_key = None
        self._full_static_input = {}
        self._md_neighbors = None
        features = {
            "Q": charge,
            "S": spin,
            "Ra": self._model_lengths(atoms.positions),
            "Za": atoms.numbers,
            "N": len(atoms)
        }
        if self.neighbor_list_type == "cutoff":
            cell = self._model_lengths(atoms.cell.array)
            geometry = (features["Ra"], self.neighbor_list_cutoff, cell, atoms.pbc)
            if self.neighbor_list_skin > 0:
                idx_i, idx_j, offsets = self._cutoff_neighbors(*geometry, self.neighbor_list_skin)
            else:
                idx_i, idx_j, offsets = cutoff_neighbor_list(*geometry)
            features.update(
                idx_i=idx_i, idx_j=idx_j, N_pair=len(idx_i), offsets=offsets,
                cell=cell, pbc=atoms.pbc,
            )
        elif atoms.pbc.any():
            raise ValueError(
                "Periodic atoms require neighbor_list='cutoff' and neighbor_list_cutoff "
                "to build the internal model's periodic images"
            )
        elif self.neighbor_list_type in ("full", "full_pairs"):
            idx_i, idx_j = full_neighbor_list(features["N"])
            features["idx_i"] = idx_i
            features["idx_j"] = idx_j
            features["N_pair"] = len(idx_i)
        net_input, _ = _decorate_batch_input(
            batch=[(features, None)],
            device=self.device,
            dtype=self.dtype
        )
        net_input, _ = _to_device((net_input, {}), self.device)
        return net_input

    def _molecular_input(self, atoms, charge, spin):
        positions = torch.tensor(self._model_lengths(atoms.positions), device=self.device,
                                 dtype=self.dtype, requires_grad=True)
        cutoff = None
        # At 32 atoms and below, cached explicit pairs cost less than rebuilding
        # a radius graph each frame on both the measured CPU and CUDA workloads.
        if ((len(atoms) > 32 or self.neighbor_list_skin > 0)
                and self.neighbor_list_type == "full" and self.uncertainty_calculator_config is None
                and positions.dtype in (torch.float32, torch.float64)
                and not torch.is_autocast_enabled(positions.device.type)):
            # Cached explicit edges are also faster for modest CUDA graphs
            # with only local interactions. Long-range heads can save substantial
            # edge memory even at these sizes.
            compact_local_cuda = (positions.is_cuda and len(atoms) <= 256 and self.neighbor_list_skin == 0
                                  and not any(isinstance(layer, MOLECULAR_TAIL_HEADS)
                                              for layer in getattr(self.model, "post_sequence", ())))
            if not compact_local_cuda:
                cutoff = molecular_pair_cutoff(self.model)
        key = (positions.device, positions.dtype, atoms.numbers.tobytes(), type(charge), charge,
               type(spin), spin, cutoff, self.neighbor_list_skin)
        if key != self._full_input_key:
            n = len(atoms)
            static = {
                "Q": torch.as_tensor(np.asarray([charge]), dtype=self.dtype, device=positions.device),
                "S": torch.as_tensor(np.asarray([spin]), dtype=self.dtype, device=positions.device),
                "Ra": None,
                "Za": torch.tensor(atoms.numbers, dtype=torch.long, device=positions.device),
                "N": [n],
                "batch_seg": torch.zeros(n, dtype=torch.long, device=positions.device),
            }
            neighbors = None
            if cutoff is None:
                i, j = full_neighbor_list(n)
                static["idx_i"] = torch.as_tensor(i, device=positions.device)
                static["idx_j"] = torch.as_tensor(j, device=positions.device)
                if getattr(self.model, "architecture", None) == "xpainn":
                    static["_md_complete_molecule"] = True
            else:
                neighbors = MolecularNeighborList(cutoff, self.neighbor_list_skin)
            self._full_static_input, self._md_neighbors = static, neighbors
            self._full_input_key = key
        inputs = {**self._full_static_input, "Ra": positions, "N": [len(atoms)]}
        if self._md_neighbors is not None:
            inputs["idx_i"], inputs["idx_j"] = self._md_neighbors(positions)
            inputs["_md_dense_coulomb"] = True
            inputs["_md_dense_dispersion"] = True
            inputs["_md_weighted_coulomb"] = True
        return inputs

    def _energy_forces(self, net_input):
        if self._force_replay is not None and not self._joint_stress:
            e, f = self._force_replay(net_input["Ra"], net_input["idx_i"], net_input["idx_j"], net_input.get("offsets"))
            return {"E": e, "Fa": f}
        edge_limit = self.md_edge_limit
        if edge_limit:
            from torch.nn.modules import module
            from ..models.layers.compiled_grad import has_module_hooks
            if (self.uncertainty_calculator_config is not None or self.model.training
                    or any(p.requires_grad for p in self.model.parameters())
                    or any(m.training or m._compiled_call_impl is not None
                           or ("forward" in vars(m) and not isinstance(m.forward, torch.ScriptMethod))
                           for m in self.model.modules())
                    or module._global_forward_hooks or module._global_forward_pre_hooks
                    or module._global_backward_hooks or module._global_backward_pre_hooks
                    or has_module_hooks(self.model)):
                edge_limit = 0
        # Individual kernels check their supported devices. Disabling the
        # context on CPU would also veto measured portable contractions.
        with md_inference_kernels(edge_limit=edge_limit, enabled=self.use_fused_kernels and not self.model.training):
            if self._joint_stress:
                from ..models.mp.stress import energy_forces_stress

                if self._force_replay is not None:
                    e, f, stress = self._force_replay(net_input["Ra"], net_input["idx_i"], net_input["idx_j"],
                                                      net_input["offsets"], net_input["cell"])
                    return {"E": e, "Fa": f, "stress": stress}
                with torch.enable_grad():
                    return energy_forces_stress(self.model, net_input)
            mean_forces = self.uncertainty_calculator_config is None and (
                self.transform is None or type(self.transform) is Transform
            )
            return molecular_dynamics_output(self.model, net_input, mean_forces=mean_forces)

    def _calculate_internal(self, atoms: ase.Atoms):
        if self._force_replay is not None and not np.array_equal(atoms.numbers, self._replay_numbers):
            raise ValueError("Capture a new calculator after changing species or atom count.")
        results = dict()
        net_input = self._prepare_input(atoms)
        net_output = self._energy_forces(net_input)
        output, _ = _decorate_batch_output(
            output=net_output,
            features=net_input,
            targets=None
        )
        if self.transform is not None:
            # Atomic reference energies can dwarf the predicted FP32 residual.
            if type(self.transform) is Transform and self.transform.shifts:
                output["E"] = output["E"].astype(np.float64, copy=False)
            self.transform.inverse_transform(output)
        if self.uncertainty_calculator_config is None:
            results["energy"] = output["E"][0] * self.E_conversion_factor
            results["forces"] = output["Fa"][0] * self.F_conversion_factor
            if self._joint_stress:
                from ase.stress import full_3x3_to_voigt_6_stress

                # Stress is outside the batch target registry. Only the
                # multiplicative part of inverse energy transforms enters dE.
                factor = self.E_conversion_factor * self.model_lengths_per_angstrom**3
                if self.transform is not None:
                    for op in self.transform.normalizations:
                        factor *= op.scale
                    for op in self.transform.scales:
                        factor /= op.conversion_factor
                tensor = net_output["stress"].detach().cpu().double().numpy()
                results["stress"] = full_3x3_to_voigt_6_stress(tensor) * factor
            if "M2" in output:
                results["dipole"] = output["M2"][0]
            if "Qa" in output:
                results["charges"] = output["Qa"][0]
            if "polarizability" in output:
                results["polarizability"] = output["polarizability"][0]
            biases = dict()
        else:
            uncertainty_calculator_name = self.uncertainty_calculator_config.get("name", None)
            if uncertainty_calculator_name == "UDD":
                results, biases = self._calculate_UDD(output, **self.uncertainty_calculator_config.get("params"))
            else:
                raise ValueError(f"Uncertainty calculator {uncertainty_calculator_name} not supported")
        return results, biases

    def calculate(self, atoms=None, properties=["energy", "forces", "dipole", "charges"], system_changes=all_changes) -> None:
        Calculator.calculate(self, atoms, properties, system_changes)
        # Direct calculate() calls bypass ASE's get_property invalidation.
        # Do not retain unrequested properties from the previous state.
        if system_changes:
            self.results = {}
        internal_results, biases = dict(), dict()
        if self.use_internal_calculator:
            internal_results, biases = self._calculate_internal(atoms)
            # ASE copies the info dictionary shallowly. Preserve a mutable
            # charge value so an in-place edit invalidates the cached result.
            if "charge" in atoms.info and not np.isscalar(atoms.info["charge"]):
                self.atoms.info["charge"] = np.copy(atoms.info["charge"])
        # External ASE calculators often only implement energy/forces; do not
        # pass dipole/charges even if the caller requested them.
        external_calculator_properties = [
            p for p in properties if p in ("energy", "forces")
        ]
        external_results = dict()
        if self.use_external_calculator and external_calculator_properties:
            self.external_calculator.calculate(
                atoms,
                properties=external_calculator_properties,
                system_changes=system_changes,
            )
            for property in external_calculator_properties:
                external_results[property] = self.external_calculator.results[property]

        if self._joint_stress:
            properties = self.implemented_properties
        elif (self.use_internal_calculator and not self.use_external_calculator
                and ("energy" in properties or "forces" in properties)):
            # The internal step already produced both. Reading the energy
            # after a force call (e.g. the MD logger) needs no second step.
            properties = dict.fromkeys((*properties, "energy", "forces"))
        for property in properties:
            if self.use_external_calculator and property in external_calculator_properties:
                if self.internal_calculator_weight == 0:
                    self.results[property] = self.external_calculator_weight * external_results[property]
                else:
                    self.results[property] = self.internal_calculator_weight * internal_results[property] + self.external_calculator_weight * external_results[property]
            elif property in internal_results:
                self.results[property] = self.internal_calculator_weight * internal_results[property]
            else:
                # Fully external shell: skip properties the external calc does not provide
                continue

            if self.uncertainty_calculator_config is not None and property in ["energy", "forces"]:
                self.results[property] += biases[property]


def get_patched_calculator(calculator_patch_module: object, external_calculator_config: Optional[Dict[str, Any]]=None) -> Calculator:
    external_calculator_name = external_calculator_config.get("name", None)
    if external_calculator_name is not None:
        if hasattr(calculator_patch_module, f"get_{external_calculator_name}"):
            external_calculator = getattr(calculator_patch_module, f"get_{external_calculator_name}")(
                **external_calculator_config.get("params", dict())
            )
        elif hasattr(calculator_patch_module, external_calculator_name):
            external_calculator = getattr(calculator_patch_module, external_calculator_name)
    else:
        raise ValueError("External calculator name not specified!")
    return external_calculator


def get_calculator(model_dir: str, device: str="cuda", dtype: str="float64", model_config_path: Optional[str] = None, calculator_patch: Optional[str] = None, neighbor_list_type: Optional[str]="full", Hartree_in_E: Optional[float]=None, internal_calculator_weight: float=1.0, uncertainty_calculator_config: Optional[Dict[str, Any]]=None, external_calculator: Optional[Calculator]=None, external_calculator_config: Optional[Dict[str, Any]]=None, neighbor_list_cutoff: Optional[float]=None, neighbor_list_skin: float=0.0, use_fused_kernels: bool=True, Bohr_in_R: Optional[float]=None, md_edge_limit: int=0):
    from ..models import get_model_str, build_model, get_pretrain_path
    from ..utils import YamlHandler, logger
    from .trainer import DTYPE_MAPPING, _load_state_dict
    device = torch.device(device)
    dtype = DTYPE_MAPPING[dtype]
    if model_config_path is None:
        model_config_path = os.path.join(model_dir, 'config.yaml')
    model_config = YamlHandler(model_config_path).read_yaml()
    logger.info('Model Config: {}'.format(model_config))
    transform = Transform(model_config.Datahub.transforms, simulation_mode=True)
    if calculator_patch is not None:
        calculator_patch_module = _init_patch_module(calculator_patch)
        logger.info(f"Initialized calculator patch module: {calculator_patch}")
    else:
        calculator_patch_module = None
    if calculator_patch_module is not None:
        external_calculator_name = external_calculator_config.get("name", None)
        external_calculator = get_patched_calculator(calculator_patch_module, external_calculator_config)
        logger.info(f"Initialized external calculator: {external_calculator_name}")
    else:
        external_calculator = None
    for FF_key, FF_params in (model_config.Modelhub.internal_FFs | model_config.Modelhub.external_FFs).items():
        if FF_params.get("active", False):
            model_str = get_model_str(FF_key, FF_params)
            model = build_model(FF_params.architecture, FF_params.get("layers"), FF_params.get("build_params"))
            model_path = get_pretrain_path(os.path.join(model_dir, model_str), "best")
            model = model.to(device=device, dtype=dtype)
            _load_state_dict(model, device, model_path, inference=True)
            model.eval()
            calculator = ASECalculator(
                model=model,
                device=device,
                dtype=dtype,
                transform=transform,
                neighbor_list_type=neighbor_list_type,
                neighbor_list_cutoff=neighbor_list_cutoff,
                neighbor_list_skin=neighbor_list_skin,
                use_fused_kernels=use_fused_kernels,
                md_edge_limit=md_edge_limit,
                Hartree_in_E=Hartree_in_E,
                Bohr_in_R=Bohr_in_R,
                internal_calculator_weight=internal_calculator_weight,
                uncertainty_calculator_config=uncertainty_calculator_config,
                external_calculator=external_calculator,
                external_calculator_config=external_calculator_config
            )
            calculator.freeze_inference_weights()
            return calculator
    raise ValueError("The model configuration has no active force field.")
