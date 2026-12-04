"""ASE calculators using the native Enerzyme pretrained molecular presets."""

import numpy as np
import torch
from ase.calculators.calculator import Calculator, all_changes
from ase.units import Hartree
from scipy.spatial import cKDTree


class NativeMolecularCalculator(Calculator):
    # Used by Enerzyme trajectory logging to convert ASE energies to Hartree.
    Hartree_in_E = Hartree
    implemented_properties = ["energy", "free_energy", "forces", "charges"]

    def __init__(self, model, device, dtype, mixed):
        super().__init__()
        self.model = model.to(device=device, dtype=dtype).eval().requires_grad_(False)
        self.device = torch.device(device)
        self.position_dtype = torch.float64 if mixed else dtype
        self.electronic_state = None

    def check_state(self, atoms, tol=1e-15):
        changes = super().check_state(atoms, tol)
        if self.electronic_state != self.state(atoms):
            changes.append("electronic_state")
        return changes

    @staticmethod
    def state(atoms):
        return float(atoms.info.get("charge", 0)), float(
            atoms.info.get("multiplicity", atoms.info.get("spin", 1))
        ) - 1

    def calculate(self, atoms=None, properties=None, system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        if np.any(self.atoms.pbc):
            raise ValueError("This pretrained preset requires a nonperiodic molecule")
        z = torch.as_tensor(self.atoms.numbers, device=self.device)
        xyz = self.atoms.positions
        pairs = cKDTree(xyz).query_pairs(self.model.cutoff, output_type="ndarray")
        send, recv = np.concatenate((pairs, pairs[:, ::-1]), axis=0).T
        order = np.argsort(recv, kind="stable")
        send, recv = [
            torch.as_tensor(v[order], device=self.device) for v in (send, recv)
        ]
        self.electronic_state = self.state(self.atoms)
        with torch.enable_grad():
            pos = torch.tensor(
                xyz, device=self.device, dtype=self.position_dtype, requires_grad=True
            )
            energy, q = self.model(z, pos, send, recv, *self.electronic_state)
            forces = -torch.autograd.grad(energy, pos)[0]
        self.results = dict(
            energy=energy.item(),
            free_energy=energy.item(),
            forces=forces.detach().cpu().numpy(),
            charges=q.detach().cpu().numpy(),
        )


def pretrained_calculator(
    model,
    checkpoint,
    device="cuda",
    default_dtype="float64",
    precision="mixed",
    atoms_per_block=64,
    lr_cutoff=100.0,
):
    """Load numeric weights produced by scripts/convert_public_md_weights.py."""
    if model == "so3lr-tauri-m-2606":
        from ..models.so3krates.tauri import TauriM

        network = TauriM(checkpoint, lr_cutoff, atoms_per_block)
        dtype_name = "float32" if precision == "mixed" else precision
        mixed = precision == "mixed"
    elif model == "mace-polar-1-s":
        from ..models.mace.polar_1s import Polar1S

        network = Polar1S(checkpoint, atoms_per_block)
        dtype_name, mixed = default_dtype, False
    else:
        raise ValueError(f"Unknown model {model!r}")
    if dtype_name not in ("float64", "float32"):
        raise ValueError(f"Unsupported precision {dtype_name!r}")
    return NativeMolecularCalculator(network, device, getattr(torch, dtype_name), mixed)
