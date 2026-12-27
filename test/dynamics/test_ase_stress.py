"""ASE stress from one joint energy and strain derivative per state."""
from unittest.mock import patch

import numpy as np
import pytest
import torch
from ase import Atoms
from ase.units import Bohr, Hartree

from enerzyme.certification import load_model
from enerzyme.data.transform import Transform
from enerzyme.models.mp.nn.md_kernels import md_kernel_settings
from enerzyme.models.mp.stress import energy_forces_stress
from enerzyme.tasks.calculator import ASECalculator


def system(device, *, enabled=True, atomic_energy=None):
    model = load_model("painn", device=device, dtype=torch.double, block_backend="recipe", init_seed=45)
    r = model.pre_sequence[1].cutoff_sr
    # Positions in Bohr, training energies in normalized Hartree, ASE in Å and eV.
    config = dict(energy_unit_conversion=dict(old_unit="eV", new_unit="Hartree"),
                  total_energy_normalization=dict(scale=2.4, shift=.3), negative_gradient=True)
    if atomic_energy is not None:
        config["atomic_energy"] = atomic_energy
    transform = Transform(config, simulation_mode=True, read_only=True)
    calc = ASECalculator(model, device=device, dtype=torch.double, Bohr_in_R=1., transform=transform,
                         neighbor_list_type="cutoff", neighbor_list_cutoff=r, neighbor_list_skin=.25,
                         internal_calculator_weight=.7, use_fused_kernels=enabled)
    lattice = np.array([[2.2*r, .35, -.07], [.14, 2.3*r, -.1], [0., .3, 2.4*r]]) * Bohr
    xyz = np.array([[.1, .25, .3], [.9, .1, .2], [1.9*r, .01, .4]]) * Bohr
    return calc, Atoms("HOH", positions=xyz, pbc=True, cell=lattice)


def test_periodic_stress_matches_ase_energy_strain_and_caches_one_state(tmp_path):
    reference = tmp_path / "reference.csv"
    reference.write_text("atom_type,atomic_energy\nH,1.2\nO,7.0\n")
    plain, atoms = system("cpu", atomic_energy=reference)
    atoms.calc = plain
    energy, forces = atoms.get_potential_energy(), atoms.get_forces()
    joint = plain.with_stress()
    assert "stress" not in plain.implemented_properties and not joint.results

    def energy_at(strain):
        frame = atoms.copy()
        frame.set_cell(atoms.cell.array @ (np.eye(3) + strain), scale_atoms=True)
        frame.calc = plain
        return frame.get_potential_energy()

    numeric = []
    step = 1.e-5
    for i, j in ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)):
        slope = np.zeros((3, 3))
        slope[i, j] = slope[j, i] = step if i == j else step / 2
        numeric.append((energy_at(slope) - energy_at(-slope)) / (2 * step * atoms.get_volume()))

    atoms.calc = joint
    with patch.object(joint, "_energy_forces", wraps=joint._energy_forces) as evaluate:
        stress = atoms.get_stress()
        np.testing.assert_allclose(stress, numeric, rtol=5.e-6, atol=5.e-8)
        np.testing.assert_allclose(atoms.get_forces(), forces, atol=1.e-10)
        assert atoms.get_potential_energy() == pytest.approx(energy, abs=1.e-10)
        assert evaluate.call_count == 1
        atoms.cell *= 1.02
        assert atoms.get_potential_energy() != energy
        assert not np.allclose(atoms.get_stress(), stress)
        assert evaluate.call_count == 2
    atoms.pbc[0] = False
    with pytest.raises(ValueError, match="fully periodic"):
        atoms.get_stress()
    for config in ({"negative_gradient": True}, {"uniform_qs_init": True}):
        plain.transform = Transform(config)
        with pytest.raises(ValueError, match="simulation_mode"):
            plain.with_stress()


def test_ase_stress_checks_all_frames_before_timing(monkeypatch):
    from enerzyme.diagnostics import benchmark_ase

    calc, atoms = system("cpu")
    joint = calc.with_stress()
    original = joint.calculate

    def corrupt(frame, properties):
        original(frame, properties=properties)
        if frame is not atoms:
            joint.results["stress"][4] = np.nan

    monkeypatch.setattr(joint, "calculate", corrupt)
    with pytest.raises(ValueError, match="stress components on frame 1"):
        benchmark_ase(joint, [atoms, atoms.copy()], rounds=1)


def test_eager_stress_keeps_electronic_state_and_checks_physical_cutoffs():
    model = load_model("so3lr", init_seed=241, dtype=torch.double).requires_grad_(False)
    plain = ASECalculator(model, device="cpu", dtype=torch.double, Hartree_in_E=Hartree,
                          neighbor_list_type="cutoff", neighbor_list_cutoff=12., use_fused_kernels=False)
    atoms = Atoms("H2O", positions=[[.9, .1, 0.], [-.3, .9, 0.], [0., 0., 0.]], cell=[30.]*3, pbc=True)
    atoms.calc = plain.with_stress()
    seen = []

    def observe(net, batch):
        seen.append((batch["Q"].item(), batch["S"].item(), md_kernel_settings()["enabled"]))
        return energy_forces_stress(net, batch)

    with patch("enerzyme.models.mp.stress.energy_forces_stress", observe):
        first = atoms.get_stress()
        atoms.info["multiplicity"] = 3
        assert not np.array_equal(first, atoms.get_stress())
        atoms.info["charge"] = 1.
        atoms.get_forces()
    assert seen == [(0., 0., False), (0., 2., False), (1., 2., False)]
    # A previously cached result cannot mask an inconsistent state.
    atoms.info["S"] = 0
    with pytest.raises(ValueError, match="multiplicity"):
        atoms.get_forces()
    plain.neighbor_list_cutoff = model.pre_sequence[1].cutoff_sr
    with pytest.raises(ValueError, match="ElectrostaticEnergy"):
        plain.with_stress()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA graph capture")
@pytest.mark.parametrize("enabled", [True, False])
def test_ase_stress_replays_cell_and_images_and_retries_capacity(enabled):
    plain, atoms = system("cuda", enabled=enabled)
    eager = plain.with_stress()
    replay = eager.with_force_replay(atoms, edge_capacity=7)
    assert replay.use_fused_kernels is replay._force_replay._kernel_settings["enabled"] is enabled
    cell = atoms.cell.copy()
    for scale, counts in ((1., (1, 0)), (1.02, (2, 0)), (.65, (2, 1)), (1., (3, 1))):
        atoms.set_cell(cell.array * scale, scale_atoms=False)
        atoms.calc = eager
        want = atoms.get_stress(), atoms.get_forces(), atoms.get_potential_energy()
        atoms.calc = replay
        got = atoms.get_stress(), atoms.get_forces(), atoms.get_potential_energy()
        for x, y in zip(got, want):
            np.testing.assert_allclose(x, y, rtol=1.e-8, atol=1.e-8)
        assert replay.force_replay_counts == counts
    atoms.pbc[1] = False
    with pytest.raises(ValueError, match="fully periodic"):
        atoms.get_forces()
    assert replay.force_replay_counts == (3, 1)

    from enerzyme.diagnostics import benchmark_ase
    atoms.pbc = True
    report = benchmark_ase(eager, [atoms, atoms.copy()], rounds=1, replay_edges=7)
    assert report["replay"]["hits"] == 2 and not report["replay"]["misses"]
    assert report["replay"]["max_abs_stress_eV_per_angstrom3"] < 1.e-8
