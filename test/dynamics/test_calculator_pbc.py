import ase.io
import numpy as np
import pytest
import torch
from addict import Dict
from ase import Atoms
from ase.units import Bohr, Hartree

from enerzyme.data.transform import Transform
from enerzyme.models.layers.geometry import DistanceLayer
from enerzyme.tasks.calculator import ASECalculator
from enerzyme.tasks.server import Server
from enerzyme.tasks.simulator import Simulation


class PairEnergy(torch.nn.Module):
    def forward(self, inputs):
        distances = DistanceLayer().get_output(
            inputs["Ra"], inputs["idx_i"], inputs["idx_j"], inputs.get("offsets")
        )["Dij"]
        energy = distances.square().sum().view(1) / 4
        (forces,) = torch.autograd.grad(-energy, inputs["Ra"])
        return {"E": energy, "Fa": forces}


def test_simulation_and_server_use_the_periodic_image(tmp_path):
    atoms = Atoms("H2", positions=[[0.1, 0, 0], [3.9, 0, 0]], cell=[4, 5, 6], pbc=[True, False, False])
    xyz = tmp_path / "sample.extxyz"
    ase.io.write(xyz, atoms)
    model = PairEnergy()
    checkpoint = tmp_path / "model.pt"
    torch.save({"model_state_dict": model.state_dict()}, checkpoint)
    options = dict(neighbor_list="cutoff", neighbor_list_cutoff=0.6)
    config = Dict(
        System=dict(structure_file=str(xyz), charge=0, multiplicity=1),
        Simulation=dict(environment="ase", task="sp", **options), Server=options,
    )
    simulation = Simulation(config, model, checkpoint, str(tmp_path), Transform())
    server = Server(config, model, checkpoint, transform=Transform())
    forces = [[-0.2, 0, 0], [0.2, 0, 0]]

    for shift in (0.0, -4.0):
        simulation.system.positions[1, 0] = 3.9 + shift
        assert simulation.system.get_potential_energy() / Hartree == pytest.approx(0.02)
        np.testing.assert_allclose(simulation.system.get_forces() / Hartree, forces, atol=1e-12)
        outputs = server.calculate({"features": {
            "Ra": simulation.system.positions.tolist(), "Za": [1, 1],
            "cell": atoms.cell.tolist(), "pbc": atoms.pbc.tolist(),
        }})
        assert outputs["E"][0] == pytest.approx(0.02)
        np.testing.assert_allclose(outputs["Fa"][0], forces, atol=1e-12)

    simulation.system.positions[1, 0] = 3.9
    simulation.system.set_pbc(False)
    assert simulation.system.get_potential_energy() == 0.0
    np.testing.assert_array_equal(simulation.system.get_forces(), np.zeros((2, 3)))


def test_periodic_calculator_requires_cutoff_and_accepts_an_untransformed_model():
    atoms = Atoms("H2", positions=[[0.1, 0, 0], [3.9, 0, 0]], cell=[4, 5, 6], pbc=True)
    model = PairEnergy()
    atoms.calc = ASECalculator(model=model, dtype=torch.float64)
    with pytest.raises(ValueError, match="Periodic atoms require"):
        atoms.get_potential_energy()
    atoms.calc = ASECalculator(
        model=model, dtype=torch.float64, neighbor_list_type="cutoff", neighbor_list_cutoff=0.6,
    )
    assert atoms.get_potential_energy() / Hartree == pytest.approx(0.02)


def test_verlet_skin_tracks_periodic_images_cell_and_cutoff():
    atoms = Atoms("H2", positions=[[0.1, 0, 0], [3.55, 0, 0]], cell=[4., 6., 6.],
                  pbc=[True, False, False])
    options = dict(model=PairEnergy().eval(), dtype=torch.float64,
                   neighbor_list_type="cutoff", neighbor_list_cutoff=0.5)
    cached = ASECalculator(**options, neighbor_list_skin=0.8)
    reference = ASECalculator(**options)
    for x, length, periodic in [(3.55, 4., True), (3.62, 4., True), (-0.38, 4., True),
                                (3.65, 4.3, True), (3.65, 4., True), (3.65, 4., False)]:
        atoms.positions[1, 0] = x
        atoms.cell[0, 0] = length
        atoms.pbc[0] = periodic
        for calc in (cached, reference):
            calc.calculate(atoms, properties=["energy", "forces"])
        for prop in ("energy", "forces"):
            np.testing.assert_allclose(cached.results[prop], reference.results[prop], atol=1e-12)


@pytest.mark.parametrize("cached", [False, True])
def test_simulation_and_server_convert_periodic_bohr_geometry_and_forces(tmp_path, cached):
    atoms = Atoms("H2", positions=[[0, 0, 0], [3.5, 0, 0]], cell=[4, 5, 6], pbc=True)
    xyz = tmp_path / "sample.extxyz"
    ase.io.write(xyz, atoms)
    model = PairEnergy()
    checkpoint = tmp_path / "model.pt"
    torch.save({"model_state_dict": model.state_dict()}, checkpoint)
    options = dict(neighbor_list="cutoff", neighbor_list_cutoff=0.6 / Bohr,
                   neighbor_list_skin=0.2 / Bohr if cached else 0, Bohr_in_R=1, Hartree_in_E=Hartree)
    config = Dict(System=dict(structure_file=str(xyz), charge=0, multiplicity=1),
                  Simulation=dict(environment="ase", task="sp", **options), Server=options)
    sim = Simulation(config, model, checkpoint, str(tmp_path), Transform())
    server = Server(config, model, checkpoint, transform=Transform())

    for r in (0.5, 0.55, 0.65):
        sim.system.positions[1, 0] = 4 - r
        expected_e = 0.5 * (r / Bohr)**2 if r < 0.6 else 0.0
        expected_f = np.array([[-r, 0, 0], [r, 0, 0]]) / Bohr**2 if r < 0.6 else np.zeros((2, 3))
        assert sim.system.get_potential_energy() == pytest.approx(expected_e)
        np.testing.assert_allclose(sim.system.get_forces(), expected_f, atol=1e-12)
        outputs = server.calculate({"features": {
            "Za": [1, 1], "Ra": sim.system.positions, "cell": atoms.cell.array, "pbc": atoms.pbc,
        }})
        assert outputs["E"][0] == pytest.approx(expected_e)
        np.testing.assert_allclose(outputs["Fa"][0], expected_f * Bohr, atol=1e-12)


def test_molecular_calculator_uses_units_after_inverse_transform():
    model = PairEnergy()
    model.Hartree_in_E = 1.0
    model.Bohr_in_R = 1.0
    atoms = Atoms("H2", positions=[[0, 0, 0], [Bohr, 0, 0]])
    transform = Transform({"energy_unit_conversion": {"old_unit": "eV", "new_unit": "Hartree"}})
    atoms.calc = ASECalculator(model=model, dtype=torch.float64, transform=transform)
    assert atoms.get_potential_energy() == pytest.approx(0.5 * Hartree)
    np.testing.assert_allclose(atoms.get_forces(), [[Hartree / Bohr, 0, 0], [-Hartree / Bohr, 0, 0]], atol=1e-12)


def test_saved_model_units_reach_public_calculator(tmp_path):
    import yaml
    from enerzyme.models.ff import build_model, get_ff_core
    from enerzyme.tasks.calculator import get_calculator

    _, defaults, _ = get_ff_core("PaiNN")
    params = dict(defaults, dim_embedding=8, num_rbf=4, Hartree_in_E=Hartree, Bohr_in_R=1.0)
    model = build_model("PaiNN", build_params=params, verbose=0)
    model_dir = tmp_path / "ff-PaiNN"
    model_dir.mkdir()
    torch.save({"model_state_dict": model.state_dict()}, model_dir / "model_best.pth")
    config = {"Datahub": {"transforms": {}}, "Modelhub": {"external_FFs": {}, "internal_FFs": {
        "ff": {"architecture": "PaiNN", "suffix": None, "active": True, "layers": None, "build_params": params},
    }}}
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(config))
    calc = get_calculator(str(tmp_path), device="cpu")
    assert calc.E_conversion_factor == pytest.approx(1)
    assert calc.F_conversion_factor == pytest.approx(1 / Bohr)
    atoms = Atoms("H2", positions=[[0, 0, 0], [Bohr, 0, 0]])
    assert calc._prepare_input(atoms)["Ra"][1, 0].item() == pytest.approx(1)
