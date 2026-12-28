"""Installed release readers and numerical checks on matched ASE inputs."""

import hashlib
import json
import sys

import numpy as np
import pytest


def command(monkeypatch, *args):
    from enerzyme.cli import main

    monkeypatch.setattr(sys, "argv", ["enerzyme", *map(str, args)])
    return main()


def test_pretrained_examples_and_isolated_reader(monkeypatch, tmp_path):
    import yaml

    for model in ("mace", "tauri", "uma"):
        output = tmp_path / (model + ".yaml")
        assert command(monkeypatch, "examples", "pretrained_md/" + output.name, "--output", output) == 0
        assert yaml.safe_load(output.read_text())["Simulation"]["pretrained"]["name"]
    source, target = tmp_path / "weights.model", tmp_path / "export.pt"
    source.write_bytes(b"wrong checkpoint")
    result = command(monkeypatch, "pretrained", "--reader", sys.executable,
                     "convert", "mace-polar-1-s", source, target)
    assert result == 2 and not target.exists()


def test_convert_exact_checked_bytes_and_exclusive_output(monkeypatch, tmp_path):
    import torch
    from enerzyme.diagnostics import pretrained

    source, target = tmp_path / "weights.model", tmp_path / "export.pt"
    model = torch.nn.Linear(2, 1)
    torch.save(model, source)
    args = ("pretrained", "convert", "mace-polar-1-s", source, target)
    with pytest.raises(SystemExit, match="2"):
        command(monkeypatch, *args)
    assert not target.exists()
    monkeypatch.setitem(pretrained.RELEASE_DIGESTS, "mace-polar-1-s", hashlib.sha256(source.read_bytes()).hexdigest())
    assert command(monkeypatch, *args) == 0
    info = torch.load(target, weights_only=True)
    assert info["learned"] == ["weight", "bias"] and info["model"] == "mace-polar-1-s"
    torch.testing.assert_close(info["state"], model.state_dict())
    with pytest.raises(SystemExit, match="2"):
        command(monkeypatch, *args)


@pytest.mark.parametrize("backend", ["upstream", "upstream-flash"])
@pytest.mark.parametrize("precision", ["float64", "mixed", "float32"])
def test_tauri_reader_scopes_coordinate_precision_to_trajectory(monkeypatch, tmp_path, backend, precision):
    from contextlib import contextmanager
    from types import SimpleNamespace
    from enerzyme.diagnostics import pretrained, trajectory

    events = []

    @contextmanager
    def enable_x64():
        events.append("on")
        try:
            yield
        finally:
            events.append("off")

    monkeypatch.setitem(sys.modules, "jax", SimpleNamespace(enable_x64=enable_x64))
    monkeypatch.setattr(pretrained, "tauri_source", lambda source, name: source)
    monkeypatch.setattr(trajectory, "record", lambda args: events.append(args.precision))
    assert command(monkeypatch, "pretrained", "record", "--backend", backend, "--model",
                   "so3lr-tauri-s-2606", "--checkpoint", "source", "--precision", precision,
                   "--output", tmp_path, "example.extxyz") == 0
    assert events == ([precision] if precision == "float32" else ["on", precision, "off"])


def _record(monkeypatch, tmp_path, steps=1):
    from ase import Atoms
    from ase.calculators.lj import LennardJones
    from ase.io import write
    from enerzyme.diagnostics import trajectory

    monkeypatch.setattr(trajectory, "calculator", lambda args: LennardJones())
    atoms = Atoms("HH", positions=[[0, 0, 0], [1.2, .1, 0]])
    path = tmp_path / "atoms.extxyz"
    write(path, atoms)
    args = ("pretrained", "record", "--backend", "enerzyme", "--model", "mace-polar-1-s",
            "--checkpoint", "sample.pt", "--precision", "float64", "--device", "cpu", "--steps", steps, path)
    if steps:
        with pytest.raises(SystemExit, match="2"):
            command(monkeypatch, *args, "--output", tmp_path / "missing")
        atoms.set_momenta(np.zeros_like(atoms.positions))
        write(path, atoms)
    a, b = tmp_path / "a", tmp_path / "b"
    for directory in (a, b):
        assert command(monkeypatch, *args, "--output", directory) == 0
    with pytest.raises(SystemExit, match="2"):
        command(monkeypatch, *args, "--output", b)
    return ("pretrained", "compare", a, b, "--energy-mev", 0, "--force-rms", 0,
            "--force-max", 0, "--position-max", 0)


@pytest.mark.parametrize("steps", [0, 2])
def test_release_comparison_and_tolerance_failure(monkeypatch, tmp_path, steps):
    args = _record(monkeypatch, tmp_path, steps=steps)
    output = tmp_path / "report.json"
    assert command(monkeypatch, *args, "--output", output) == 0
    case = json.loads(output.read_text())["cases"]["atoms"]
    assert case["passed"] and case["md_steps"] == steps
    assert case["reference"] == case["candidate"] == dict(backend="enerzyme", precision="float64", field="default")
    assert ("trajectory" in case) == bool(steps)
    record = tmp_path / "b/atoms.npz"
    with np.load(record) as saved:
        data = dict(saved)
    data["energy"][1] += 0.25
    np.savez(record, **data)
    failed = tmp_path / "failed.json"
    assert command(monkeypatch, *args, "--output", failed) == 1
    case = json.loads(failed.read_text())["cases"]["atoms"]
    assert not case["passed"] and case["fixed"]["e_meV_atom"] == pytest.approx(125.)


def test_pretrained_mismatches_are_never_comparable(monkeypatch, tmp_path):
    args = _record(monkeypatch, tmp_path)
    record = tmp_path / "b/atoms.npz"
    with np.load(record) as saved:
        data = dict(saved)
    output = tmp_path / "report.json"
    for key, invalid in (("momenta", data["momenta"] + 1), ("dt_fs", .2), ("masses", data["masses"] + 1),
                         ("charge", 1.), ("positions", data["positions"] * .5),
                         ("forces", data["forces"][:, 1:]), ("energy", np.full(3, np.nan)),
                         ("forces", np.zeros_like(data["forces"], dtype=np.uint8)),
                         ("numbers", np.array([0, 1])), ("multiplicity", np.array([1.])),
                         ("precision", np.array(32)), ("masses", np.zeros(2))):
        np.savez(record, **{**data, key: invalid})
        with pytest.raises(SystemExit, match="2"):
            command(monkeypatch, *args, "--output", output)
        assert not output.exists()
    del data["model"]
    np.savez(record, **data)
    with pytest.raises(SystemExit, match="2"):
        command(monkeypatch, *args, "--output", output)
    with record.open("wb") as out:
        np.save(out, np.arange(3))
    with pytest.raises(SystemExit, match="2"):
        command(monkeypatch, *args, "--output", output)
    assert not output.exists()


def test_rotations_do_not_change_the_input_or_random_state():
    from ase import Atoms
    from ase.calculators.lj import LennardJones
    from enerzyme.diagnostics import measure_ase_rotations

    x = np.array([[0., 0., 0.], [1.2, .1, 0.], [1., 1.3, .3]])
    m = Atoms("H3", positions=x, info={"charge": -1, "spin": 2})
    original = m.calc = LennardJones()
    rng = np.random.get_state()
    result = measure_ase_rotations(LennardJones(), m, 3)
    np.testing.assert_equal(np.random.get_state(), rng)
    np.testing.assert_array_equal(m.positions, x)
    assert m.calc is original and m.info == {"charge": -1, "spin": 2}
    assert result["max_force_eV_per_A"] < 1e-12 and result["max_energy_eV"] < 1e-12
    assert result["charge"] == -1 and result["multiplicity"] == 2
    assert len(result["E_eV"]) == len(result["Fa_eV_per_A"]) == 4
    result = json.loads(json.dumps(result))
    changed = measure_ase_rotations(LennardJones(epsilon=2), m, 3, reference=result)
    assert changed["max_force_eV_per_A"] < 1e-12
    assert changed["same_pose"]["max_force_eV_per_A"] == pytest.approx(result["force_norm"])
    assert changed["same_pose"]["max_energy_eV"] == pytest.approx(abs(result["E_eV"][0]))


def test_rotations_expose_a_fixed_direction_and_reject_bad_forces():
    from ase import Atoms
    from ase.calculators.calculator import Calculator
    from enerzyme.diagnostics import measure_ase_rotations

    class FixedAxis(Calculator):
        implemented_properties = ["energy", "forces"]

        def calculate(self, atoms, properties, system_changes):
            self.results = dict(energy=float(atoms.positions[0, 0]), forces=np.array([[-1., 0., 0.]]))

    m = Atoms("He", positions=[[1, 0, 0]])
    r = measure_ase_rotations(FixedAxis(), m, 6, seed=1)
    q = np.array(r["matrices"])
    assert r["max_energy_eV"] == pytest.approx(1-q[:, 0, 0].min())
    assert r["max_force_eV_per_A"] == pytest.approx(np.sqrt(2*r["max_energy_eV"]))
    assert r["worst_rotation"] == q[:, 0, 0].argmin() > 0
    for key, value in (("positions", [[2., 0., 0.]]), ("multiplicity", 3), ("charge", -1.),
                       ("numbers", [6]), ("seed", 23), ("matrices", q[:-1].tolist()),
                       ("E_eV", [np.nan]*7), ("Fa_eV_per_A", np.zeros((7, 3)).tolist())):
        with pytest.raises(ValueError):
            measure_ase_rotations(FixedAxis(), m, 6, seed=1, reference={**r, key: value})
    for rotations, seed in ((0, 42), (1, -1), (True, 1), (1, 2**32)):
        with pytest.raises(ValueError):
            measure_ase_rotations(FixedAxis(), m, rotations, seed=seed)
    with pytest.raises(ValueError, match="forces"):
        measure_ase_rotations(FixedAxis(), Atoms("He2"), 1)
    m.pbc = True
    with pytest.raises(ValueError, match="nonperiodic"):
        measure_ase_rotations(FixedAxis(), m)


def test_rotations_refuse_invalid_inputs_and_outputs():
    from ase import Atoms
    from ase.calculators.calculator import Calculator
    from ase.constraints import FixAtoms
    from enerzyme.diagnostics import measure_ase_rotations

    class Constant(Calculator):
        implemented_properties = ["energy", "forces"]

        def calculate(self, atoms, properties, system_changes):
            self.results = self.parameters.copy()

    for molecule in (Atoms(), Atoms("He", constraint=FixAtoms(indices=[0])),
                     Atoms("He", info=dict(spin=1, multiplicity=2)),
                     Atoms("He", info=dict(charge=np.inf)), Atoms("He", info=dict(multiplicity=0.5))):
        with pytest.raises(ValueError):
            measure_ase_rotations(Constant(), molecule, 1)
    for energy, forces in ((np.inf, np.zeros((1, 3))), (1j, np.zeros((1, 3))), (0, np.full((1, 3), np.nan))):
        with pytest.raises(ValueError, match="finite real"):
            measure_ase_rotations(Constant(energy=energy, forces=forces), Atoms("He"), 1)


def test_pretrained_rotations_cli_and_saved_pose_comparison(monkeypatch, tmp_path):
    from ase import Atoms
    from ase.calculators.lj import LennardJones
    from ase.io import write
    from enerzyme.diagnostics import trajectory

    def calculator(args):
        assert args.device == "cpu" and args.backend == "enerzyme"
        return LennardJones(epsilon=2 if args.electrostatics_backend == "analytic" else 1)

    monkeypatch.setattr(trajectory, "calculator", calculator)
    src = tmp_path / "molecule.extxyz"
    write(src, [Atoms("He"), Atoms("HH", positions=[[0, 0, 0], [1.2, .1, 0]])])
    weights = tmp_path / "example.pt"
    weights.write_bytes(b"example")
    base = ("pretrained", "rotations", "--checkpoint", weights, "--model", "mace-polar-1-m",
            "--rotations", 2, "--frame", 1, src)
    original, changed = tmp_path / "a.json", tmp_path / "b.json"
    assert command(monkeypatch, *base, "--output", original) == 0
    assert command(monkeypatch, *base, "--output", changed, "--reference", original,
                   "--electrostatics-backend", "analytic") == 0
    check = json.loads(changed.read_text())
    assert check["reference"]["field"] == "default" and check["field"] == "analytic"
    assert check["device"] == check["reference"]["device"] == "cpu"
    assert check["checkpoint_sha256"] == hashlib.sha256(b"example").hexdigest()
    assert check["same_pose"]["max_force_eV_per_A"] > 1
    assert check["max_force_eV_per_A"] < 1e-12
    for extra in (("--seed", 3), ("--model", "mace-polar-1-l"), ("--frame", 4)):
        fail = tmp_path / "invalid.json"
        with pytest.raises(SystemExit, match="2"):
            command(monkeypatch, *base, "--output", fail, "--reference", original, *extra)
        assert not fail.exists()
    with pytest.raises(SystemExit, match="2"):
        command(monkeypatch, *base, "--output", changed)


def test_tauri_rotations_require_the_same_long_range_cutoff(monkeypatch, tmp_path, capsys):
    from ase import Atoms
    from ase.calculators.lj import LennardJones
    from ase.io import write
    from enerzyme.diagnostics import trajectory

    monkeypatch.setattr(trajectory, "calculator", lambda args: LennardJones())
    src = tmp_path / "molecule.extxyz"
    write(src, Atoms("HH", positions=[[0, 0, 0], [1.2, 0, 0]]))
    weights = tmp_path / "example.npz"
    weights.write_bytes(b"example")
    base = ("pretrained", "rotations", "--checkpoint", weights, "--model", "so3lr-tauri-s-2606",
            "--rotations", 2, src)
    original, other, failed = (tmp_path / name for name in ("a.json", "b.json", "invalid.json"))
    assert command(monkeypatch, *base, "--output", original, "--cutoff", 12) == 0
    assert command(monkeypatch, *base, "--reference", original, "--output", other, "--cutoff", 12) == 0
    result = json.loads(other.read_text())
    assert result["reference"]["lr_cutoff"] == result["lr_cutoff"] == 12
    for cutoff in (12, None):
        record = json.loads(original.read_text())
        if cutoff is None:
            record.pop("lr_cutoff")
            original.write_text(json.dumps(record))
        with pytest.raises(SystemExit, match="2"):
            command(monkeypatch, *base, "--reference", original, "--output", failed)
        assert "same long-range cutoff" in capsys.readouterr().err
        assert not failed.exists()
