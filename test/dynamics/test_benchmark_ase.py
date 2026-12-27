"""Check the installed ASE timer and the real checkpoint loader together."""

import json
import sys

from ase import Atoms
from ase.io import write
import pytest
import torch
import yaml

from enerzyme.cli import main
from enerzyme.diagnostics import benchmark_ase
from enerzyme.models.ff import build_model
from enerzyme.tasks.calculator import get_calculator


def test_ase_publisher_calculator_uses_the_same_rounds_without_enerzyme_metadata():
    from ase.calculators.emt import EMT

    class Counted(EMT):
        calls = 0

        def calculate(self, atoms, properties):
            self.calls += 1
            return super().calculate(atoms, properties)

    calc = Counted()
    frame = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.7]])
    with pytest.raises(ValueError, match="device"):
        benchmark_ase(calc, frame)
    calc.device = torch.device("cpu")
    with pytest.raises(ValueError, match="replay_edges"):
        benchmark_ase(calc, frame, replay_edges=4)
    assert calc.calls == 0
    calc.default_dtype = "float64"
    report = benchmark_ase(calc, [frame, frame.copy()], rounds=3)
    assert calc.calls == 8 and report["frames"] == 2
    assert report["dtype"] == "float64" and report["median_ms_per_frame"] > 0
    assert all(report[k] is None for k in ("neighbor_list", "cutoff", "skin", "md_edge_limit", "fused_kernels"))
    assert json.loads(json.dumps(report, allow_nan=False)) == report


@pytest.fixture
def training_output(tmp_path):
    settings = {"architecture": "PaiNN", "active": True, "suffix": None}
    config = {"Datahub": {"transforms": {}}, "Modelhub": {"internal_FFs": {"FF01": settings}}}
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(config))
    model = build_model("PaiNN", verbose=0).double()
    folder = tmp_path / "FF01-PaiNN"
    folder.mkdir()
    torch.save({"model_state_dict": model.state_dict()}, folder / "model_best.pth")
    atoms = Atoms("OH2", positions=[[0., 0., .01], [.75, .13, .1], [-.25, .9, .1]])
    # Repeated frames must execute the calculator, not serve the ASE cache.
    data = tmp_path / "steps.extxyz"
    write(data, [atoms, atoms.copy()])
    return tmp_path, data, atoms


def test_ase_rounds_call_calculate_and_check_every_frame(training_output, monkeypatch):
    folder, _, atoms = training_output
    calculator = get_calculator(str(folder), device="cpu")
    original = calculator.calculate
    calls = []

    def step(frame, properties):
        calls.append(properties)
        original(frame, properties=properties)

    monkeypatch.setattr(calculator, "calculate", step)
    report = benchmark_ase(calculator, iter([atoms, atoms.copy()]), rounds=3)
    assert calls == [["energy", "forces"]]*8
    assert report["frames"] == report["warmup_frames"] == 2
    assert report["median_ms_per_frame"] == sorted(report["mean_ms_per_frame_by_round"])[1] > 0
    assert report["first_frame_ms"] > 0 and report["dtype"] == "float64"
    assert report["device"] == "cpu" and report["fused_kernels"]
    assert json.loads(json.dumps(report, allow_nan=False)) == report
    for frames, rounds in (([], 1), ([Atoms()], 1), (atoms, False)):
        with pytest.raises(ValueError):
            benchmark_ase(calculator, frames, rounds=rounds)
    empty = folder / "empty.xyz"
    empty.touch()
    with pytest.raises(ValueError):
        benchmark_ase(calculator, empty)

    def invalid(frame, properties):
        if frame is not atoms:
            calculator.results["forces"][0, 0] = float("nan")

    monkeypatch.setattr(calculator, "calculate", invalid)
    with pytest.raises(ValueError, match="frame 1"):
        benchmark_ase(calculator, [atoms, atoms.copy()], rounds=1)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))])
def test_cli_reports_full_and_cutoff_settings(training_output, monkeypatch, capsys, device):
    folder, data, _ = training_output

    def run(*args):
        monkeypatch.setattr(sys, "argv", ["enerzyme", "benchmark-ase", str(folder), str(data), "--rounds", "1",
                                          "--device", device, *map(str, args)])
        return main()

    capsys.readouterr()
    assert run("--dtype", "float32", "--no-fused-kernels", "--json") == 0
    report = json.loads(capsys.readouterr().out)
    assert report["dtype"] == "float32" and report["neighbor_list"] == "full"
    assert not report["fused_kernels"] and ("peak_allocated_GiB" in report) == (device == "cuda")
    out = folder / "times.json"
    assert run("--neighbor-list", "cutoff", "--cutoff", "5", "--skin", ".3", "--output", out) == 0
    result = json.loads(out.read_text())
    assert result["cutoff"] == 5. and result["skin"] == .3 and result["frames"] == 2
    for args in (["--rounds", "0"], ["--output", out], ["--neighbor-list", "cutoff"], ["--cutoff", "5"]):
        with pytest.raises(SystemExit, match="2"):
            run(*args)
    assert result == json.loads(out.read_text())


def test_missing_active_model(tmp_path):
    (tmp_path / "config.yaml").write_text(yaml.safe_dump({
        "Datahub": {"transforms": {}}, "Modelhub": {"internal_FFs": {"FF01": {"active": False}}}}))
    with pytest.raises(ValueError, match="active force field"):
        get_calculator(str(tmp_path), device="cpu")


def test_cli_ase_stress_uses_periodic_energy_force_checkpoint(training_output, monkeypatch, capsys):
    folder, data, atoms = training_output
    atoms.set_pbc(True)
    atoms.set_cell([10., 11., 12.])
    write(data, [atoms, atoms.copy()])
    monkeypatch.setattr(sys, "argv", ["enerzyme", "benchmark-ase", str(folder), str(data), "--rounds", "1",
                                      "--neighbor-list", "cutoff", "--cutoff", "8", "--stress", "--json"])
    assert main() == 0
    result = json.loads(capsys.readouterr().out)
    assert result["properties"] == ["energy", "forces", "stress"]
    assert result["frames"] == 2 and result["median_ms_per_frame"] > 0


def test_replay_on_cpu_and_invalid_capacity_are_rejected(training_output):
    folder, _, atoms = training_output
    calc = get_calculator(str(folder), device="cpu")
    with pytest.raises(ValueError, match="CUDA potential"):
        calc.with_force_replay(atoms, edge_capacity=16)
    with pytest.raises(ValueError, match="capacity"):
        benchmark_ase(calc, atoms, rounds=1, replay_edges=0)
    with pytest.raises(ValueError, match="requires replay_edges"):
        benchmark_ase(calc, atoms, active_capacity=2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA graph capture")
@pytest.mark.parametrize("periodic", [False, True])
def test_replay_on_ase_neighbors_and_frozen_weights(periodic):
    from copy import copy
    from enerzyme.certification import load_model
    from enerzyme.tasks.calculator import ASECalculator

    net = load_model("painn", device="cuda", block_backend="recipe", init_seed=45, dtype=torch.float64)
    cutoff = net.pre_sequence[1].cutoff_sr
    options = dict(neighbor_list_type="cutoff", neighbor_list_cutoff=cutoff) if periodic else {}
    calc = ASECalculator(net, device="cuda", dtype=torch.float64, **options)

    def frame(dx):
        return Atoms("HOH", positions=[[.1, 0., .3], [.9, .1, .2], [dx, .01, .4]], pbc=periodic, cell=[2.2*cutoff]*3)

    xs = [frame(x * cutoff) for x in (1.9, .7, 1.15, 1.9)]
    # Move one endpoint to the half-cell. Only the middle frame now
    # has six active rows, while the candidate list fits throughout.
    sparse = frame(1.1 * cutoff)
    compact = benchmark_ase(calc, [sparse, xs[1], sparse], rounds=2, replay_edges=10, active_capacity=4)["replay"]
    assert compact["hits"] == 4 and compact["misses"] == 2 and compact["active_capacity"] == 4
    assert compact["max_abs_energy_eV"] < 1.e-8 and compact["max_abs_force_eV_per_angstrom"] < 1.e-8
    rep = benchmark_ase(calc, xs, rounds=2, replay_edges=10)
    assert rep["replay"]["hits"] == 8 and rep["replay"]["misses"] == 0
    assert rep["replay"]["max_abs_energy_eV"] < 1.e-8 and rep["replay"]["max_abs_force_eV_per_angstrom"] < 1.e-8
    assert calc.force_replay_counts == (0, 0)
    captured = calc.with_force_replay(xs[0], edge_capacity=10)
    with pytest.raises(TypeError, match="trajectory"):
        copy(captured)
    with torch.no_grad():
        for p in calc.model.parameters():
            p.zero_()
    xs[0].calc = captured
    torch.testing.assert_close(torch.tensor(xs[0].get_forces()), torch.tensor(calc.results["forces"]))
    changed = xs[0].copy()
    changed.numbers[0] = 6
    with pytest.raises(ValueError, match="species"):
        captured.calculate(changed)
