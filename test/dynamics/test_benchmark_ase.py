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
