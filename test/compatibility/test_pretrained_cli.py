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
