"""TeraChem conversion from an installed CLI or a Python file group."""

import json
import pickle
import sys

import numpy as np
import pytest

from enerzyme.cli import main
from enerzyme.data.terachem import convert_manifest, picklizer


def test_convert_terachem(tmp_path, monkeypatch):
    root = tmp_path / "input"
    root.mkdir()
    (root / "at.xyz").write_text("1\nhydrogen\nH 0 0 0\n")
    (root / "grad.xyz").write_text("1\nA B C D E F -1.5\nH 0.5291772108 0 0\n")
    (root / "atomic.chrg").write_text("H 0 0 0 0.123\n")
    (root / "dipole").write_text("\n" * 5 + "2 0 1\n")
    paths = dict(coord="at.xyz", grad="grad.xyz", chrg="atomic.chrg", dipole="dipole")
    src = root / "files.json"
    out = tmp_path / "train.pkl"
    src.write_text(json.dumps([paths]))
    monkeypatch.setattr(sys, "argv", ["enerzyme", "collect-terachem", str(src), "--output", str(out), "--charge", "-1"])
    assert main() == 0
    row, = pickle.loads(out.read_bytes())
    assert row["atom_type"] == ["H"] and row["energy"] == -1.5 and row["total_chrg"] == -1
    np.testing.assert_array_equal(row["grad"], [[1, 0, 0]])
    np.testing.assert_array_equal(row["chrg"], [.123])
    np.testing.assert_allclose(row["dipole"], [.4163886, 0, .2081943])
    with pytest.raises(SystemExit, match="2"):
        main()


def test_optional_label_and_validation(tmp_path):
    xyz = tmp_path / "at.xyz"
    xyz.write_text("1\n-123.456\nH 1 2 3\n")
    out = tmp_path / "train.pkl"
    item = dict(coord=xyz, energy=xyz, description="ok")
    row, = picklizer([item], out, use_dipole=False, use_chrg=False)
    assert row["description"] == "ok" and row["energy"] == -123.456 and "dipole" not in row
    src = tmp_path / "files.json"
    src.write_text(json.dumps([dict(coord="at.xyz", energy="at.xyz"), dict(coord="at.xyz", grad="other")]))
    with pytest.raises(ValueError, match="same file keys"):
        convert_manifest(src, tmp_path / "bad.pkl")
    for bad in ["1\n-1\nH 1 2 nan\n", "2\n-1\nH 1 2 3\n", "1\ninf\nH 1 2 3\n"]:
        xyz.write_text(bad)
        with pytest.raises(ValueError):
            picklizer([item], tmp_path / "bad.pkl", use_dipole=False, use_chrg=False)
        assert not (tmp_path / "bad.pkl").exists()
