"""Release regression using independently evaluated, fixed reference forces."""

import json
import os
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms

from enerzyme.tasks.pretrained import pretrained_calculator


@pytest.mark.parametrize(
    "name,variable",
    [
        ("mace-polar-1-s", "ENERZYME_MACE_POLAR_1S"),
        ("so3lr-tauri-m-2606", "ENERZYME_SO3LR_TAURI_M"),
    ],
)
def test_charged_doublet(name, variable):
    checkpoint = os.environ.get(variable)
    if checkpoint is None:
        pytest.skip(
            f"Set {variable} to the converted public checkpoint to test this preset"
        )
    expected = json.loads(
        Path(__file__).with_name("pretrained_doublet.json").read_text()
    )
    atoms = Atoms(numbers=expected["numbers"], positions=expected["positions"])
    atoms.info.update(charge=-1, multiplicity=2)
    calc = pretrained_calculator(
        name, checkpoint, device="cpu", default_dtype="float64", precision="mixed"
    )
    atoms.calc = calc
    mace = name == "mace-polar-1-s"
    # Absolute molecular energies are in eV and Cartesian forces are in eV/angstrom.
    np.testing.assert_allclose(
        atoms.get_potential_energy(),
        expected[name]["energy"],
        rtol=0,
        atol=1e-9 if mace else 3e-4,
    )
    np.testing.assert_allclose(
        atoms.get_forces(),
        expected[name]["forces"],
        rtol=0,
        atol=1e-10 if mace else 2e-4,
    )
    np.testing.assert_allclose(
        atoms.get_charges(),
        expected[name]["charges"],
        rtol=0,
        atol=1e-12 if mace else 3e-5,
    )
    charge_atol = 1e-12 if mace else 1e-5
    np.testing.assert_allclose(
        atoms.get_charges().sum(dtype=np.float64), -1, atol=charge_atol
    )
    atoms.info["charge"] = 0
    np.testing.assert_allclose(
        atoms.get_charges().sum(dtype=np.float64), 0, atol=charge_atol
    )
