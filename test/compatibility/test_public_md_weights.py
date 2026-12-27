"""Release regression using independently evaluated, fixed reference forces."""

import json
import os
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms

from enerzyme.tasks.pretrained import pretrained_calculator


@pytest.mark.parametrize("size", ["m", "l"])
def test_analytic_polar_field_rotates_with_published_basis(size):
    from scripts.audits.mace_polar import fixture, record

    path = os.environ.get(f"ENERZYME_MACE_POLAR_1{size.upper()}")
    if path is None:
        pytest.skip("Converted MACE-POLAR-1 weights required")
    calc = pretrained_calculator(f"mace-polar-1-{size}", path, device="cpu", electrostatics_backend="analytic")
    data = record(calc, fixture(), 3)
    assert data["max_energy_eV"] < 1e-7
    assert data["max_force_eV_per_A"] < 2e-7


@pytest.mark.parametrize("size", ["s", "m", "l"])
def test_polar_buffers_use_release_values_even_under_double_default(size):
    import torch

    name = f"mace-polar-1-{size}"
    path = os.environ.get(f"ENERZYME_MACE_POLAR_1{size.upper()}")
    if path is None:
        pytest.skip(f"Set the converted {name} checkpoint")
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        model = pretrained_calculator(name, path, device="cpu", default_dtype="float64").model
    finally:
        torch.set_default_dtype(previous)
    release = torch.load(path, map_location="cpu", weights_only=True)["state"]
    keys = [k for k in release if k.startswith("interactions.") and "._w3j_" in k]
    assert bool(keys) == (size != "s")
    for key in keys:
        assert torch.equal(model.get_buffer(key), release[key].double())
    for dst, src in (("potential", "electric_potential_descriptor.realspace_features"),
                     ("coulomb", "coulomb_energy.realspace_energy")):
        for axis in "xyz":
            assert torch.equal(model.get_buffer(f"field.{dst}.shift_{axis}"), release[f"{src}.{axis}"].double())


@pytest.mark.parametrize("name", ["mace-polar-1-s", "uma-s-1p2p1", "so3lr-tauri-s-2606"])
def test_analytic_field_override_requires_multipoles(name):
    with pytest.raises(ValueError, match="electrostatics_backend"):
        pretrained_calculator(name, "", device="cpu", electrostatics_backend="analytic")


@pytest.mark.parametrize(
    "name,variable,precision",
    [
        ("mace-polar-1-s", "ENERZYME_MACE_POLAR_1S", "float64"),
        ("mace-polar-1-m", "ENERZYME_MACE_POLAR_1M", "float64"),
        ("mace-polar-1-l", "ENERZYME_MACE_POLAR_1L", "float64"),
        ("so3lr-tauri-s-2606", "ENERZYME_SO3LR_TAURI_S", "float64"),
        ("so3lr-tauri-l-2606", "ENERZYME_SO3LR_TAURI_L", "float64"),
        ("so3lr-tauri-s-2606", "ENERZYME_SO3LR_TAURI_S", "mixed"),
        ("so3lr-tauri-l-2606", "ENERZYME_SO3LR_TAURI_L", "mixed"),
        ("so3lr-tauri-m-2606", "ENERZYME_SO3LR_TAURI_M", "mixed"),
    ],
)
def test_charged_doublet(name, variable, precision):
    checkpoint = os.environ.get(variable)
    if checkpoint is None:
        pytest.skip(
            f"Set {variable} to the converted public checkpoint to test this preset"
        )
    expected = json.loads(
        (Path(__file__).resolve().parents[1] / "fixtures/pretrained_doublet.json").read_text()
    )
    atoms = Atoms(numbers=expected["numbers"], positions=expected["positions"])
    atoms.info.update(charge=-1, multiplicity=2)
    calc = pretrained_calculator(
        name, checkpoint, device="cpu", default_dtype="float64", precision=precision
    )
    atoms.calc = calc
    double = precision == "float64"
    # Absolute molecular energies are in eV and Cartesian forces are in eV/angstrom.
    np.testing.assert_allclose(
        atoms.get_potential_energy(),
        expected[name]["energy"],
        rtol=0,
        atol=1e-9 if double else 3e-4,
    )
    np.testing.assert_allclose(
        atoms.get_forces(),
        expected[name]["forces"],
        rtol=0,
        atol=1e-10 if double else 2e-4,
    )
    np.testing.assert_allclose(
        atoms.get_charges(),
        expected[name]["charges"],
        rtol=0,
        atol=1e-12 if double else 3e-5,
    )
    charge_atol = 1e-12 if double else 1e-5
    np.testing.assert_allclose(
        atoms.get_charges().sum(dtype=np.float64), -1, atol=charge_atol
    )
    atoms.info["charge"] = 0
    np.testing.assert_allclose(
        atoms.get_charges().sum(dtype=np.float64), 0, atol=charge_atol
    )


@pytest.mark.parametrize("model,wrong", [
    ("mace-polar-1-l", "mace-polar-1-m"),
    ("so3lr-tauri-s-2606", "so3lr-tauri-l-2606"),
])
def test_mismatched_checkpoint_rejected_before_loading_layers(tmp_path, model, wrong):
    import torch

    if model.startswith("mace"):
        path = tmp_path / "wrong.pt"
        torch.save({"model": wrong}, path)
    else:
        path = tmp_path / "wrong.npz"
        np.savez(path, **{"static/model": wrong})
    with pytest.raises(ValueError, match=model):
        pretrained_calculator(model, path, device="cpu")


def test_single_layer_native_mace_state_dict():
    import torch

    path = os.environ.get("ENERZYME_MACE_POLAR_1S")
    if path is None:
        pytest.skip("Requires the converted small MACE checkpoint")
    network = pretrained_calculator("mace-polar-1-s", path, device="cpu").model
    container = torch.nn.ModuleList([network])
    previous = {}
    for key, value in container.state_dict().items():
        for old, new in (("interaction", "interactions"), ("product", "products"),
                         ("readout", "readouts")):
            key = key.replace(f"0.{new}.0.", f"0.{old}.", 1)
        previous[key] = value
    container.load_state_dict(previous, strict=True)


def test_verlet_neighbors_follow_cutoff_and_rebuild():
    import torch
    from torch import nn
    from enerzyme.tasks.pretrained import NativeMolecularCalculator

    model = nn.Identity()
    model.cutoff = 2.0
    calc = NativeMolecularCalculator(model, "cpu", torch.float32, False, neighbor_list_skin=0.4)
    cache = None
    for separation, inside, rebuild in [(2.09, False, True), (1.99, True, False),
                                        (2.0, True, False), (2.50, False, True), (1.8, True, True)]:
        xyz = np.array([[0., 0., 0.], [separation, 0., 0.]])
        send, recv = calc._short_edges(xyz, torch.from_numpy(xyz).float())
        assert list(zip(send.tolist(), recv.tolist())) == ([(1, 0), (0, 1)] if inside else [])
        assert (cache is not calc._neighbor_cache) == rebuild
        cache = calc._neighbor_cache
    xyz[1, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        calc._short_edges(xyz, torch.from_numpy(xyz).float())


@pytest.mark.parametrize("size", ["s", "m", "l"])
def test_tauri_table_energy_and_coordinate_derivative(size):
    import torch
    from enerzyme.models.so3krates.tauri_tables import build_attention_tables

    variable = f"ENERZYME_SO3LR_TAURI_{size.upper()}"
    path = os.environ.get(variable)
    if path is None:
        pytest.skip(f"Set {variable} to the converted public checkpoint")
    expected = json.loads((Path(__file__).resolve().parents[1] / "fixtures/pretrained_doublet.json").read_text())
    atoms = Atoms(numbers=expected["numbers"], positions=expected["positions"])
    calc = pretrained_calculator(f"so3lr-tauri-{size}-2606", path, device="cpu", precision="float64")
    z = torch.as_tensor(atoms.numbers)
    pos = torch.tensor(atoms.positions, requires_grad=True)
    _, first, types = np.unique(atoms.numbers, return_index=True, return_inverse=True)
    table = build_attention_tables(calc.model, z, -1, 1, torch.tensor(first), torch.tensor(types))
    send, recv = calc._short_edges(atoms.positions, pos)
    def outputs(table):
        energy, q = calc.model(z, pos, send, recv, -1, 1, attention_tables=table)
        return energy, torch.autograd.grad(energy, pos)[0], q
    for actual, reference in zip(outputs(table), outputs(None)):
        torch.testing.assert_close(actual, reference, rtol=0, atol=2e-6)


def test_auto_attention_retries_coordinate_force_on_oom(monkeypatch):
    import torch
    from torch import nn
    from enerzyme.tasks.pretrained import NativeMolecularCalculator

    modes = []
    class Trial(nn.Module):
        cutoff = 2.0

        def forward(self, z, pos, send, recv, charge, spin, *, checkpoint_attention, attention_tables):
            modes.append(checkpoint_attention)
            if not checkpoint_attention:
                raise torch.cuda.OutOfMemoryError("simulated exhausted activation storage")
            return pos.square().sum(), torch.zeros_like(z)

    calc = NativeMolecularCalculator(Trial(), "cpu", torch.float64, False, attention_mode="auto")
    monkeypatch.setattr(calc, "_store_attention", lambda count, **kw: True)
    atoms = Atoms("H2", positions=[[0., 0., 0.], [0.9, 0., 0.]], calculator=calc)
    np.testing.assert_allclose(atoms.get_forces(), -2 * atoms.positions)
    assert modes == [False, True]
    assert calc._store_failed_edges == 2


def test_tauri_table_tracks_electronic_state_and_weights():
    import torch

    path = os.environ.get("ENERZYME_SO3LR_TAURI_M")
    if path is None or not torch.cuda.is_available():
        pytest.skip("Needs the released Tauri checkpoint and a CUDA device")
    # The published lookup applies only to molecules large enough to amortize initialization.
    atoms = Atoms(numbers=[1, 8] * 128, positions=np.random.default_rng(5).uniform(0, 30, (256, 3)))
    calc = pretrained_calculator("so3lr-tauri-m-2606", path)
    reference = pretrained_calculator("so3lr-tauri-m-2606", path, attention_tables=False)
    double = pretrained_calculator("so3lr-tauri-m-2606", path, device="cpu", precision="float64")
    last_table = None
    for charge, spin, swap in [(0, 1, False), (-1, 2, False), (-1, 2, True)]:
        atoms.info.update(charge=charge, multiplicity=spin)
        if swap:
            atoms.numbers[:2] = atoms.numbers[:2][::-1].copy()
        atoms.calc = calc
        forces = atoms.get_forces()
        key, table = calc._table_cache
        assert table is not None and table is not last_table
        # Compare the cached coefficients directly. Atomic reductions in the
        # later layers can round differently even on two identical GPU calls.
        calc._table_cache = None
        rebuilt = calc._attention_tables(torch.as_tensor(atoms.numbers, device=calc.device))
        assert torch.equal(table.types, rebuilt.types)
        assert torch.equal(table.values, rebuilt.values)
        assert torch.equal(table.coefficients, rebuilt.coefficients)
        assert all(torch.equal(a, b) for a, b in zip(table.radial, rebuilt.radial))
        last_table = rebuilt
        # This random gas includes a 0.53 Å contact. Assess FP32 accuracy
        # against direct FP64 forces, accounting for the ordinary mixed path's
        # own round-off on each electronic state.
        atoms.calc = double
        target = atoms.get_forces()
        atoms.calc = reference
        direct_error = atoms.get_forces() - target
        lookup_error = forces - target
        assert np.linalg.norm(lookup_error) <= 1.25 * np.linalg.norm(direct_error)
        assert np.abs(lookup_error).max() <= 1.25 * np.abs(direct_error).max()
    state_dict = calc.model.state_dict()
    calc.model.load_state_dict(state_dict)
    atoms.positions += 0.001
    atoms.calc = calc
    atoms.get_forces()
    assert calc._table_cache[0] != key
