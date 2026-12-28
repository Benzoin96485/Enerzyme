import weakref

import numpy as np
import pytest
import torch
from ase import Atoms
from ase.units import Hartree

from enerzyme.data.transform import Transform
from enerzyme.tasks.batch import _decorate_batch_input
from enerzyme.tasks.calculator import ASECalculator


class PairEnergy(torch.nn.Module):
    def forward(self, inputs):
        ra = inputs["Ra"]
        delta = ra[inputs["idx_j"]] - ra[inputs["idx_i"]]
        energy = delta.square().sum() + inputs["Q"] + inputs["S"]
        force, = torch.autograd.grad(energy.sum(), ra)
        return {"E": energy, "Fa": -force, "Qa": inputs["Za"].to(ra.dtype)}


def calculator(**options):
    return ASECalculator(model=PairEnergy(), transform=Transform({}), device=torch.device("cpu"),
                         dtype=torch.float64, Hartree_in_E=Hartree, **options)


def assert_matches_collator(calc, atoms):
    features = dict(N=len(atoms), Za=atoms.numbers, Ra=atoms.positions,
                    Q=atoms.info.get("charge", 0), S=atoms.info.get("spin", 1) - 1)
    expected, _ = _decorate_batch_input([(features, None)], calc.dtype, calc.device)
    supplied = calc._prepare_input(atoms)
    assert supplied.keys() == expected.keys()
    for k in expected:
        if k == "N":
            assert supplied[k] == expected[k]
        else:
            torch.testing.assert_close(supplied[k], expected[k], rtol=0, atol=0)
    return supplied


def test_molecular_frames_reuse_full_pairs_and_keep_independent_positions():
    calc = calculator()
    atoms = Atoms("H2O", positions=[[0, 0, 0], [1, 0, 0], [0, 1, 0]])
    first = assert_matches_collator(calc, atoms)
    atoms.positions[1, 0] = 2.
    moved = assert_matches_collator(calc, atoms)
    assert tuple(first) == tuple(moved)
    for k in ("idx_i", "idx_j", "Za", "batch_seg"):
        assert moved[k] is first[k]
    assert moved["Ra"].is_leaf and moved["Ra"].requires_grad
    assert moved["Ra"].data_ptr() != first["Ra"].data_ptr()
    assert first["Ra"][1, 0].item() == 1.
    first_positions = weakref.ref(first["Ra"])
    del first
    assert first_positions() is None
    atoms.calc = calc
    np.testing.assert_array_equal(atoms.get_forces(), -4 * (3 * atoms.positions - atoms.positions.sum(0)))
    atoms.positions[0, 1] = 0.5
    np.testing.assert_array_equal(atoms.get_forces(), -4 * (3 * atoms.positions - atoms.positions.sum(0)))


def test_static_inputs_follow_atom_identity_metadata_precision_and_count():
    calc = calculator()
    atoms = Atoms("H2")
    assert_matches_collator(calc, atoms)
    atoms.numbers[1] = 8
    assert_matches_collator(calc, atoms)
    atoms.info.update(charge=0.5, spin=3)
    assert_matches_collator(calc, atoms)
    calc.dtype = torch.float32
    assert_matches_collator(calc, atoms)
    assert_matches_collator(calc, Atoms("He"))


@pytest.mark.parametrize("first", ["forces", "energy"])
def test_internal_force_and_energy_share_one_model_evaluation(first, monkeypatch):
    from unittest.mock import Mock

    atoms = Atoms("H2", positions=[[0., 0., 0.], [1., 0., 0.]])
    atoms.calc = calc = calculator()
    run = Mock(wraps=calc._calculate_internal)
    monkeypatch.setattr(calc, "_calculate_internal", run)
    calc.get_property(first, atoms)
    f = atoms.get_forces()
    assert atoms.get_potential_energy() == 2. and run.call_count == 1
    atoms.positions[1, 0] = 2.
    assert atoms.get_potential_energy() == 8.
    np.testing.assert_allclose(atoms.get_forces(), 2. * f)
    assert run.call_count == 2


def test_electronic_state_changes_invalidate_cached_properties():
    atoms = Atoms("H2", positions=[[0., 0., 0.], [1., 0., 0.]])
    atoms.calc = calc = calculator()
    assert atoms.get_potential_energy() == 2.
    atoms.info["multiplicity"] = 3
    assert atoms.get_potential_energy() == 4.
    atoms.info["spin"] = np.int64(3)
    assert not calc.check_state(atoms)
    del atoms.info["multiplicity"]
    atoms.info["spin"] = 2.
    assert atoms.get_potential_energy() == 3.
    atoms.info["charge"] = np.array(.5)
    assert atoms.get_potential_energy() == 3.5
    atoms.info["charge"][...] = -.25
    assert atoms.get_potential_energy() == 2.75
    atoms.info["multiplicity"] = 1
    with pytest.raises(ValueError, match="Inconsistent spin and multiplicity"):
        atoms.get_potential_energy()
    del atoms.info["spin"]
    assert atoms.get_potential_energy() == 1.75
    atoms.info["multiplicity"] = 2
    calc.calculate(atoms, properties=["forces"])
    assert atoms.get_potential_energy() == 2.75


@pytest.mark.parametrize("pairs", ["full", "cutoff"])
def test_so3lr_matches_graph_spin_at_fixed_geometry(pairs):
    from enerzyme.certification import load_model
    from enerzyme.certification.inputs import molecular_graph

    net = load_model("so3lr", init_seed=241, dtype=torch.float64).requires_grad_(False)
    atoms = Atoms("H2O", positions=[[.9, .1, 0.], [-.3, .9, 0.], [0., 0., 0.]])
    atoms.calc = ASECalculator(net, device="cpu", dtype=torch.float64, Hartree_in_E=Hartree,
                               neighbor_list_type=pairs, neighbor_list_cutoff=12., use_fused_kernels=False)
    for info, spin in (({}, 0), ({"multiplicity": 3}, 2), ({"spin": 1}, 0)):
        atoms.info = info
        graph = molecular_graph(dict(Ra=atoms.positions, Za=atoms.numbers, S=spin))
        graph["Ra"].requires_grad_()
        expected = net(graph)
        assert atoms.get_potential_energy() == pytest.approx(expected["E"].item(), abs=1.e-10)
        np.testing.assert_allclose(atoms.get_forces(), expected["Fa"].numpy(), rtol=1.e-10, atol=1.e-10)


def test_switching_away_from_full_pairs_bypasses_cache():
    calc = calculator()
    atoms = Atoms("H2", positions=[[0, 0, 0], [1, 0, 0]], cell=[3, 3, 3])
    molecular = calc._prepare_input(atoms)
    calc.neighbor_list_type = None
    own_graph = calc._prepare_input(atoms)
    assert own_graph["idx_i"] is not molecular["idx_i"]
    assert calc._prepare_input(atoms)["idx_i"] is not own_graph["idx_i"]


def test_fp32_preserves_small_energy_when_restoring_atomic_reference(tmp_path):
    table = tmp_path / "atomic.csv"
    table.write_text("atom_type,atomic_energy\nH,100000000\n")
    calc = calculator()
    calc.transform = Transform({"atomic_energy": str(table)})
    calc.dtype = torch.float32
    atoms = Atoms("H2", positions=[[0, 0, 0], [0.5, 0, 0]])
    atoms.info["spin"] = 1
    atoms.calc = calc
    assert atoms.get_potential_energy() == 200000000.5


def test_painn_moving_frames_share_skin_and_preserve_forces():
    from copy import deepcopy
    from enerzyme.models.ff import build_model, get_ff_core

    _, settings, layers = get_ff_core("PaiNN")
    layers = deepcopy(layers)
    next(layer for layer in layers if layer["name"] == "Core")["params"]["num_interactions"] = 1
    torch.manual_seed(73)
    net = build_model("PaiNN", layers, dict(settings, dim_embedding=8, num_rbf=4),
                      verbose=0).double().eval()
    opts = dict(model=net, dtype=torch.float64, Hartree_in_E=Hartree)
    fast = ASECalculator(**opts, neighbor_list_skin=0.6)
    ref = ASECalculator(**opts, neighbor_list_type="full_pairs", use_fused_kernels=False)
    atoms = Atoms("H4", positions=[[0., 0, 0], [1., 0, 0], [6.05, 0, 0], [13., 0, 0]])
    assert any(p.requires_grad for p in net.parameters())
    fast.freeze_inference_weights()
    assert all(not p.requires_grad for p in net.parameters())
    first = fast._prepare_input(atoms)
    assert first["idx_i"].numel() < 12
    for x in (6.05, 5.95, 2., 8.):
        atoms.positions[2, 0] = x
        for calc in (fast, ref):
            calc.calculate(atoms, properties=["energy", "forces"])
        for key in ("energy", "forces"):
            np.testing.assert_allclose(fast.results[key], ref.results[key], atol=1e-10, rtol=1e-10)


def test_isolated_frozen_energy_has_zero_force():
    from enerzyme.models.layers.gradient import ForceLayer

    positions = torch.zeros(1, 3, requires_grad=True)
    force = ForceLayer().eval().get_Fa(torch.tensor([8.0]), positions)
    torch.testing.assert_close(force, torch.zeros_like(positions))
    # A caller that disables all coordinate gradients must not silently receive
    # a zero force for a position-dependent energy.
    with torch.no_grad(), pytest.raises(RuntimeError):
        ForceLayer().eval().get_Fa(positions.square().sum().view(1), positions)
