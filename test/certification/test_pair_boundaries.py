"""A smooth message branch is insufficient when physical pair terms enter the same energy."""

from pathlib import Path

import numpy as np
import pytest
import torch

from enerzyme import assess
from enerzyme.models import layers as L
from enerzyme.models.ff import build_model
from enerzyme.models.mp.recipe import calibrate_continuity, explain_continuity
from enerzyme.models.mp.recipe.ir import load_model_document


def build(name="schnet"):
    path = Path(__file__).resolve().parents[2] / "enerzyme" / "config" / f"recipe_{name}.yaml"
    _, entry = load_model_document(path)
    layers = [v for v in entry["layers"] if v["name"] not in ("ElectrostaticEnergy", "GrimmeD3Energy")]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(4)
        return build_model(entry["architecture"], layers, entry["build_params"], verbose=0).double().eval()


def pair_checks(net, **options):
    return [c for c in explain_continuity(net, **options)["checks"] if c.get("role") == "pair_energy"]


def test_live_repulsion_reads_its_own_window_and_mapped_output():
    net = build()
    add = L.StandardZBLRepulsionEnergyLayer(flavor="lammps_metal", cutoff_sr=6.)
    net.post_sequence.insert(-2, add)
    check, = pair_checks(net)
    assert check["reason"] == "truncated_pair_term" and check["cutoff"] == 5 < check["max_support"]
    assert check["path"] == ["StandardZBLRepulsionEnergyLayer", "E_zbl_a", "EnergyReduce"]
    add.reset_field_name(E_zbl_a="unused")
    assert not pair_checks(net)
    add.reset_field_name(E_zbl_a="E_secondary_a")
    assert pair_checks(net)[0]["output"] == "E_secondary_a"
    assert not net.post_sequence[-2].adapted_relevant_fields
    add.train_only = True
    assert not pair_checks(net.eval())
    assert pair_checks(net.train())[0]["status"] == "risk"
    add.train_only = False
    net.post_sequence.insert(-2, L.StandardZBLRepulsionEnergyLayer(flavor="lammps_metal", cutoff_sr=4.))
    net.post_sequence[-3].reset_field_name(E_zbl_a="E_secondary_a")
    check, = pair_checks(net)
    assert check["power"] == 3 and check["status"] == "guarded"
    net.post_sequence[-3].reset_field_name(idx_i_sr="other")
    assert pair_checks(net)[0]["status"] == "unknown"


def test_species_affine_keeps_the_source_of_a_live_pair_term():
    from enerzyme.certification.inputs import molecular_graph

    net = build()
    term = L.StandardZBLRepulsionEnergyLayer(flavor="lammps_metal", cutoff_sr=6.).double()
    term.reset_field_name(E_zbl_a="E_wall_a")
    net.post_sequence.insert(-2, term)
    net.post_sequence.insert(-2, L.AtomicAffineLayer(
        max_Za=94, shifts={"E_wall_a": dict(values=0., learnable=False)},
        scales={"E_wall_a": dict(values=1., learnable=False)},
    ).double())
    check, = pair_checks(net)
    assert check["status"] == "risk" and check["operation"] == type(term).__name__
    assert check["path"] == [type(term).__name__, "AtomicAffineLayer", "E_wall_a", "EnergyReduce"]

    def energy(r):
        data = molecular_graph(dict(Za=[14, 14], Ra=[[0., 0., 0.], [r, 0., 0.]]))
        data["Ra"].requires_grad_()
        return net(data)["E"].item()

    assert abs(energy(5. - 1.e-7) - energy(5. + 1.e-7)) > 1.e-4
    assert pair_checks(net)[0] == check  # Lazy field adaptation must not change the verdict.


def test_eval_warmup_cannot_hide_a_training_only_physical_term():
    from enerzyme.diagnostics.assessment import _summary

    net = build()
    term = L.StandardZBLRepulsionEnergyLayer(flavor="lammps_metal", cutoff_sr=6.).double()
    term.train_only = True
    net.post_sequence.insert(-2, term)
    graph = dict(Za=[14, 14], Ra=[[0., 0., 0.], [1.25, 0., 0.]])
    r = assess(net.train(), dataset=graph, mode="train", repeats=2, limits={"repeat_dL": 1.e-4})
    assert "training_gradients" in r["missing"] and "repeat_dL" in r["missing"]
    assert "timing" not in r["sample"] and "E_zbl_a" in _summary(r)
    assert net.training and pair_checks(net)[0]["status"] == "risk"
    assert "training_gradients" not in assess(net, dataset=graph)["missing"]


def test_periodic_images_in_a_molecular_coulomb_head_even_without_a_radius():
    from enerzyme.data.neighbor_list import cutoff_neighbor_list
    from enerzyme.diagnostics.assessment import _summary

    net = build("tensornet2")
    assert net.post_sequence[-3].cutoff is None
    cell = np.eye(3) * 30.
    path = []
    for shift in (0., 30.):
        xyz = np.array([[0., 0., 0.], [2. + shift, 0., 0.], [.2, 1.2, 0.]])
        path.append(xyz)
        i, j, offsets = cutoff_neighbor_list(xyz, 4.5, cell, True)
        graph = dict(Za=[6, 8, 1], Q=1., Ra=xyz, idx_i=i, idx_j=j, offsets=offsets)
        result = assess(net, dataset=dict(graph, cell=cell), stress=True)
        assert result["status"] == "review" and "molecular_pairs_in_cell" in result["review"]
        assert "E_coul_a" in _summary(result)
        if shift:
            assert "molecular_pairs_in_cell" in assess(net, dataset=graph)["review"]
    with pytest.raises(ValueError, match="molecular interactions"):
        calibrate_continuity(net, path, atomic_numbers=graph["Za"], cutoff=4.5, cell=cell)
    assert "molecular_pairs_in_cell" not in assess(net, dataset=dict(Za=graph["Za"], Q=1., Ra=path[0]))["review"]


def test_repulsion_change_is_visible_at_the_graph_boundary():
    net = build()
    wall = L.StandardZBLRepulsionEnergyLayer(flavor="lammps_metal", cutoff_sr=6., envelope_p=8).double()
    net.post_sequence.insert(-2, wall)
    path = [[[0., 0., 0.], [r, 0., 0.]] for r in (4.95, 5.05)]

    def crossing():
        r = calibrate_continuity(net, path, atomic_numbers=[14, 14], cutoff=5.)
        return r["calibration"]["summary"][-1]

    assert "continuity" in assess(net)["review"]
    bad = crossing()
    assert bad["max_jump"] > 1.e-3 and bad["max_dF"] > 5.e-3
    wall.cutoff_sr = 5.
    good = crossing()
    assert good["max_jump"] < 1.e-10 and good["max_dF"] < 1.e-8
    assert explain_continuity(net, order=1)["status"] == "guarded"


@pytest.mark.parametrize("cls", [L.StandardZBLRepulsionEnergyLayer, L.ScreenedZBLRepulsionEnergyLayer])
def test_species_dependent_support_uses_checkpoint_and_units(cls):
    net = build()
    layer = cls(max_Za=20, Bohr_in_R=1.)
    net.post_sequence.insert(-2, layer)
    check, = pair_checks(net)
    assert check["status"] == "unknown" and check["reason"] == "pair_species_support"
    assert check["max_support"] > check["cutoff"]
    layer.covalent_radii[1:].fill_(.5)
    assert pair_checks(net)[0]["power"] == 3
    layer.covalent_radii[1:].fill_(1.5)
    assert pair_checks(net)[0]["status"] == "risk"


@pytest.mark.parametrize("pairs,rf", [("all_to_all", False), ("directed", False), ("directed", True)])
def test_weighted_coulomb_inside_the_input_list(tmp_path, pairs, rf):
    net = build("tensornet2")
    layer = net.post_sequence[-3]
    assert type(layer) is L.WeightedCoulombEnergyLayer
    layer.cutoff, layer.pairs, layer.reaction_field = 5.5, pairs, rf
    check, = pair_checks(net, order=0)
    assert check["power"] == int(rf) and check["status"] == ("guarded" if rf else "risk")
    if pairs == "directed":
        assert pair_checks(net, external_cutoff=6.)[0]["cutoff"] == 5.5
        assert pair_checks(net, external_cutoff=5.)[0]["reason"] == "truncated_pair_term"
    path = tmp_path / "crossing.npz"
    frames = [[[0., 0., 0.], [r, 0., 0.], [0., 1.1, 0.]] for r in (5.5 - 1.e-7, 5.5 + 1.e-7)]
    np.savez(path, z=[1, 8, 6], R=frames, Q=[1., 1.])
    report = assess(net, trajectory=path, cutoff=5.5)
    assert "continuity" in report["review"]
    assert report["metrics"]["contact_dF"] > 1.e-5
    assert (report["metrics"]["contact_work"] < 1.e-10) is rf
    if pairs == "all_to_all":
        np.savez(path, z=[1, 8, 6], R=frames, Q=[1., 1.], cell=np.eye(3) * 20.)
        with pytest.raises(ValueError, match="molecular interactions"):
            assess(net, trajectory=path, cutoff=5.5)


def test_shift_constants_inner_shield_and_unlimited_tail():
    net = build()
    for width, expected in [(0., 0), (None, 0), (1.75, 0), (6., 2), (7., 0)]:
        layer = L.ElectrostaticEnergyLayer(cutoff_sr=5., cutoff_lr=width, flavor="PhysNet")
        net.post_sequence.insert(-2, layer)
        check, = pair_checks(net, external_cutoff=6.)
        assert check["power"] == expected and check["cutoff"] == min(width or 6., 6.)
        if expected:
            assert pair_checks(net, order=2)[0]["reason"] == "insufficient_order"
            layer.cutoff_lr = 5.7
            assert pair_checks(net)[0]["status"] == "unknown"
        del net.post_sequence[-3]


@pytest.mark.parametrize("change", ["stale", "shift", "width"])
def test_physical_shift_constants_follow_live_branch(change):
    net = build()
    term = L.ElectrostaticEnergyLayer(cutoff_sr=-5. if change == "width" else 5., cutoff_lr=1.75,
                                     flavor="SpookyNet" if change == "shift" else "PhysNet")
    if change == "stale":
        term.flavor = "SpookyNet"  # the bound function is still PhysNet
    elif change == "shift":
        term.cutconstant += .2
    net.post_sequence.insert(-2, term)
    assert pair_checks(net)[0]["status"] == "unknown"


def test_dispersion_and_ewald_are_separate_boundaries():
    net = build()
    for term, power in [
        (L.GrimmeD3EnergyLayer(cutoff_lr=7.9), 2),
        (L.GrimmeD4EnergyLayer(cutoff=7.9), 2),
        (L.TSQDODispersionEnergyLayer(cutoff_lr=7.9, cutoff_lr_damping=1.), 3),
        (L.TSQDODispersionEnergyLayer(cutoff_lr=7.9, cutoff_lr_damping=0.), None),
        (L.EwaldElectrostaticEnergyLayer(cutoff_real=7.9, k_cutoff=2.), 0),
    ]:
        net.post_sequence.insert(-2, term)
        if isinstance(term, L.GrimmeD4EnergyLayer):
            assert pair_checks(net)[0]["cutoff"] == 7.9
        check, = pair_checks(net, external_cutoff=7.9, order=2)
        assert check["power"] == power and check["cutoff"] == 7.9
        assert pair_checks(net, external_cutoff=6.5)[0]["reason"] == "truncated_pair_term"
        del net.post_sequence[-3]


def test_one_direction_pair_energy_needs_a_different_input_list():
    net = build()
    params = dict(flavor="SO3LR", cutoff_lr=7.)
    net.post_sequence.insert(-2, L.ElectrostaticEnergyLayer(**params))
    graph = dict(Za=[6, 8, 1], Q=1., Ra=[[0., 0., 0.], [2., 0., 0.], [.2, 1.2, 0.]])
    reference = assess(net, dataset=graph)
    assert reference["status"] == "pass"
    term, = reference["continuity"]["pair_energies"]
    assert term["power"] == 2 and term["cutoff"] == 7.
    net.post_sequence[-3] = L.ElectrostaticEnergyLayer(**params, neighborlist_format_lr="ordered_sparse")
    for radius in (None, 8.):
        result = assess(net, dataset=graph, graph_radius=radius)
        assert result["status"] == "review" and "pair_counting" in result["review"]
        term, = result["continuity"]["input_pair_consumers"]
        assert term["requires"] == "one_direction_per_pair"

    net.post_sequence[-3].reset_field_name(Dij_lr="Dij_sr", idx_i="idx_i_sr", idx_j="idx_j_sr")
    result = assess(net, dataset=graph)
    assert not result["continuity"]["input_pair_consumers"]
    term, = result["continuity"]["pair_energies"]
    assert term["graph"] == "short" and term["requires"] == "one_direction_per_pair"
    assert "pair_counting" in result["review"]


def test_mapped_coulomb_takes_its_boundary_from_the_live_list():
    net = build()
    layer = L.ElectrostaticEnergyLayer(flavor="SpookyNet", cutoff_sr=5., cutoff_lr=7.)
    net.post_sequence.insert(-2, layer)
    assert pair_checks(net)[0]["cutoff"] == 7.
    layer.reset_field_name(Dij_lr="Dij_sr", idx_i="idx_i_sr", idx_j="idx_j_sr")
    check, = pair_checks(net)
    assert check["graph"] == "short" and check["cutoff"] == 5.
    assert check["reason"] == "truncated_pair_term"
    layer.reset_field_name(idx_j="unrelated")
    assert pair_checks(net)[0]["status"] == "unknown"
