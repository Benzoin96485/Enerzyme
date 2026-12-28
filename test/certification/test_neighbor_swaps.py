"""Directed nearest-neighbor interventions use a common pose and differ by one sender."""
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from enerzyme import assess
from enerzyme.certification import load_model
from enerzyme.diagnostics import compare_assessments
from enerzyme.models.mp.recipe import calibrate_continuity, load_recipe
from enerzyme.models.mp.stress import energy_forces_stress


EXAMPLE = Path(__file__).resolve().parents[2] / "example/compiler/exchange_windowed.yaml"


def trajectory(tmp_path, same=False):
    path = tmp_path / "swap.npz"
    np.savez(path, R=[[[0., 0., 0.], [-d, 0., 0.], [2., 0., 0.]] for d in (1.95, 2.05, 1.95)],
             z=[6, 1, 1 if same else 8])
    return path


@pytest.mark.parametrize("same", [False, True])
def test_swap_measures_both_graphs_on_one_geometry(tmp_path, same):
    net = load_model(EXAMPLE, init_seed=5, dtype=torch.float64).eval()
    opts = dict(trajectory=trajectory(tmp_path, same), max_neighbors=1, cutoff=5., energy_scale=2.,
                limits=dict(swap_E=1.e-8, swap_Fa=1.e-8))
    report = assess(net, **opts)
    assert "contacts" not in report and "contact_work" not in report["metrics"]
    assert report["status"] == "fail" and "continuity" in report["review"]
    assert report["exceeded"] == (["swap_Fa"] if same else ["swap_E", "swap_Fa"])
    s = report["swaps"]
    assert s["replacements"] == s["examined"] == s["probed"] == 2 and s["excluded"] == 0
    witness = s["worst"]["swap_Fa"]
    assert witness["alpha"] == pytest.approx(.5) and witness["distance"] == pytest.approx(2.)
    assert witness["receiver"] == 0 and {witness[k]["atom"] for k in ("outgoing", "incoming")} == {1, 2}
    assert json.loads(json.dumps(report, allow_nan=False)) == report

    def manual(sender):
        # The edges going back to the center are identical in both graphs.
        x = torch.tensor([[0., 0., 0.], [-2., 0., 0.], [2., 0., 0.]], dtype=torch.double, requires_grad=True)
        return net(dict(Ra=x, Za=torch.tensor([6, 1, 1 if same else 8]), N=[3],
                        batch_seg=torch.zeros(3, dtype=torch.long),
                        idx_i=torch.arange(3), idx_j=torch.tensor([sender, 0, 0])))

    left, right = manual(1), manual(2)
    for k in ("E", "Fa"):
        error = 2 * (left[k] - right[k]).abs().max().item()
        assert report["metrics"]["swap_" + k] == pytest.approx(error, abs=1.e-12)
    short = assess(net, max_probes=1, **opts)
    assert short["swaps"]["examined"] == 1 and "swap_coverage" in short["missing"]
    with pytest.raises(ValueError, match="same neighbor swap"):
        compare_assessments(report, short)
    with pytest.raises(ValueError, match="Incomplete neighbor swap coverage"):
        compare_assessments(short, short)
    inconsistent = dict(report, swaps=dict(report["swaps"], excluded=1))
    with pytest.raises(ValueError, match="Incomplete neighbor swap coverage"):
        compare_assessments(report, inconsistent)
    assert not any(compare_assessments(report, report)["candidate_minus_baseline"].values())


def test_swaps_count_endpoint_changes_without_evaluating_the_model(tmp_path, monkeypatch):
    import enerzyme.models.mp.recipe.neighbor_swaps as swaps

    monkeypatch.setattr(swaps, "_pipeline_evaluator", lambda *a: pytest.fail("should not clone a model"))
    cases = dict(trajectory=trajectory(tmp_path), cutoff=5., limits=dict(swap_E=.1))
    for cap, limit, count in ((1, 0, 2), (2, None, 0)):
        report = assess(EXAMPLE, max_neighbors=cap, max_probes=limit, **cases)
        assert report["status"] == "review" and report["swaps"]["replacements"] == count
        assert report["swaps"]["probed"] == 0 and "swap_E" not in report["metrics"]
        assert set(report["missing"]) == {"swap_coverage", "swap_E"}
    with pytest.raises(ValueError, match="direct range split"):
        assess(EXAMPLE, trajectory=cases["trajectory"], cutoff=4., max_neighbors=1)


@pytest.mark.parametrize("stress", [False, True])
def test_swap_includes_the_image_and_cell_motion(tmp_path, stress):
    path = tmp_path / "periodic.npz"
    r = np.array([[[1., 0., 0.], [10., 0., 0.], [3., 0., 0.]]] * 2)
    if stress:
        lattice = np.array([np.diag([a, 12., 13.]) for a in (10.95, 11.05)])
    else:
        r[:, 1, 0] = (10.05, 9.95)
        lattice = np.diag([11., 12., 13.])
    np.savez(path, R=r, z=[6, 1, 8], cell=lattice)
    report = assess(EXAMPLE, trajectory=path, cutoff=5., max_neighbors=1, init_seed=5)
    s = report["swaps"]
    assert s["probed"] == 1
    event = s["worst"]["swap_E"]
    assert event["distance"] == pytest.approx(2.) and event["alpha"] == pytest.approx(.5)
    assert event["outgoing"] == dict(atom=1, shift=[-1, 0, 0])
    assert event["incoming"] == dict(atom=2, shift=[0, 0, 0])
    assert ("swap_stress" in report["metrics"]) == stress
    if stress:
        assert report["metrics"]["swap_stress"] > 0


@pytest.mark.parametrize("ambiguous", [False, True])
def test_rank_two_excludes_simultaneous_swaps(tmp_path, ambiguous):
    path = tmp_path / "second.npz"
    x = 0. if ambiguous else .5
    np.savez(path, R=[[[0., 0., 0.], [-d, 0., 0.], [2., 0., 0.], [x, 1., 0.]] for d in (1.9, 2.1)],
             z=[6, 1, 8, 1])
    report = assess(EXAMPLE, trajectory=path, max_neighbors=2, cutoff=5., init_seed=5)
    s = report["swaps"]
    if ambiguous:
        assert s["excluded"] == s["replacements"] == 2 and s["probed"] == 0
        assert s["exclusions"] == {"other_receiver_tie": 2}
        assert "swap_Fa" not in report["metrics"]
    else:
        assert s["probed"] == s["replacements"] == 1
        assert s["worst"]["swap_Fa"]["receiver"] == 0


def test_radius_replacement_outside_the_active_list_is_not_a_swap(tmp_path):
    path = tmp_path / "radius.npz"
    np.savez(path, z=[6, 1, 8], R=[[[0., 0., 0.], [-a, 0., 0.], [b, 0., 0.]]
                                   for a, b in ((4.8, 5.4), (5.4, 4.8))])
    s = assess(EXAMPLE, trajectory=path, max_neighbors=1, cutoff=5.)["swaps"]
    assert s["replacements"] == s["excluded"] == 1 and not s["worst"]
    assert s["exclusions"] == {"outside_active_range": 1}


def test_endpoint_tie_with_a_third_sender_is_order_independent():
    # The first and third neighbors tie only at the left endpoint. Choosing
    # the first would produce an apparently isolated reversal at t=1/2.
    frames = np.array([[[0., 0., 0.], [-a, 0., 0.], [2., 0., 0.], [0., b, 0.]]
                       for a, b in ((1.9, 1.9), (2.1, 2.5))])
    net = load_model(EXAMPLE, init_seed=5)
    for order in ([0, 1, 2, 3], [0, 3, 2, 1]):
        for x in (frames, frames[::-1]):
            s = calibrate_continuity(net, x[:, order], atomic_numbers=[6, 1, 8, 1],
                                     cutoff=5., max_neighbors=1)["swaps"]
            assert s["probed"] == 0 and s["exclusions"] == {"ambiguous_rank": 1}


def test_single_swap_requires_strict_reversal_and_an_isolated_rank_boundary():
    net = load_model(EXAMPLE, init_seed=5)

    def check(reason, frames, cap=1):
        s = calibrate_continuity(net, frames, atomic_numbers=[1] * len(frames[0]),
                                 cutoff=5., max_neighbors=cap)["swaps"]
        assert s["probed"] == 0 and s["exclusions"] == {reason: 1}

    check("no_strict_reversal", [[[0, 0, 0], [-a, 0, 0], [2, 0, 0]] for a in (2.1, 2.)])
    check("ambiguous_rank", [[[0, 0, 0], [-a, 0, 0], [4 - a, 0, 0], [0, 2, 0]] for a in (1.9, 2.1)])
    check("cutoff_coincidence", [[[0, 0, 0], [-a, 0, 0], [2, 0, 0], [20, 0, 0], [23 + a, 0, 0]]
                                  for a in (1.9, 2.1)])
    check("multiple_replacements", [[[0, 0, 0], [-a, 0, 0], [a, 0, 0], [0, 4 - a, 0], [0, a - 4, 0]]
                                     for a in (1.9, 2.1)], cap=2)


def test_budget_and_step_indices_survive_neighbor_list_refresh():
    x = np.array([[[0, 0, 0], [-d, 0, 0], [2, 0, 0]] for d in (2.1, 2., 1.9, 2.1)])
    x[:, :, 1] += 2 * np.arange(len(x))[:, None]  # force a fresh candidate list at each step
    net = load_model(EXAMPLE, init_seed=5)
    options = dict(atomic_numbers=[6, 1, 8], cutoff=5., max_neighbors=1)
    short = calibrate_continuity(net, x, max_probes=1, **options)["swaps"]
    assert short["replacements"] == 2 and short["probed"] == 0 and short["excluded"] == 1
    full = calibrate_continuity(net, x, **options)["swaps"]
    assert full["probed"] == 1 and full["worst"]["swap_Fa"]["step"] == 3


@pytest.mark.parametrize("convention", ["receiver_i", "swap"])
def test_same_sender_switches_image_under_both_directed_conventions(convention):
    spec = dict(load_recipe(EXAMPLE), edge_convention=convention)
    net = load_model(spec, init_seed=5, dtype=torch.float64)
    # Atom 1 chooses atom 2, so only receiver 0 changes its nearest image.
    # Atom 3 has no incident edges. A transverse component exercises stress.
    x = np.array([[[0, 0, 0], [d, .7, 0], [4, 1.7, 0], [0, 0, 5.9]] for d in (3.9, 4.1)])
    z = [6, 1, 8, 1]
    cell = np.diag([8., 12., 12.])
    s = calibrate_continuity(net, x, atomic_numbers=z, cell=cell, stress=True,
                             cutoff=5., max_neighbors=1)["swaps"]
    assert s["probed"] == s["replacements"] == 1
    witness = s["worst"]["swap_Fa"]
    assert witness["outgoing"] == dict(atom=1, shift=[0, 0, 0])
    assert witness["incoming"] == dict(atom=1, shift=[-1, 0, 0])
    assert witness["swap_Fa"] > 0 and witness["swap_stress"] > 0

    def manual(offset):
        i, j = torch.arange(3), torch.tensor([1, 2, 1])
        offsets = torch.zeros((3, 3), dtype=torch.double)
        offsets[0, 0] = offset
        if convention == "swap":
            i, j, offsets = j, i, -offsets
        return energy_forces_stress(net, dict(
            Ra=torch.tensor(x.mean(0)), Za=torch.tensor(z), N=[4], batch_seg=torch.zeros(4, dtype=torch.long),
            idx_i=i, idx_j=j, cell=torch.tensor(cell), offsets=offsets, pbc=torch.ones(3, dtype=torch.bool),
        ))

    left, right = manual(0), manual(-8)
    for key in ("E", "Fa", "stress"):
        assert witness["swap_" + key] == pytest.approx((left[key] - right[key]).abs().max().item(), abs=1.e-12)


def test_empty_input_pairs_and_second_cap():
    x = np.zeros((2, 1, 3))
    options = dict(atomic_numbers=[1], cutoff=5., max_neighbors=1)
    net = load_model(EXAMPLE, init_seed=5)
    s = calibrate_continuity(net, x, **options)["swaps"]
    assert s["probed"] == s["replacements"] == 0 and not s["worst"]
    spec = dict(load_recipe(EXAMPLE), schema=2, neighbors=dict(max_neighbors=2))
    with pytest.raises(ValueError, match="one external cap"):
        calibrate_continuity(load_model(spec, init_seed=5), x, **options)


def test_long_range_core_must_not_receive_the_capped_list():
    config = load_recipe(EXAMPLE.parents[2] / "enerzyme/config/recipe_visnet_pima.yaml")
    # Make the range split direct. The core still needs a 15 Å field.
    config["Modelhub"]["internal_FFs"]["FF01"]["layers"][0]["params"]["include_self"] = False
    net = load_model(config, init_seed=5)
    with pytest.raises(ValueError, match="long-range"):
        calibrate_continuity(net, np.zeros((2, 1, 3)), atomic_numbers=[1], cutoff=5., max_neighbors=1)


def test_swap_cannot_coincide_with_an_inner_triplet_boundary():
    ops = [
        ["source", "sender", "x"], ["path", "incoming", "source"],
        ["neighbors", "sum_triplets", "path"], ["total", "sum_receiver", "neighbors"],
        ["next_x", "add", "x", "total"],
    ]
    x = [[[0, 0, 0], [-a, 0, 0], [4 - a, 0, 0], [.5, 1, 0]] for a in (1.9, 2.1)]

    def measure(radius):
        spec = dict(load_recipe(EXAMPLE), schema=2, triplets=dict(kind="receiver", cutoff=radius),
                    blocks=dict(exchange=dict(ops=ops, returns=["next_x"])))
        return calibrate_continuity(load_model(spec, init_seed=5), x, atomic_numbers=[6, 1, 8, 1],
                                    cutoff=5., max_neighbors=2)["swaps"]

    s = measure(2.)
    assert s["probed"] == 0 and s["exclusions"] == {"cutoff_coincidence": 1}
    assert measure(2.25)["probed"] == 1
