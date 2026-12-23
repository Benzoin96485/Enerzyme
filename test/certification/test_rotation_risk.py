"""Hold fixed one union event across observables, configurations and policies."""

import json

import pytest
import torch

from enerzyme import apply_rotation_precision, certify, check_rotation_budgets
from enerzyme.certification import molecular_graph
from enerzyme.models.mp.recipe import measure_precision, measure_rotation_risk, rotation_pairs


class Spring(torch.nn.Module):
    def __init__(self, scale=1., anisotropic=False):
        super().__init__()
        self.register_buffer("k", torch.tensor(scale, dtype=torch.double))
        self.anisotropic = anisotropic

    def forward(self, data):
        x = data["Ra"]
        y = x[..., 0] if self.anisotropic else x
        energy = (self.k * y.square().sum()).reshape(1)
        force, = torch.autograd.grad(energy.sum(), x, retain_graph=True)
        return dict(E=energy, Fa=-force)


def graph(length=1.):
    return molecular_graph(dict(Ra=[[0., 0., 0.], [0., 0., length]], Za=[1, 8]))


def test_source_separation_checks_dyadic_distances_and_member_axis():
    from fractions import Fraction
    from enerzyme.models.mp.recipe.rotation_risk import _separated

    pair = torch.tensor([[.75, 0.], [0., .75]], dtype=torch.double)
    assert not _separated(pair, 0*pair, Fraction(1))
    pair[1] = torch.tensor([1., 2.**-30])
    assert pair.norm(dim=1).max() == 1.
    assert _separated(pair, 0*pair, Fraction(1))
    with pytest.raises(ValueError, match="shape"):
        _separated(pair, pair[0], Fraction(1))
    with pytest.raises(ValueError, match="Non-finite"):
        _separated(pair, pair*float("inf"), Fraction(1))


def test_exact_force_distances_across_blocks_and_exponent_ranges():
    from fractions import Fraction
    from math import nextafter
    from enerzyme.certification._dyadic import squared_gap_exceeds

    tiny = nextafter(0., 1.)
    x = [1., 1.e200, -3.2]*42 + [tiny, 1., tiny]
    y = [1., -1.e200, 1.e-200]*42 + [0., 1., 0.]
    exact = sum((Fraction(u)-Fraction(v))**2 for u, v in zip(x, y, strict=True))
    assert not squared_gap_exceeds(x, y, exact)
    assert squared_gap_exceeds(x, y, exact-Fraction(tiny)**2)
    assert not squared_gap_exceeds(x, x, 0)
    with pytest.raises(ValueError, match="lengths"):
        squared_gap_exceeds(x, y[:-1], 0)


def test_replacement_lower_limit_for_first_pose_drift():
    from itertools import combinations, product
    from enerzyme.models.mp.recipe.rotation_risk import _replacement_floor

    # Enumerate all symmetric rotation events and drift subsets up to
    # relabeling, for iid draws from four equally likely poses.
    for n in range(1, 5):
        edges = list(combinations(range(n), 2))
        for mask in range(1 << len(edges)):
            rotation = {edge for i, edge in enumerate(edges) if mask & (1 << i)}
            for bad in range(n+1):
                p = q = 0
                for x, y in product(range(n), repeat=2):
                    failure = x < bad or tuple(sorted((x, y))) in rotation
                    p += failure
                    q += failure or y < bad
                assert _replacement_floor(q/n**2) <= p/n**2 + 1.e-15
    assert _replacement_floor(0.) == 0.
    assert _replacement_floor(.75) == .5
    assert _replacement_floor(1.) == .75
    assert _replacement_floor(1.e-20) == 5.e-21


def test_conflict_is_a_lower_probability_bound_without_a_policy():
    source = Spring(anisotropic=True).eval()
    limits = dict(E=1.e-10, Fa=1.e-10)
    frames = [graph(), graph(2.)]
    before = torch.get_rng_state()
    report = check_rotation_budgets(source, frames, tolerance=limits, pairs=32)
    assert torch.equal(torch.get_rng_state(), before)
    assert json.loads(json.dumps(report, allow_nan=False)) == report
    assert report["status"] == "statistical_conflict"
    assert report["separated_pairs"] == 32
    assert report["separated_by_field"] == {"E": 32, "Fa": 32}
    assert report["pairs_per_frame"] == [32, 32]
    assert report["source_probability_lower"] == pytest.approx(.05**(1/32))
    assert report["probability_lower"] == pytest.approx(.05**(1/32) - .25)
    assert "selected" not in report
    with pytest.raises(ValueError, match="successful"):
        apply_rotation_precision(source, report)
    exact = check_rotation_budgets(source, frames, tolerance=limits, pairs=32,
                                   max_probability=report["probability_lower"])
    assert exact["status"] == "undetermined"
    loose = check_rotation_budgets(source, frames, tolerance=limits, change_tolerance=dict(E=5., Fa=5.), pairs=8)
    assert loose["separated_pairs"] == loose["probability_lower"] == 0
    assert loose["status"] == "undetermined"


def test_uniform_conflict_sampling_matches_risk_and_rejects_invalid_requests():
    model = Spring(anisotropic=True).eval()
    frames = [graph(.01), graph(2.)]
    opts = dict(pairs=43, seed=17, frame_sampling="uniform")
    check = check_rotation_budgets(model, frames, tolerance={"E": .125}, change_tolerance={"E": .0625}, **opts)
    control = measure_rotation_risk(model, frames, thresholds={"rotation_E": .25}, **opts)
    assert check["pairs_per_frame"] == control["pairs_per_frame"]
    assert check["separated_pairs"] == control["failures"] and 0 < control["failures"] < 43
    assert check["separated_by_field"] == {"E": control["failures"]}
    assert 0. < check["probability_lower"] < check["source_probability_lower"] < 1.
    with pytest.raises(ValueError, match="at least one graph"):
        check_rotation_budgets(model, [], tolerance={"E": 1.})
    for item in (dict(seed=-1), dict(pairs=True), dict(pairs=0), dict(frame_sampling="partial"),
                 dict(confidence=1.), dict(max_probability=0.), dict(tolerance={}), dict(tolerance={"E": -1.}),
                 dict(change_tolerance={"Fa": 1.}), dict(change_tolerance={"E": float("inf")})):
        with pytest.raises(ValueError):
            check_rotation_budgets(model, frames, **{"tolerance": {"E": .5}, **item})


def test_exact_event_cost_and_all_frames():
    assert rotation_pairs(.05) == 59
    assert rotation_pairs(.05, comparisons=4) == 86
    model, reference = Spring().eval(), Spring(2.).eval()
    thresholds = dict(rotation_E=1.e-12, rotation_Fa=1.e-12, change_E=1.5, change_Fa=3.)
    before = torch.get_rng_state()
    result = measure_rotation_risk(model, graph(), reference=reference, thresholds=thresholds)
    assert result["pairs"] == 59 and result["failures"] == 0 and result["accepted"]
    assert result["probability_upper"] == pytest.approx(1-.05**(1/59))
    assert torch.equal(before, torch.get_rng_state())
    assert result == json.loads(json.dumps(result, allow_nan=False))
    multi = measure_rotation_risk(model, [graph(), graph(2.)], reference=reference, thresholds=thresholds, pairs=9)
    assert multi["failures"] == 9 and not multi["accepted"]
    assert multi["exceedances"]["change_Fa"] == multi["exceedances"]["change_E"] == 9
    assert multi["worst"]["change_E"]["frame"] == 1
    assert multi["probability_upper"] == 1.


def test_stopped_prefix_has_no_confidence_claim():
    params = dict(thresholds={"rotation_Fa": 1.e-10}, pairs=59, seed=53)
    model = Spring(anisotropic=True).eval()
    result = measure_rotation_risk(model, graph(), early_reject=True, **params)
    assert result["pairs"] == result["failures"] == 1 and not result["accepted"]
    assert result["probability_upper"] is None and not result["complete"]
    full = measure_rotation_risk(model, graph(), **params)
    ordinary = measure_precision(model, graph(), **params)
    assert full["maxima"]["rotation_Fa"] == ordinary["observed"]["rotation_Fa"]["max"]
    assert full["probability_upper"] == 1.


def _varying_graphs():
    return [molecular_graph(dict(Ra=[[0., 0., j/5] for j in range(n)], Za=[1]*n))
            for n in (2, 4, 7, 3, 6, 2, 5, 3)]


@pytest.mark.parametrize("sampling", ["all", "uniform"])
def test_grouped_replay_preserves_union_and_tie_order(sampling, monkeypatch):
    from enerzyme.models.mp.recipe.roundoff.control import TraceControl

    data = _varying_graphs()
    model = Spring(anisotropic=True).float().eval()
    params = dict(thresholds=dict(rotation_E=1., rotation_Fa=.7, fp64_E=1.e-8, fp64_reverse_Fa=1.e-5),
                  pairs=16 if sampling == "all" else 137, seed=153, fp64_mode="trace", frame_sampling=sampling)
    grouped = measure_rotation_risk(model, data, **params)
    assert grouped["fp64_control"]["graphs"] <= (6 if sampling == "all" else 12)
    assert grouped["fp64_control"]["checked_poses"] == grouped["frame_pairs"]
    # A sufficiently large cache runs one pair at a time in input order.
    monkeypatch.setattr(TraceControl, "capacity", len(data))
    serial = measure_rotation_risk(model, data, **params)
    for result in (grouped, serial):
        result["fp64_control"].pop("graphs")
    assert grouped == serial
    assert grouped["worst"]["fp64_reverse_Fa"]["pair"] == 0  # all tied at zero
    assert 0 < grouped["exceedances"]["rotation_E"] < params["pairs"]


def test_grouped_rejection_finishes_the_first_trial_and_never_claims_a_limit():
    data = _varying_graphs()
    result = measure_rotation_risk(Spring(anisotropic=True).float().eval(), data, seed=53,
                                   thresholds=dict(rotation_E=1.e-10, fp64_Fa=1.e-4), fp64_mode="trace",
                                   early_reject=True)
    assert result["pairs"] == result["failures"] == 1
    assert result["pairs_per_frame"] == [1]*len(data)
    assert result["probability_upper"] is None and not result["complete"]
    assert result["fp64_control"]["graphs"] == 6


def test_statistical_pass_is_not_a_worst_case_claim():
    options = dict(method="risk", tolerance={"Fa": 1.e-12}, observables="Fa")
    model = Spring().eval()
    report = certify(model, graph(), **options)
    assert report.status == "statistical_pass" and "0/59" in report.summary()
    assert report.evidence["accepted"] and report.evidence["confidence"] == .95
    assert certify(model, graph(), pairs=58, **options).status == "inconclusive"
    assert certify(model, graph(), reference=Spring(2.).eval(),
                   change_tolerance={"Fa": .1}, **options).status == "inconclusive"
    assert certify(model, graph(), method="risk", tolerance={"E": 0.}, seed=19).status == "inconclusive"
    with pytest.raises(ValueError, match="limits"):
        certify(model, graph(), method="risk")


def test_fixed_oxygen_roles():
    data = graph()
    roles = molecular_graph(dict(data, hoh_o_mask=[0, 1]))
    assert roles["hoh_o_mask"].tolist() == [False, True]
    assert certify(Spring().eval(), roles, method="sampled", pairs=3).status == "sampled"
    for mask in ([1, 0], [0, -1], [0], [False, True, False]):
        with pytest.raises(ValueError, match="hoh_o_mask"):
            molecular_graph(dict(data, hoh_o_mask=mask))


@pytest.mark.parametrize("options", [
    dict(max_probability=0), dict(max_probability=1), dict(seed=-1), dict(seed=2**32), dict(comparisons=True),
    dict(thresholds={}), dict(thresholds={"rotation_E": True}), dict(thresholds={"change_Fa": .1}),
    dict(pairs=0), dict(pairs=1.9), dict(confidence=float("nan")),
])
def test_malformed_designs_are_rejected(options):
    with pytest.raises(ValueError):
        measure_rotation_risk(Spring().eval(), graph(), **dict({"thresholds": {"rotation_E": .1}}, **options))


def test_uniform_frame_draws_change_the_event_and_preserve_the_pose_stream():
    import numpy as np

    a = Spring().eval()
    frames = [graph(), graph(2.), graph(3.)]
    opts = dict(pairs=71, seed=7293, thresholds={"change_Fa": 5.},
                reference=Spring(2.).eval())
    state = np.random.get_state()
    result = measure_rotation_risk(a, frames, frame_sampling="uniform", **opts)
    np.testing.assert_equal(state, np.random.get_state())
    draws = np.random.Generator(np.random.PCG64(opts["seed"])).integers(3, size=opts["pairs"])
    assert result["pairs_per_frame"] == np.bincount(draws).tolist()
    assert result["failures"] == result["pairs_per_frame"][2]
    assert 0 < result["failures"] < result["frame_pairs"] == opts["pairs"]
    assert result["worst"]["change_Fa"]["frame"] == 2
    all_frames = measure_rotation_risk(a, frames, **opts)
    assert all_frames["failures"] == opts["pairs"]
    assert all_frames["frame_pairs"] == 3*opts["pairs"]
    assert all_frames["pairs_per_frame"] == [opts["pairs"]]*3
    assert all_frames["probability_upper"] > result["probability_upper"]
    b = Spring(anisotropic=True).eval()
    kwargs = dict(method="risk", pairs=17, tolerance={"Fa": .01})
    common = certify(b, frames[:1], **kwargs)
    single = certify(b, frames, frame_sampling="uniform", **kwargs)
    assert "mean probability" in single.summary()
    assert "frames visited" in single.summary()
    assert certify(b, frames[:1], frame_sampling="uniform", **kwargs).checks == common.checks


@pytest.mark.parametrize("sampling", ["average", False, 1, None, []])
def test_reject_unknown_frame_distributions(sampling):
    with pytest.raises(ValueError, match="frame_sampling"):
        certify(Spring().eval(), [graph()], method="risk", tolerance={"E": .1}, frame_sampling=sampling)
