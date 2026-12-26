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


def test_aligned_norm_is_tight_above_the_exact_gap_including_subnormals():
    from fractions import Fraction
    import math
    import random
    import sys
    from enerzyme.certification._dyadic import distance_upper

    tiny = math.ulp(0.)
    assert distance_upper([1.], [1.]) == 0.
    assert distance_upper([3., 4.], [0., 0.]) == 5.
    assert distance_upper([tiny, tiny], [0., 0.]) == 2*tiny
    assert distance_upper([1.], [-2.**-60]) == math.nextafter(1., math.inf)
    assert distance_upper([1., 2.**-30], [0., 0.]) == math.nextafter(1., math.inf)
    assert distance_upper([1.e300], [0.]) == 1.e300
    with pytest.raises(ValueError, match="Non-finite"):
        distance_upper([sys.float_info.max], [-tiny])

    rng = random.Random(716)
    for n in (1, 3, 64, 65, 134):
        for exponent in (-1060, -500, 1, 400, 1015):
            x, y = [[math.ldexp(rng.uniform(-1., 1.), exponent) for _ in range(n)] for _ in range(2)]
            if n > 64:
                x[-1], y[-1] = tiny, 0.
            squared = sum((Fraction(a)-Fraction(b))**2 for a, b in zip(x, y, strict=True))
            upper = distance_upper(x, y)
            assert Fraction(math.nextafter(upper, 0.))**2 < squared <= Fraction(upper)**2


def test_vectorized_exact_distances_across_signed_digits_and_member_rows():
    from fractions import Fraction
    import math
    from enerzyme.certification._dyadic import distance_upper, squared_gap_exceeds
    from enerzyme.models.mp.recipe.precision_report import _distance
    from enerzyme.models.mp.recipe.rotation_risk import _separated

    # Include opposite signs, carries across digits and a final partial block.
    size = 2**16 + 5
    for scale in (math.ulp(0.), 1.e-180, 1., 1.e180):
        a = [scale, -scale, 0., math.ldexp(scale, 26), math.ldexp(scale, -40)]
        b = [-scale, 0., scale, math.ldexp(scale, -18), math.ldexp(scale, 24)]
        x = (a * (1 + size//len(a)))[:size]
        y = (b * (1 + size//len(b)))[:size]
        terms = [(Fraction(p)-Fraction(q))**2 for p, q in zip(a, b, strict=True)]
        exact = sum(terms)*(size//len(a)) + sum(terms[:size % len(a)])
        assert not squared_gap_exceeds(x, y, exact)
        assert squared_gap_exceeds(x, y, exact-Fraction(math.ulp(0.))**2)
        upper = distance_upper(x, y)
        assert Fraction(math.nextafter(upper, 0.))**2 < exact <= Fraction(upper)**2

    forces = torch.zeros(2, 24, 3, dtype=torch.double)
    forces[0, 0, 0] = 1.
    forces[1, 0] = torch.tensor([1., 2.**-35, 0.])
    energy = forces.new_zeros(2)
    assert _separated(forces, -forces, Fraction(4))
    assert _distance(energy, forces, energy, -forces) == (0., math.nextafter(2., math.inf))


def test_budget_precheck_and_risk_agree_when_the_gap_rounds_down_to_the_limit():
    from enerzyme import compile_rotation_precision

    class Step(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("high", torch.tensor(1., dtype=torch.double))
            self.register_buffer("low", torch.tensor(-2.**-60, dtype=torch.double))

        def forward(self, data):
            x = data["Ra"]
            return dict(E=torch.where(x[1, :1] > 0, self.high, self.low), Fa=x*0)

    model = Step().eval()
    assert model.high - model.low == 1.
    limits = dict(tolerance={"E": 1.}, change_tolerance={"E": 0.})
    opts = dict(pairs=64, seed=508)
    pre = check_rotation_budgets(model, graph(), **limits, **opts)
    assert pre["status"] == "statistical_conflict"
    compare = dict(thresholds={"rotation_E": 1., "change_E": 0.}, reference=model)
    sample = measure_precision(model, graph(), **compare, **opts)
    risk = measure_rotation_risk(model, graph(), **compare, **opts)
    assert risk["failures"] == pre["separated_pairs"] == sample["observed"]["rotation_E"]["exceedances"]
    assert risk["maxima"]["rotation_E"] > 1. and not risk["accepted"]
    _, policy = compile_rotation_precision(model, graph(), **limits, **opts, screen_pairs=16,
                                           allow_downcast=False, max_local=0)
    assert policy["selected"] is None and policy["candidates"][0]["screen"]["failures"]
    assert policy["design"]["distance_rule"] == sample["distance_rule"] == risk["distance_rule"]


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


def test_budget_looks_stop_at_a_corrected_lower_limit_without_repeating_work(monkeypatch):
    from enerzyme.models.mp.recipe import rotation_risk

    source = Spring(anisotropic=True).eval()
    frames = [graph(), graph(2.)]
    calls = []
    run = rotation_risk._run

    def counted(*args, **kwargs):
        calls.append(None)
        return run(*args, **kwargs)

    monkeypatch.setattr(rotation_risk, "_run", counted)
    report = check_rotation_budgets(source, frames, tolerance={"Fa": 0.}, check_at=[1, 4], pairs=32)
    assert report["status"] == "statistical_conflict"
    assert report["stopped_early"] and report["planned_pairs"] == 32
    assert report["pairs"] == report["separated_pairs"] == 4
    assert report["pairs_per_frame"] == [4, 4] and len(calls) == 2*2*4
    assert report["check_at"] == [1, 4] and report["comparisons"] == 3
    assert report["alpha"] == pytest.approx(.05/3)
    assert [x["pairs"] for x in report["looks"]] == [1, 4]
    assert report["looks"][0]["probability_lower"] < report["max_probability"]
    assert report["source_probability_lower"] == pytest.approx((.05/3)**.25)
    assert report["probability_lower"] == report["looks"][-1]["probability_lower"]
    assert report == json.loads(json.dumps(report, allow_nan=False))
    # A split tail can be too small to subtract from one in binary64.
    near_one = 1 - 2.**-53
    tiny = check_rotation_budgets(source, frames, tolerance={"Fa": 0.}, check_at=(1, 2),
                                  pairs=4, confidence=near_one)
    assert tiny["looks"][0]["source_probability_lower"] == pytest.approx((1-near_one)/3, abs=0.)
    assert tiny["status"] == "undetermined" and not tiny["stopped_early"]


def test_budget_looks_match_every_uniform_prefix_and_validate_the_plan():
    source = Spring(anisotropic=True).eval()
    frames = [graph(.01), graph(2.)]
    opts = dict(tolerance={"E": .125}, seed=17, frame_sampling="uniform", max_probability=.9)
    planned = check_rotation_budgets(source, frames, pairs=43, check_at=(4, 17), **opts)
    assert not planned["stopped_early"] and planned["pairs"] == 43
    assert planned["status"] == "undetermined"
    assert [v["pairs"] for v in planned["looks"]] == [4, 17, 43]
    for look in planned["looks"]:
        single = check_rotation_budgets(source, frames, pairs=look["pairs"], confidence=1-.05/3, **opts)
        assert single["separated_pairs"] == look["separated_pairs"]
        assert single["probability_lower"] == pytest.approx(look["probability_lower"])
    assert planned["pairs_per_frame"] == single["pairs_per_frame"]
    assert planned["separated_by_field"] == single["separated_by_field"]
    for invalid in (None, 4, "4", {4}, (True,), (1.,), (0,), (-1,), (43,), (44,), [3, 2], (2, 2)):
        with pytest.raises(ValueError, match="check_at"):
            check_rotation_budgets(source, frames, pairs=43, check_at=invalid, **opts)


def test_budget_plan_bounds_chance_of_a_false_conflict_at_any_look():
    from itertools import product
    from enerzyme.models.mp.recipe.rotation_risk import _replacement_floor, _source_limit

    # The separation probability can reach 2p-p^2 at the admissible
    # replacement risk p. Enumerate a small plan including shared prefixes.
    p = .2
    q = 2*p - p*p
    plan = (2, 4, 8)
    reject = {(n, k) for n in plan for k in range(n+1)
              if _replacement_floor(_source_limit(k, n, .95, len(plan))) > p}
    chance = sum(q**sum(z) * (1-q)**(8-sum(z)) for z in product((0, 1), repeat=8)
                 if any((n, sum(z[:n])) in reject for n in plan))
    assert 0 < chance <= .05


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


@pytest.mark.parametrize("metric", ["change_E", "fp64_Fa"])
def test_first_pose_limits_skip_second_execution_and_preserve_draws(metric, monkeypatch):
    from enerzyme.models.mp.recipe import precision_report

    model = Spring(anisotropic=True).float().eval()
    frames = [graph(), graph(2.)]
    extra = dict(reference=Spring().eval()) if metric == "change_E" else dict(fp64_mode="trace")
    calls = []
    run = precision_report._run

    def counted(net, *args, **kwargs):
        if net is model:
            calls.append(None)
        return run(net, *args, **kwargs)

    monkeypatch.setattr(precision_report, "_run", counted)
    limits = {metric: 1.e-8}
    trial = measure_rotation_risk(model, frames, thresholds=limits, pairs=5, **extra)
    # In trace mode the first pose runs inside TraceControl.
    assert trial["frame_pairs"] == 10
    assert len(calls) == (0 if metric == "fp64_Fa" else 10)
    calls.clear()
    full = measure_rotation_risk(model, frames, thresholds=dict(limits, rotation_E=10.), pairs=5, **extra)
    assert len(calls) == (10 if metric == "fp64_Fa" else 20)
    if metric == "fp64_Fa":
        assert trial["fp64_control"]["checked_poses"] == full["fp64_control"]["checked_poses"] == 10
    for key in ("maxima", "worst", "exceedances"):
        assert trial[key][metric] == full[key][metric]
    assert trial["probability_upper"] == full["probability_upper"]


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
