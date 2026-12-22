"""Hold fixed one union event across observables, configurations and policies."""

import json

import pytest
import torch

from enerzyme import certify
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
        energy = self.k * y.square().sum()
        force, = torch.autograd.grad(energy, x, retain_graph=True)
        return dict(E=energy.reshape(1), Fa=-force)


def graph(length=1.):
    return molecular_graph(dict(Ra=[[0., 0., 0.], [0., 0., length]], Za=[1, 8]))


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
