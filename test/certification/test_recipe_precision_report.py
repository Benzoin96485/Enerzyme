"""Distribution claims are separate from measured values and arithmetic assumptions."""

import json

import pytest
import torch

from enerzyme.models.mp.recipe import format_precision_report, measure_precision


class _Toy(torch.nn.Module):
    def __init__(self, weight=1.):
        super().__init__()
        self.register_buffer("weight", torch.tensor(weight, dtype=torch.double))

    def forward(self, data):
        x = data["Ra"]
        e = self.weight*(x + data.get("offsets", 0.)).square().sum()
        f, = torch.autograd.grad(e, x, retain_graph=True)
        return dict(E=e.reshape(1), Fa=-f)


def _data():
    return dict(Ra=torch.tensor([[.2, -.25, 3.]], dtype=torch.double),
                offsets=torch.tensor([[.5, 2., .25]], dtype=torch.double), N=[1])


def test_orientation_pairs_move_offsets_and_keep_model_change_distinct():
    data = _data()
    rng = torch.get_rng_state()
    options = dict(reference=_Toy(2.).eval(), seed=6, pairs=16, thresholds={"rotation_Fa": 1.e-12, "change_E": 0.})
    report = measure_precision(_Toy().eval(), data, **options)
    assert torch.equal(rng, torch.get_rng_state()) and not data["Ra"].requires_grad
    assert report == measure_precision(_Toy().eval(), data, **options)
    assert report["roundoff"]["status"] == "not_requested"
    obs = report["observed"]
    assert obs["rotation_Fa"]["exceedances"] == 0 and obs["change_E"]["exceedances"] == 16
    assert obs["rotation_E"]["max"] < 1.e-12
    assert obs["change_Fa"]["median"] == pytest.approx(float(2*(data["Ra"]+data["offsets"]).norm()))
    prob = report["probability"]
    assert prob["simultaneous_claims"] == 6
    limits = prob["limits"]
    assert limits["rotation_Fa"]["exceedance_probability_upper"] == pytest.approx(1-(.05/6)**(1/16))
    assert limits["change_E"]["exceedance_probability_upper"] == 1.
    summary = format_precision_report(report)
    assert "0/16" in summary and "16/16" in summary and "simultaneous confidence" in summary
    json.dumps(report, allow_nan=False)


def test_upper_limit_inverts_the_lower_binomial_tail():
    from scipy.stats import binom
    from enerzyme.models.mp.recipe.precision_report import _tail

    for k in (0, 1, 4, 13, 29):
        p = _tail(k, 30, .003)
        assert binom.cdf(k, 30, p) == pytest.approx(.003)


def test_roundoff_only_claims_an_identity_trace():
    pytest.importorskip("flint")
    report = measure_precision(_Toy().eval(), _data(), pairs=3, elementary_units=4)
    result = report["roundoff"]
    assert result["scope"].startswith("identity_pose")
    assert result["status"] == "conditional"
    assert result["Fa"]["frobenius"] >= result["at_identity"]["Fa"]["frobenius"]
    assert "4 elementary units" in format_precision_report(report)
    assert set(report["observed"]) == {"rotation_E", "rotation_Fa"}


@pytest.mark.parametrize("options", [
    dict(pairs=0), dict(confidence=1), dict(seed=2**32), dict(thresholds={"rotation_E": -1.}),
    dict(thresholds={"change_E": .1}), dict(autocast_dtype=torch.float16), dict(elementary_units=0),
])
def test_decline_bad_requests(options):
    with pytest.raises(ValueError):
        measure_precision(_Toy().eval(), _data(), **options)


@pytest.mark.parametrize("library", ["numpy", "python", "torch"])
def test_fail_closed_on_unmoved_geometry_randomness_and_nan(library):
    import random
    import numpy as np
    with pytest.raises(ValueError, match="evaluation"):
        measure_precision(_Toy(), _data())
    with pytest.raises(ValueError, match="geometry"):
        measure_precision(_Toy().eval(), dict(_data(), cell=torch.eye(3)))
    with pytest.raises(ValueError, match="Non-finite"):
        measure_precision(_Toy(float("nan")).eval(), _data(), pairs=1)

    class Random(_Toy):
        def forward(self, data):
            {"numpy": np.random.random, "python": random.random, "torch": lambda: torch.randn(1)}[library]()
            return super().forward(data)

    py, numpy = random.getstate(), np.random.get_state(legacy=False)
    rng = torch.get_rng_state()
    with pytest.raises(ValueError, match="random"):
        measure_precision(Random().eval(), _data(), pairs=2)
    assert torch.equal(rng, torch.get_rng_state())
    assert py == random.getstate()
    np.testing.assert_equal(numpy, np.random.get_state(legacy=False))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_report_never_borrows_cpu_contract():
    report = measure_precision(_Toy().float().cuda().eval(), _data(), pairs=3, elementary_units=4,
                               reference=_Toy().eval())
    assert report["roundoff"]["status"] == "unknown"
    assert report["candidate"]["device"] == "cuda"
    assert report["reference"]["device"] == "cpu"


class _Cancelling(_Toy):
    def forward(self, data):
        x = data["Ra"]
        term = x[:, 0].sum() * self.weight
        force, = torch.autograd.grad(term, x)
        return dict(E=torch.stack((term, -term))[None], Fa=torch.stack((-force, force), -1))


def test_maximum_over_ensemble_members_does_not_cancel_predictions():
    from enerzyme.models.mp.recipe import measure_rotation_risk

    data = _data()
    model = _Cancelling().eval()
    report = measure_precision(model, data, pairs=6, reference=_Cancelling(2.).eval())
    assert report["members"] == 2
    assert report["observed"]["rotation_Fa"]["max"] > .1
    assert report["observed"]["change_Fa"]["max"] == pytest.approx(1.)
    assert "2 ensemble members" in format_precision_report(report)
    risk = measure_rotation_risk(model, data, thresholds={"rotation_E": .01}, pairs=5)
    assert risk["members"] == 2 and risk["failures"] > 0
    with pytest.raises(ValueError, match="members"):
        measure_precision(model, data, pairs=1, reference=_Toy().eval())
