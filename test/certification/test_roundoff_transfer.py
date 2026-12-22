"""Signed local-defect propagation on a fixed CPU VJP."""

import json
import math

import pytest
import torch

from enerzyme.models.mp.recipe import analyze_roundoff

flint = pytest.importorskip("flint")


class Energy(torch.nn.Module):
    def __init__(self, f):
        super().__init__()
        self.f = f

    def forward(self, data):
        x = data["Ra"]
        e = self.f(x).sum().view(1)
        return {"E": e, "Fa": -torch.autograd.grad(e.sum(), x)[0]}


def analyze(f, *, dtype=torch.float32, **options):
    x = torch.tensor([[1., -.2, .35], [.45, 1., .01]], dtype=dtype)
    report = analyze_roundoff(Energy(f).eval(), {"Ra": x}, **options)
    json.dumps(report, allow_nan=False)
    return report


def _check(report):
    s = report["saved_forward"]
    t = s["transfer"]
    assert t["status"] == "conditional_on_saved_forward", t
    assert t["sites"] > 0 and t["slots"] >= t["sites"]
    for k in ("max_abs", "frobenius"):
        assert t["reverse"][k] >= s["reverse"][k]
        assert t["Fa"][k] >= report["observed"]["Fa"][f"{k}_lower"]
    return t


def test_adjoint_reused_with_opposite_signs_cancels_before_magnitude():
    report = analyze(lambda x: torch.nn.functional.silu(x-x), elementary_units=4, adjoint_transfer=True)
    t = _check(report)
    base = report["saved_forward"]["propagated"]["reverse"]
    assert 0 <= t["reverse"]["frobenius"] < 1.e-5*base["frobenius"]


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("f", [
    lambda x: (x.softmax(-1)*x.square()).sum(),
    lambda x: torch.nn.functional.layer_norm(x, (3,)).cos(),
    lambda x: torch.nn.functional.silu(x)*torch.tanh(x),
    lambda x: torch.nn.functional.softplus(x) / (x.square()+1.),
    lambda x: torch.nn.functional.softplus(x, beta=.5) * torch.nn.functional.gelu(x),
    lambda x: torch.add(x.relu(), x.exp(), alpha=-.3),
    lambda x: (x.T @ x).square() + (x.T @ x)*x.sum(),
    lambda x: (x.expand(4, -1, -1).mean(0) * x.sigmoid()).square(),
    lambda x: torch.linalg.cross(x, x.roll(1, 0)).sin(),
    lambda x: x[[0, 0, 1]].square() + x.index_select(0, torch.tensor([1, 0, 0])).cos(),
    lambda x: torch.stack([x, x.roll(1, 0)]).bmm(torch.stack([x.T, x.T])).cos(),
    lambda x: torch.sin(x) * (x > 0),
    lambda x: (x > 0) * torch.cos(x),
    lambda x: torch.zeros_like(x).scatter_reduce(
        0, torch.zeros_like(x, dtype=torch.long), x, "amax").square(),
])
def test_signed_enclosures_include_observed_reverse_gap(f, dtype):
    _check(analyze(f, dtype=dtype, elementary_units=8, adjoint_transfer=True))


def test_resolution_retries_are_separate_from_the_simulated_dtype():
    def cancellation(x):
        return (x.exp()+2.**110)-2.**110

    coarse = analyze(cancellation, dtype=torch.float64, bits=80, max_reference_bits=80)
    assert not coarse["observed"]["E"]["resolved"]
    assert coarse["observed"]["E"]["frobenius_lower"] == 0
    improved = analyze(cancellation, dtype=torch.float64, bits=80)
    reference = improved["real_reference"]
    assert improved["bits"] == 80 and 80 < reference["bits"] <= 160
    assert len(reference["attempts"]) >= 2
    gap = improved["observed"]["E"]
    assert gap["resolved"] and gap["frobenius_lower"] > 1.
    assert math.isclose(gap["frobenius"], gap["frobenius_lower"], rel_tol=1.e-8)


def test_transfer_and_precision_options_are_checked():
    with pytest.raises(ValueError, match="elementary_units"):
        analyze(torch.sin, adjoint_transfer=True)
    with pytest.raises(ValueError, match="max_reference_bits"):
        analyze(torch.sin, bits=160, max_reference_bits=80)
    with pytest.raises(ValueError, match="booleans"):
        analyze(torch.sin, split_vjp="yes")


def test_norm_enclosure_counts_broadcasts_and_overlapping_gathers():
    import numpy as np
    from enerzyme.models.mp.recipe.roundoff_arithmetic import array
    from enerzyme.models.mp.recipe.roundoff_norms import enclose, norm, operator_norm

    arb = flint.arb
    with flint.ctx.workprec(160):
        zero = array([arb(0)]*2)
        v, count = enclose(np.arange(2), array([arb(0, 5)]*2), zero, zero, arb(2))
        assert count == 2 and norm(v) == 2
        weights = array([[arb(3), arb(1)], [arb(-4), arb(1)]])
        assert norm(v, weights) == 10
        assert norm(v[[0, 1, 0, 0, 0]]) == 4
        w, _ = enclose(np.arange(2, 4), array([arb(0, 3)]*2), zero, zero, arb(1))
        joined = norm(np.concatenate([v, w]))
        assert joined >= arb(5).sqrt().lower() and joined < 2.24
        a = array([[arb(3), arb(-4)], [arb(4), arb(3)]])
        assert operator_norm(a) == 5
        assert operator_norm(np.stack([a, a*2])) == 10


def test_recenter_charges_are_included_in_new_block():
    import numpy as np
    from enerzyme.models.mp.recipe.roundoff_arithmetic import array
    from enerzyme.models.mp.recipe.roundoff_norms import enclose

    arb = flint.arb
    with flint.ctx.workprec(160):
        v, count = enclose(np.arange(1), array([arb(0, 5)]), array([arb(.25)]),
                           array([arb(1, .5)]), arb(.75))
        assert count == 1
        assert v[0].ball.contains(2.5) and v[0].ball.contains(-.5)


def test_posterior_caps_are_a_separate_named_condition():
    def square(x):
        for _ in range(4):
            x = torch.nn.functional.silu(x) + x
        return x.square()

    report = analyze(square, elementary_units=8, adjoint_caps=True, adjoint_transfer=True)
    saved = report["saved_forward"]
    primary = _check(report)
    posterior = saved["capped_transfer"]
    assert posterior["status"] == "conditional_on_saved_forward_and_adjoint_caps"
    assert "internal_caps" not in primary and "internal_caps" in posterior
    assert "this run" in posterior["assumption"]
    for metric in ("max_abs", "frobenius"):
        assert posterior["reverse"][metric] >= saved["reverse"][metric]
    only = analyze(square, elementary_units=8, adjoint_caps=True)["saved_forward"]
    assert "transfer" not in only and only["capped_transfer"] == posterior
    with pytest.raises(ValueError, match="elementary_units"):
        analyze(square, adjoint_caps=True)
