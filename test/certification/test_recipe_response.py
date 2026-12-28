"""Whole-model response measurements and the fixed-coordinate cut calculus."""

import json

import pytest
import torch

from enerzyme.models.mp.ops.response import response_recorder
from enerzyme.models.mp.ops.softmax import segment_softmax
from enerzyme.models.mp.recipe import analyze_symmetry, measure_force_response
from enerzyme.models.mp.recipe.response import _Recorder
from enerzyme.diagnostics.audit.response import records
from ..recipes.test_recipe_moment_paths import _potential


def test_maximum_change_invalidates_slope_control():
    def run(values, recorder):
        token = response_recorder.set(recorder)
        try:
            segment_softmax(torch.tensor(values), torch.tensor([0, 0]), 1, detach_max=True, eps=.1)
        finally:
            response_recorder.reset(token)

    reference = _Recorder()
    run([.1, .2], reference)
    run([.1, .3], _Recorder(reference))
    with pytest.raises(ValueError, match="maximum"):
        run([.3, .2], _Recorder(reference))


@pytest.mark.parametrize("clamp", [False, True])
def test_two_cuts_include_the_cross_term(clamp):
    x = torch.tensor([.6, .4, -.1], dtype=torch.double, requires_grad=True)
    i = torch.tensor([0, 0, 0])

    def energy(detach):
        params = dict(clamp_min=4.) if clamp else dict(eps=.4)
        a = segment_softmax(x, i, 1, detach_max=detach, **params)
        b = segment_softmax(x + 3*a, i, 1, detach_max=detach, eps=.3)
        return (a + b.square()).sum()

    partial = -torch.autograd.grad(energy(True), x)[0]
    total = -torch.autograd.grad(energy(False), x)[0]
    recorder = _Recorder()
    token = response_recorder.set(recorder)
    try:
        value = energy(True)
    finally:
        response_recorder.reset(token)
    gap = recorder.correction(value, x, partial)
    assert len(recorder.cuts) == 2 and gap.norm() > .01
    assert sum(c.metadata["product_envelope"] for c in recorder.cuts) >= gap.norm()
    torch.testing.assert_close(gap, total - partial, rtol=1.e-11, atol=1.e-13)


@pytest.mark.parametrize("name", ["equiformer", "equiformer_v2", "equiformer_v3", "tece", "spinconv", "penne"])
def test_fixed_branch_measurements_are_reproducible(name):
    rows = list(records(name))
    json.dumps(rows, allow_nan=False)
    native = [r for r in rows if r["backend"] == "native"]
    recipe = [r for r in rows if r["backend"] == "recipe"]
    for a, b in zip(native, recipe, strict=True):
        for key in ("executed", "correction"):
            torch.testing.assert_close(torch.tensor(a[key], dtype=torch.double),
                                       torch.tensor(b[key], dtype=torch.double), atol=1.e-13, rtol=1.e-11)
        assert a["source_gradient"] == "conditional" and 0 < a["force_gap"] <= a["product_envelope"]
        assert all(s["cotangent_norm"] <= s["cotangent_envelope"] * (1 + 1.e-12) for s in a["sites"])
    r = native[0]
    if name in ("spinconv", "penne"):
        s = r["slope"]
        assert abs(s["finite_difference"] - s["restored"]) < .05 * abs(s["finite_difference"] - s["executed"])
        if name == "spinconv":
            assert 0 < r["sites"][0]["held_poles"] < r["sites"][0]["rows"]
        else:
            assert native[-1]["force_gap"] < r["force_gap"] * 1.e-4
            assert native[-1]["sites"][0]["steps"] > 2
    else:
        assert len(r["sites"]) == 2
        assert all(s["min_winner_mass"] > 0 and s["ties"] == 0 for s in r["sites"])
        assert r["force_gap"] < 1.e-13


def test_slope_steps_share_one_envelope_per_pose(monkeypatch):
    poses = []

    def measure(model, data, **options):
        result = measure_force_response(model, data, **options)
        if "product_envelope" in result:
            poses.append(data["Ra"].tolist())
        return result

    monkeypatch.setattr("enerzyme.diagnostics.audit.response.measure_force_response", measure)
    steps = [1.e-5, 2.e-5, 5.e-6]
    rows = list(records("spinconv", steps=steps))
    assert [row["backend"] for row in rows] == ["native", "recipe"]
    assert len(poses) == 4 and poses[:2] == poses[2:] and poses[0] != poses[1]
    for row in rows:
        assert [s["step"] for s in row["controls"]] == steps
        assert row["slope"] == row["controls"][0]
        assert row["force_gap"] <= row["product_envelope"]


def test_table_check_does_not_depend_on_default_dtype():
    dtype = torch.get_default_dtype()
    try:
        for initial, checking in ((torch.float32, torch.float64), (torch.float64, torch.float32)):
            torch.set_default_dtype(initial)
            model = _potential("tece", "recipe")
            torch.set_default_dtype(checking)
            assert analyze_symmetry(model)["derivatives"]["gradient_consistency"] == "conditional"
            with pytest.raises(ValueError, match="eager evaluation"):
                measure_force_response(model.train(), {})
    finally:
        torch.set_default_dtype(dtype)
