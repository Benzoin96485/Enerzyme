"""A distance bracket need not resolve the numerical branch used by E."""

import json

import numpy as np
import pytest
import torch

from enerzyme import assess
from enerzyme.certification import load_model
from enerzyme.models.mp.recipe import calibrate_continuity


def _recipe():
    # An atom with no remaining neighbors switches from x to -x even
    # though every message contributing to its receiver sum vanishes.
    ops = [
        ["mass", "sum_receiver", "window"],
        ["predicate", "scale", "mass", -1.],
        ["negative", "scale", "x", -1.],
        ["choice", "where_lt", "predicate", "x", "negative", 0.],
        ["message", "mul", "mass", "x"],
        ["next", "add", "choice", "message"],
    ]
    return dict(schema=2, channels=8, num_rbf=4, cutoff=5., edge_convention="receiver_i", vectors=False,
                blocks={"pass": dict(ops=ops, returns=["next"])}, schedule=["pass"])


def _frames(h):
    # The second neighbor of atom 1 is atom 2's last neighbor.
    return np.array([[[0., 0., 0.], [1.25, 0., 0.], [6.25 + step, 0., 0.]] for step in (-h, h)])


def test_lost_last_neighbor_branch_preserves_confirmed_work_and_reports_unresolved(tmp_path):
    model = load_model(_recipe(), init_seed=9, dtype=torch.float64).eval()
    original = {key: value.clone() for key, value in model.state_dict().items()}
    path = tmp_path / "crossing.npz"
    work = []
    for half_step in (1.e-2, 1.e-3):
        np.savez(path, R=_frames(half_step), z=[8, 6, 1])
        report = assess(model, trajectory=path, cutoff=5., limits={"contact_work": 1.e-3, "contact_unresolved": 0})
        assert report["status"] == "fail" and "contact_work" in report["exceeded"]
        data = report["contacts"]
        assert data["input_resolution"]["summary"][-1]["resolved"] == 1
        work.append(report["metrics"]["contact_work"])
        assert work[-1] > 1.e-2
        json.dumps(report, allow_nan=False)
    assert work[0] == pytest.approx(work[1], rel=1.e-6)
    from enerzyme.diagnostics.assessment import _verdict

    # Archived decisions must derive from the same per-event evidence.
    saved = json.loads(json.dumps(report))
    saved["metrics"] = {}
    replay = _verdict(saved)
    assert replay["status"] == "fail" and replay["metrics"]["contact_work"] == work[-1]
    assert "contact_resolution" in replay["review"]
    coarse, fine = data["worst_work"]["probes"]
    assert abs(fine["jump"]) < 1.e-6 < abs(coarse["jump"])
    assert any(m["operation"] == "where" and m["active"] == [3, 2] and m["rows"] == [3, 3]
               for m in coarse["masks"])
    assert any(m["operation"] == "window" and not m["changed"] for m in fine["masks"])
    assert any(m["operation"] == "where" and m["rows"] == [3, 3] and not m["changed"] for m in fine["masks"])
    assert data["resolution"]["unresolved"] == data["resolution"]["confirmed"] == 1
    restored = data["worst_work"]["resolution"]["replay"]
    assert restored["eps"] == fine["eps"] and restored["calls"]
    assert restored["jump"] - fine["jump"] == pytest.approx(coarse["jump"], rel=1.e-6)
    assert data["net_jump"] is None
    assert all(torch.equal(value, original[key]) for key, value in model.state_dict().items())
    assert not any(m._forward_pre_hooks for m in model.modules())


def test_no_active_window_at_either_scale_is_not_zero_jump_evidence():
    model = load_model(_recipe(), init_seed=9, dtype=torch.float64).eval()
    data = calibrate_continuity(model, _frames(1.e-6), atomic_numbers=[8, 6, 1])["calibration"]
    assert data["isolated"] == 1
    assert data["input_resolution"]["summary"][-1]["resolved"] == 1
    assert data["resolution"]["unresolved"] == 1
    assert data["resolution"]["confirmed"] == 0
    assert data["net_jump"] is None


def test_smooth_fast_transition_does_not_inherit_coarse_work():
    def smooth(x):
        u = (x[:, 2, 0] - 6.25) * 1.e5
        energy = np.tanh(u)
        force = np.zeros_like(x)
        force[:, 2, 0] = -1.e5 * (1 - energy**2)
        return energy, force

    data = calibrate_continuity(_recipe(), _frames(1.e-2), evaluate=smooth, energy_tolerance=1.e-3)["calibration"]
    assert data["summary"][0]["max_jump"] > 1.
    assert data["summary"][1]["max_jump"] < 1.e-3
    assert data["above_tolerance"] == 0
    assert data["resolution"]["rechecked"] == 1
    assert data["resolution"]["unresolved"] == data["resolution"]["confirmed"] == 0
    assert data["resolution"]["max_jump"] == data["summary"][-1]["max_jump"]


def test_suspicious_callback_plateau_without_mask_observation_is_inconclusive():
    def ambiguous(x):
        return (x[:, 2, 0] < 6.25 - 1.e-7).astype(float), np.zeros_like(x)

    data = calibrate_continuity(_recipe(), _frames(1.e-2), evaluate=ambiguous)["calibration"]
    result = data["measurements"][0]["resolution"]
    assert result["reason"] == "scale_disagreement"
    assert data["resolution"]["unresolved"] == 1
    assert data["resolution"]["confirmed"] == 0
    assert data["net_jump"] is None


def _weighted_recipe(*ops):
    spec = _recipe()
    spec["blocks"]["pass"]["ops"] = [
        *ops, ["mass", "sum_receiver", "weight"], ["message", "mul", "mass", "x"],
        ["next", "add", "x", "message"],
    ]
    return spec


def test_numerical_window_loss_alone_does_not_confirm_a_jump():
    # A steep but C1 activation saturates at both larger displacements.
    # At the finest one, rounding kills its argument. A bare observation
    # that a real-valued window vanished is insufficient to claim a jump.
    spec = _weighted_recipe(["scaled", "scale", "window", 3.e15], ["weight", "tanh", "scaled"])
    model = load_model(spec, init_seed=9, dtype=torch.float64).eval()
    data = calibrate_continuity(model, _frames(1.e-3), atomic_numbers=[8, 6, 1])["calibration"]
    measured, = data["measurements"]
    coarse, fine = measured["probes"]
    assert abs(fine["jump"]) < .1 * abs(coarse["jump"])
    assert measured["recheck"]["jump"] == pytest.approx(coarse["jump"], rel=.02)
    assert data["resolution"]["unresolved"] == 1
    assert data["resolution"]["confirmed"] == 0
    assert data["resolution"]["max_jump"] == abs(fine["jump"])


def _steep_selector(conditional, bias=0., *, seed=9):
    spec = _weighted_recipe(["scaled", "scale", "window", 3.e15], ["weight", "tanh", "scaled"])
    block = spec["blocks"]["pass"]
    block["ops"] += [
        ["s", "sum_receiver", "window"], ["s2", "mul", "s", "s"],
        ["corr", "mul", "s2", "x"], ["plus", "add", "next", "corr"],
    ]
    if conditional:
        if bias:
            block["ops"] += [["bias", "scale", "x", bias], ["other", "add", "next", "bias"]]
        block["ops"] += [
            ["n", "scale", "s", -1.], ["selected", "where_lt", "n", "plus", "other" if bias else "next", 0.],
        ]
    block["returns"] = [block["ops"][-1][0]]
    return load_model(spec, init_seed=seed, dtype=torch.float64).eval()


@pytest.mark.parametrize("seed,status", [(9, "review"), (1, "fail")])
def test_equivalent_steep_signals_keep_the_same_verdict(tmp_path, seed, status):
    # s >= 0. At s=0, x*s**2 and its first derivative vanish, so the
    # two implementations agree even when their observed selectors differ.
    path = tmp_path / "frames.npz"
    np.savez(path, R=_frames(1.e-3), z=[8, 6, 1])
    limits = {"contact_work": 1.e-3, "contact_unresolved": 0}
    reports = [assess(_steep_selector(flag, seed=seed), trajectory=path, limits=limits) for flag in (False, True)]
    plain, conditional = (r["contacts"]["worst_work"] for r in reports)
    assert reports[0]["status"] == reports[1]["status"] == status
    for a, b in zip([*plain["probes"], plain["recheck"]], [*conditional["probes"], conditional["recheck"]]):
        assert a["jump"] == b["jump"] and a["max_dF"] == b["max_dF"]
    coarse, fine = conditional["probes"]
    assert abs(coarse["jump"]) > limits["contact_work"]
    assert (abs(fine["jump"]) > limits["contact_work"]) == (status == "fail")
    replay = conditional["resolution"]["replay"]
    assert replay["eps"] == fine["eps"] and replay["jump"] == fine["jump"]
    assert all(r["metrics"]["contact_work"] == abs(fine["jump"]) for r in reports)
    assert all(r["contacts"]["resolution"]["confirmed"] == 0 for r in reports)


def test_tiny_real_jump_cannot_confirm_an_unrelated_smooth_plateau():
    # This switch really is discontinuous. Its contribution is much too
    # small to explain the large finite-step work of the tanh path.
    data = calibrate_continuity(_steep_selector(True, 1.e-5), _frames(1.e-3),
                                atomic_numbers=[8, 6, 1], energy_tolerance=1.e-3)["calibration"]
    event, = data["measurements"]
    coarse, fine = event["probes"]
    effect = event["resolution"]["replay"]["jump"] - fine["jump"]
    assert 1.e-9 < abs(effect) < 1.e-3 < abs(coarse["jump"])
    assert data["resolution"]["max_jump"] == abs(fine["jump"])
    assert data["resolution"]["unresolved"] == 1
    assert data["resolution"]["confirmed"] == data["above_tolerance"] == 0


def test_bessel_crossing_observes_the_inner_clamp_on_unchanged_rows():
    from copy import deepcopy
    from enerzyme.models.presets.recipe import DEFAULT_LAYER_PARAMS

    recipe = _recipe()
    recipe["blocks"]["pass"]["ops"] = [
        ["project", "linear_no_bias", "rbf", "C"], ["s", "sum_receiver", "project"], ["next", "add", "s", "x"],
    ]
    layers = deepcopy(DEFAULT_LAYER_PARAMS)
    layers[1] = dict(name="SphericalBesselRBF", params=dict(max_l=1, cutoff_sr=3.))
    params = dict(dim_embedding=8, num_rbf=4, max_Za=94, cutoff_sr=5., recipe=recipe)
    ff = dict(architecture="recipe", layers=layers, build_params=params)
    model = load_model({"Modelhub": {"internal_FFs": {"FF01": ff}}}, init_seed=9, dtype=torch.float64).eval()
    frames = _frames(.01)
    frames[:, 2, 0] -= 2.
    result = calibrate_continuity(model, frames, atomic_numbers=[8, 6, 1], cutoff=3.)
    data = result["calibration"]
    assert data["input_pairs"] == 5. and data["cutoff"] == 3.
    assert data["resolution"]["max_dF"] > 1.e-3
    assert data["resolution"]["max_jump"] < 1.e-8
    fine = data["measurements"][0]["probes"][-1]
    assert any(m["operation"] == "clamp_max" and m["active"] == [4, 2] and m["rows"] == [6, 6]
               for m in fine["masks"])


def test_receiver_floor_is_neither_a_radius_nor_a_second_graph():
    spec = _weighted_recipe(["weight", "normalize_receiver", "window", .5])
    model = load_model(spec, init_seed=9, dtype=torch.float64).eval()
    data = calibrate_continuity(model, _frames(.01), atomic_numbers=[8, 6, 1])["calibration"]
    assert data["cutoff"] == 5. and data["events"] == 1
    with pytest.raises(ValueError, match="atomic boundary"):
        calibrate_continuity(model, _frames(.01), atomic_numbers=[8, 6, 1], cutoff=.5)


def test_require_pass_exposes_static_review_and_measured_failure(monkeypatch, capsys, tmp_path):
    import sys
    import yaml

    from enerzyme.cli import main

    source = tmp_path / "conditional.yaml"
    source.write_text(yaml.safe_dump(_recipe(), sort_keys=False))
    path = tmp_path / "crossing.npz"
    np.savez(path, R=_frames(1.e-3), z=[8, 6, 1])
    base = ["enerzyme", "assess", str(source), "--json", "--require-pass"]
    for expected, options in (
        ("review", []),
        ("fail", ["--trajectory", str(path), "--cutoff", "5", "--limit", "contact_work=0.001",
                  "--limit", "contact_unresolved=0"]),
    ):
        monkeypatch.setattr(sys, "argv", base + options)
        assert main() == 1
        result = json.loads(capsys.readouterr().out)
        assert result["status"] == expected and "continuity" in result["review"]
        assert all(c["status"] == "certified" for c in result["contracts"].values())
        assert result["continuity"]["issues"][0]["witness"]["condition"]["kind"] == "predicate"
        if expected == "fail":
            assert result["contacts"]["resolution"]["confirmed"] == 1
            assert "contact_work" in result["exceeded"]
