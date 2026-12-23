"""Screening, fresh validation, and replay of inference precision choices."""

import json
import sys

import pytest
import torch

from enerzyme import apply_rotation_precision, compile_rotation_precision


class Harmonic(torch.nn.Module):
    def __init__(self, *, fragile=False):
        super().__init__()
        self.spring = torch.nn.Parameter(torch.tensor(1., dtype=torch.float32))
        self.fragile = fragile

    def forward(self, data):
        x = data["Ra"]
        energy = self.spring * x.square().sum()
        if self.fragile and self.spring.dtype == torch.float32:
            energy = energy + 1.e-2*x[:, 0].sum()
        f, = torch.autograd.grad(energy, x)
        return {"E": energy[None], "Fa": -f}


DATA = dict(Za=[1, 1], Ra=[[0., 0., 0.], [1., .13, -.2]])
OPTIONS = dict(tolerance={"E": 1.e-4, "Fa": 1.e-4}, max_probability=.2, confidence=.9, repeats=1)


def test_pilot_survivors_only_and_replay():
    model = Harmonic(fragile=True).eval()
    state = torch.get_rng_state()
    chosen, report = compile_rotation_precision(model, DATA, change_tolerance={"E": .1, "Fa": .1}, **OPTIONS)
    assert torch.equal(state, torch.get_rng_state())
    assert model.spring.dtype == torch.float32 and model.spring.grad is None
    assert report["selected"] == "fp64" and report["status"] == "statistical_pass"
    a, b = report["candidates"]
    assert a["screen"]["failures"] and "validation" not in a
    assert b["screen"]["seed"] != b["validation"]["seed"]
    assert b["validation"]["comparisons"] == 1 and b["validation"]["complete"]
    restored = apply_rotation_precision(model, json.loads(json.dumps(report, allow_nan=False)))
    assert chosen.spring.dtype == restored.spring.dtype == torch.float64
    with torch.no_grad():
        model.spring.add_(.1)
    with pytest.raises(ValueError, match="model tensors"):
        apply_rotation_precision(model, report)


def test_drift_can_veto_a_more_equivariant_model():
    model = Harmonic(fragile=True).eval()
    result, report = compile_rotation_precision(model, DATA, **OPTIONS)
    assert result is not model and result.spring.dtype == torch.float32
    assert report["status"] == "unresolved" and report["selected"] is None
    trial = report["candidates"][-1]["screen"]
    assert trial["exceedances"]["change_Fa"] > 0 and trial["exceedances"]["rotation_Fa"] == 0
    with pytest.raises(ValueError, match="successful"):
        apply_rotation_precision(model, report)


def test_confirmation_uses_holdouts_and_adjusts_all_policies(monkeypatch):
    monkeypatch.setattr("enerzyme.models.mp.rotation_precision._latency",
                        lambda net, *args: [1. if net.spring.dtype == torch.float32 else 2.])
    model = Harmonic(fragile=True).eval()
    # An anisotropic energy term disappears at zero. Only the disjoint
    # nonzero holdout can discard the faster (FP32) candidate here.
    zero = dict(DATA, Ra=[[0., 0., 0.], [0., 0., 0.]])
    result, report = compile_rotation_precision(
        model, zero, holdouts=[DATA], tolerance={"E": 1.e-4}, change_tolerance={"E": .1},
        max_probability=.25, repeats=1, min_latency_gain=.1,
    )
    assert report["selected"] == "fp64" and result.spring.dtype == torch.float64
    assert report["design"]["comparisons"] == 2
    a, b = report["candidates"]
    assert a["screen"]["frames"] == 1 and a["validation"]["frames"] == 2
    assert not a["validation"]["complete"] and a["validation"]["probability_upper"] is None
    assert b["validation"]["alpha"] == pytest.approx(.025)
    assert b["validation"]["pairs"] == 13
    assert b["latency_gain"] == -1.


@pytest.mark.parametrize("gain,expected", [(0., "fp64"), (.05, "original")])
def test_latency_margin_only_changes_order(monkeypatch, gain, expected):
    monkeypatch.setattr("enerzyme.models.mp.rotation_precision._latency",
                        lambda net, *args: [9., 10., 11.] if net.spring.dtype == torch.float32 else [9., 9.9, 10.])
    _, report = compile_rotation_precision(Harmonic().eval(), DATA, min_latency_gain=gain,
                                          **{**OPTIONS, "repeats": 3})
    assert report["selected"] == report["design"]["validation_order"][0] == expected
    assert report["design"]["comparisons"] == 2
    a, b = report["candidates"]
    assert a["median_ms"] == 10. and a["mad_ms"] == 1.
    assert b["median_ms"] == 9.9 and b["latency_gain"] == pytest.approx(.01)
    assert len(b["samples_ms"]) == 3


def test_insufficient_count_or_malformed_budgets_fail_closed():
    model = Harmonic().eval()
    _, report = compile_rotation_precision(model, DATA, pairs=1, **OPTIONS)
    assert report["status"] == "unresolved" and "At least" in report["reason"]
    for opts in [dict(holdouts=[{}]), dict(tolerance={}), dict(screen_pairs=0), dict(seed=2**32), dict(max_probability=1.),
                 dict(change_tolerance={"Fa": 1.}), dict(allow_downcast=1), dict(max_local=-1),
                 dict(min_latency_gain=True), dict(min_latency_gain=float("nan")), dict(min_latency_gain=1)]:
        with pytest.raises(ValueError):
            compile_rotation_precision(model, DATA, **{**OPTIONS, **opts})
    with pytest.raises(ValueError, match="evaluation mode"):
        compile_rotation_precision(model.train(), DATA, **OPTIONS)


def test_cli_calibrate_and_apply(tmp_path, monkeypatch, capsys):
    from enerzyme.cli import main

    dataset = tmp_path / "data.json"
    dataset.write_text(json.dumps([DATA, DATA]))
    policy = tmp_path / "policy.json"
    source = ["schnet", "--init-seed", "24", "--dataset", str(dataset)]
    args = ["enerzyme", "precision", *source, "--holdout-frames", "1", "--tolerance", "Fa=.001",
            "--screen-pairs", "1", "--repeats", "1", "--max-probability", ".5", "--max-local", "2",
            "--min-latency-gain", ".1"]
    monkeypatch.setattr(sys, "argv", [*args, "--output", str(policy)])
    assert main() == 0
    data = json.loads(policy.read_text())
    assert data["frames"] == [0] and data["holdout_frames"] == [1]
    assert data["design"]["min_latency_gain"] == .1
    assert any(row["name"].startswith("local_") for row in data["candidates"])
    assert "Joint exceedance" in capsys.readouterr().out
    monkeypatch.setattr(sys, "argv", [*args, "--frame-sampling", "uniform"])
    assert main() == 0 and "Mean exceedance" in capsys.readouterr().out
    check = ["enerzyme", "certify", *source, "--method", "risk", "--precision-policy", str(policy),
             "--tolerance", "Fa=.001", "--max-probability", ".5", "--seed", "12"]
    monkeypatch.setattr(sys, "argv", check)
    assert main() == 0 and "statistical_pass" in capsys.readouterr().out
    for flags in (["--all-frames"], ["--frames", "1"]):
        monkeypatch.setattr(sys, "argv", [*args, *flags])
        with pytest.raises(SystemExit, match="2"):
            main()


def test_replay_checks_options_and_completed_evidence():
    from copy import deepcopy

    model = Harmonic().eval()
    _, report = compile_rotation_precision(model, DATA, **OPTIONS)
    assert report["status"] == "statistical_pass"
    with pytest.raises(ValueError, match="program"):
        apply_rotation_precision(Harmonic(fragile=True).eval(), report)
    with model.register_forward_hook(lambda *args: None):
        with pytest.raises(ValueError, match="hooks"):
            apply_rotation_precision(model, report)
    for mutate in ("thresholds", "counts", "frames", "candidate"):
        altered = deepcopy(report)
        if mutate == "thresholds":
            altered["design"]["thresholds"]["rotation_Fa"] = 1.e-8
        elif mutate == "counts":
            altered["design"]["pairs"] += 10
        elif mutate == "frames":
            altered["design"]["graph_sha256"].pop()
        else:
            row = next(c for c in altered["candidates"] if c["name"] == report["selected"])
            row["validation"]["complete"] = False
        with pytest.raises(ValueError, match="edited"):
            apply_rotation_precision(model, altered)


def test_replay_detects_semantic_change_on_equal_weights():
    from dataclasses import replace

    from enerzyme.certification import load_model
    from enerzyme.models.mp.rotation_precision import _identity

    model = load_model("spinconv", init_seed=105)
    old = _identity(model)
    model.embed.projection = replace(model.embed.projection, angular_smoothing=1.e-4)
    new = _identity(model)
    assert old["tensors_sha256"] == new["tensors_sha256"]
    assert old["options_sha256"] != new["options_sha256"]


def test_uniform_validation_keeps_all_pilot_and_identity_checks(monkeypatch):
    monkeypatch.setattr("enerzyme.models.mp.rotation_precision._latency",
                        lambda net, *args: [1. if net.spring.dtype == torch.float64 else 2.])
    model = Harmonic(fragile=True).eval()
    zero = dict(DATA, Ra=[[0., 0., 0.], [0., 0., 0.]])
    # The FP64 candidate clears a pilot made of zero inputs. A single
    # difficult holdout out of 128 triggers the exact identity check.
    _, report = compile_rotation_precision(
        model, [zero, zero], holdouts=[zero]*125+[DATA],
        frame_sampling="uniform", tolerance={"E": 1.e-4}, change_tolerance={"E": .001},
        max_probability=.25, repeats=1, seed=23,
    )
    original, fp64 = report["candidates"]
    assert report["status"] == "statistical_pass" and report["selected"] == "original"
    assert report["design"]["frame_sampling"] == "uniform"
    assert original["screen"]["frame_pairs"] == 2*report["design"]["screen_pairs"]
    assert original["validation"]["frame_pairs"] == report["design"]["pairs"]
    assert len(original["validation"]["pairs_per_frame"]) == 128
    assert fp64["screen"]["failures"] == 0
    assert not fp64["identity_drift"]["accepted"] and "validation" not in fp64
    apply_rotation_precision(model, json.loads(json.dumps(report, allow_nan=False)))


def test_deterministic_cli_restores_warn_only_after_failure_and_success(tmp_path, monkeypatch):
    from enerzyme.cli import main

    dataset = tmp_path / "data.json"
    dataset.write_text(json.dumps([DATA]))
    policy = tmp_path / "p.json"
    previous = (torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled())
    source = ["schnet", "--init-seed", "24", "--dataset", str(dataset)]
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
        monkeypatch.setattr(sys, "argv", [
            "enerzyme", "precision", *source, "--tolerance", "Fa=.001", "--holdout-frames", "0",
            "--deterministic", "--output", str(policy),
        ])
        with pytest.raises(SystemExit, match="2"):
            main()
        assert torch.is_deterministic_algorithms_warn_only_enabled() and not policy.exists()
        monkeypatch.setattr(sys, "argv", [
            "enerzyme", "precision", *source, "--tolerance", "Fa=.001", "--screen-pairs", "1",
            "--repeats", "1", "--max-probability", ".5", "--max-local", "0",
            "--deterministic", "--output", str(policy),
        ])
        assert main() == 0 and torch.is_deterministic_algorithms_warn_only_enabled()
        report = json.loads(policy.read_text())
        assert report["source"]["target"]["deterministic"] is True
        assert report["source"]["target"]["deterministic_warn_only"] is False
        check = ["enerzyme", "certify", *source, "--method", "sampled", "--pairs", "1",
                 "--precision-policy", str(policy)]
        monkeypatch.setattr(sys, "argv", check)
        with pytest.raises(SystemExit, match="2"):
            main()
        monkeypatch.setattr(sys, "argv", [*check, "--deterministic"])
        assert main() == 0 and torch.is_deterministic_algorithms_warn_only_enabled()
    finally:
        torch.use_deterministic_algorithms(previous[0], warn_only=previous[1])


def test_cli_context_restores_threads_and_determinism_together():
    from enerzyme._execution import execution

    threads = torch.get_num_threads()
    before = torch.are_deterministic_algorithms_enabled()
    with pytest.raises(RuntimeError, match="stop"):
        with execution(True, threads=2 if threads == 1 else 1):
            assert torch.are_deterministic_algorithms_enabled()
            assert not torch.is_deterministic_algorithms_warn_only_enabled()
            assert torch.get_num_threads() != threads
            raise RuntimeError("stop")
    assert torch.get_num_threads() == threads
    assert torch.are_deterministic_algorithms_enabled() == before


def test_replay_tolerates_torchscript_method_cache_only():
    from copy import deepcopy

    from enerzyme.models.mp.rotation_precision import _identity

    class ScriptSpring(Harmonic):
        def __init__(self):
            super().__init__()
            self.power = torch.jit.script(torch.nn.SiLU())

        def forward(self, data):
            x = data["Ra"]
            energy = self.spring * self.power(x.square().sum())
            return dict(E=energy[None], Fa=-torch.autograd.grad(energy, x)[0])

    spring = ScriptSpring().eval()
    clone = deepcopy(spring)
    first = _identity(clone)
    clone.power(torch.ones(1))
    assert _identity(clone) == first
    _, policy = compile_rotation_precision(spring, DATA, **OPTIONS)
    assert policy["status"] == "statistical_pass"
    apply_rotation_precision(ScriptSpring().eval(), json.loads(json.dumps(policy)))
    clone.power.forward = torch.nn.Identity().forward
    with pytest.raises(ValueError, match="overridden"):
        _identity(clone)
