"""A finite derivative does not guarantee that the objective is representable."""

import json
from pathlib import Path

import pytest
import torch

from enerzyme import assess
from enerzyme.certification import load_model, molecular_graph
from enerzyme.models.mp import calibration


EXAMPLE = Path(__file__).resolve().parents[2] / "example/compiler/first_network.yaml"
WATER = dict(Za=[8, 1, 1], Ra=[[0., 0., 0.], [.7, .6, 0.], [-.8, .3, .1]])


def fp32_graph():
    graph = molecular_graph(WATER)
    return dict(graph, Ra=graph["Ra"].float().requires_grad_(), offsets=graph["offsets"].float())


def test_overflowed_objective_fails_despite_finite_predictions_and_gradients():
    model = load_model(EXAMPLE, init_seed=7, dtype=torch.float32).train()
    out = model(fp32_graph())
    loss = (out["E"] - 1.e20).square().mean()
    loss.backward()
    assert loss.isinf() and out["E"].isfinite().all() and out["Fa"].isfinite().all()
    gradients = [p.grad for p in model.parameters() if p.grad is not None]
    assert gradients and all(g.isfinite().all() for g in gradients)
    opts = dict(dataset=dict(WATER, E=1.e20), mode="train", loss_weights={"E": 1.}, repeats=1)
    report = assess(EXAMPLE, init_seed=7, dtype=torch.float32, **opts)
    assert report["status"] == "fail" and report["invalid"] == ["training_gradients"]
    failure = report["sample"]["training_gradients"]["failure"]
    assert failure["kind"] == "loss" and failure["value"] == "inf" and failure["repetition"] == 0
    assert "timing" not in report["sample"] and "repeat_dL" not in report["metrics"]
    json.dumps(report, allow_nan=False)
    wide = assess(EXAMPLE, init_seed=7, dtype=torch.float64, **opts)
    assert wide["status"] == "pass" and wide["metrics"]["median_ms"] > 0


def test_fusion_and_precision_calibration_refuse_overflowed_training_loss():
    from enerzyme.models.mp.precision import compile_precision

    net = load_model("schnet", init_seed=7, dtype=torch.float32).train()
    graph = dict(fp32_graph(), E=torch.tensor([1.e20]))
    weights = {"E": 1.}
    report = calibration.calibrate_layers(net, graph, repeats=3, loss_weights=weights)
    assert not report["records"] and not report["reference_repeat_verified"]
    assert report["reference_repeat_errors"]["reason"] == "training loss is nonfinite"
    _, precision = compile_precision(net, graph, loss_weights=weights, max_variants=1, search_core=False)
    assert not precision["verified"] and precision["reference"]["verified"]
    assert precision["candidates"][0]["accuracy"]["errors"]["reason"] == "training loss is nonfinite"


def _overflow_once(monkeypatch, step):
    original = calibration._force_step
    calls = 0

    def overflow(*args, **kwargs):
        nonlocal calls
        out = original(*args, **kwargs)
        calls += 1
        if calls == step:
            out["_training_loss"].fill_(float("inf"))
        return out

    monkeypatch.setattr(calibration, "_force_step", overflow)


@pytest.mark.parametrize("repetition", [0, 3])
def test_one_bad_loss_in_warmup_or_timing_invalidates_cost(monkeypatch, repetition):
    _overflow_once(monkeypatch, 3 + repetition)  # Two controls precede benchmark warmup.
    report = assess(EXAMPLE, dataset=WATER, mode="train", repeats=2)
    assert report["status"] == "fail" and "timing" not in report["sample"]
    failure = report["sample"]["training_gradients"]["failure"]
    assert failure["kind"] == "loss" and failure["phase"] == "timing" and failure["repetition"] == repetition


def test_setup_only_overflow_blocks_selection_and_held_out_replay(monkeypatch):
    from enerzyme.diagnostics.calibration import _replay
    from enerzyme.models.mp.fusion_cost import FusionPolicy

    net = load_model("schnet", init_seed=7, dtype=torch.float32).train()
    with monkeypatch.context() as patch:
        _overflow_once(patch, 7)  # Three prior steps per arm. Only the next setup step fails.
        report = calibration.calibrate_layers(net, fp32_graph(), repeats=3)
    assert report["reference_repeat_verified"] and not report["records"]
    assert report["skipped"][0]["failure"]["phase"] == "warmup"
    _overflow_once(monkeypatch, 7)
    replay = _replay(net, fp32_graph(), FusionPolicy(), repeats=3)
    assert not replay["verified"] and replay["failures"]["candidate_warmup"]["step"] == 0
