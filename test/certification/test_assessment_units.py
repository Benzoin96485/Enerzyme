"""A change of reporting units cannot count as a gain for the same fitted model."""

from pathlib import Path

import pytest
import torch

from enerzyme import assess
from enerzyme.certification import load_model
from enerzyme.diagnostics import compare_assessments
from enerzyme.diagnostics.assessment import _summary


EXAMPLES = Path(__file__).resolve().parents[2] / "example/compiler"
MODEL = EXAMPLES / "exchange_windowed.yaml"
WATER = dict(Za=[8, 1, 1], Ra=[[0., 0., 0.], [.7, .6, 0.], [-.8, .3, .1]], Fa=[[0.] * 3] * 3)


def test_checkpoint_units_are_visible_and_cannot_flip_a_paired_verdict(tmp_path):
    path = tmp_path / "fit.pt"
    state = load_model(MODEL, init_seed=7).state_dict()
    torch.save(dict(model=state, std=3., mean=12.), path)
    opts = dict(checkpoint=path, dataset=dict(WATER, E=0.))
    raw = assess(MODEL, **opts)
    text = _summary(raw)
    assert "energy_scale=1" in text and "--energy-scale std" in text and "--energy-shift mean" in text
    opts["limits"] = {"force_mae": 2 * raw["metrics"]["force_mae"]}
    raw = assess(MODEL, **opts)
    full = assess(MODEL, energy_scale="std", energy_shift="mean", **opts)
    assert raw["status"] == "pass" and full["status"] == "fail"
    text = _summary(full)
    assert "energy_scale=3" in text and "energy_shift=12" in text and "Unused" not in text
    partial = assess(MODEL, energy_scale="std", **opts)
    assert "--energy-shift mean" in _summary(partial) and "--energy-scale std" not in _summary(partial)
    legacy = dict(raw, model={k: v for k, v in raw["model"].items() if k not in ("program_sha256", "options_sha256")})
    for other in (raw, partial, legacy):
        with pytest.raises(ValueError, match="energy-scale"):
            compare_assessments(full, other)
    explicit = assess(MODEL, energy_scale=3., energy_shift=12., **opts)
    assert compare_assessments(full, explicit)["candidate_minus_baseline"]["force_mae"] == pytest.approx(0.)
    # Exporting just the weights drops the statistics but preserves the predictor.
    torch.save(state, path)
    bare = assess(MODEL, **opts)
    assert "normalization" not in bare["model"] and bare["status"] == "pass"
    assert compare_assessments(raw, bare)["candidate_minus_baseline"]["force_mae"] == 0.
    with pytest.raises(ValueError, match="energy-scale"):
        compare_assessments(full, bare)


def test_distinct_definitions_and_fits_can_use_their_own_conversion(tmp_path):
    path = tmp_path / "fit.pt"
    state = load_model(MODEL, init_seed=7).state_dict()
    torch.save(dict(model=state, std=3., mean=12.), path)
    opts = dict(checkpoint=path, dataset=WATER)
    raw = assess(MODEL, **opts)
    assert "--energy-shift" not in _summary(raw)  # No energy labels.
    shifted = assess(MODEL, energy_shift="mean", **opts)
    assert compare_assessments(raw, shifted)["candidate_minus_baseline"]["force_mae"] == 0.
    changed = assess(EXAMPLES / "exchange_unwindowed.yaml", energy_scale="std", **opts)
    assert raw["model"]["tensors_sha256"] == changed["model"]["tensors_sha256"]
    assert "force_mae" in compare_assessments(raw, changed)["candidate_minus_baseline"]
    torch.save(dict(model=load_model(MODEL, init_seed=8).state_dict(), std=2.), path)
    fitted = assess(MODEL, energy_scale="std", **opts)
    assert "force_mae" in compare_assessments(raw, fitted)["candidate_minus_baseline"]
