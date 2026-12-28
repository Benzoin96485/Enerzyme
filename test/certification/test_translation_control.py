"""Global shifts on a fixed input and translation signals at execution precision."""

from copy import deepcopy
import json
from pathlib import Path
import sys

import pytest
import torch

from enerzyme import assess
from enerzyme.cli import main
from enerzyme.diagnostics import compare_assessments
from enerzyme.diagnostics.assessment import _summary


FIRST = Path(__file__).resolve().parents[2] / "example/compiler/first_network.yaml"
EXACT = {"Za": [8, 1, 1], "Ra": [[0., 0., 0.], [1., .125, 0.], [-.25, 1., .125]]}


def test_translation_witness_and_comparison(tmp_path, monkeypatch, capsys):
    inputs = dict(dataset=EXACT, dtype=torch.float32, init_seed=17, limits={"translation_Fa": 1.e-4})
    original = assess(FIRST, **inputs)
    shifted = assess(FIRST, **inputs, translation=[40, 40, 40])
    assert original["sample"]["translation"] == [.25, -.5, .75]
    assert shifted["sample"]["translation"] == [40., 40., 40.]
    assert "Translation [40.0, 40.0, 40.0]" in _summary(shifted)
    for report in (original, shifted):
        evidence = report["sample"]["control_maxima"]["translation"]["Fa"]
        assert evidence["relative_input_max"] == 0.
        assert evidence["value"] == report["metrics"]["translation_Fa"]
    assert original["sample"]["graphs_sha256"] == shifted["sample"]["graphs_sha256"]
    with pytest.raises(ValueError, match="same translation"):
        compare_assessments(original, shifted)
    stale = deepcopy(shifted)
    del stale["sample"]["translation"]
    with pytest.raises(ValueError, match="Missing translation"):
        compare_assessments(stale, original)
    for invalid in (None, True, -1, 10**500, float("inf")):
        broken = deepcopy(original)
        broken["sample"]["control_maxima"]["translation"]["Fa"]["relative_input_max"] = invalid
        with pytest.raises(ValueError, match="translation input"):
            compare_assessments(broken, broken)
    legacy = deepcopy(original)
    del legacy["sample"]["translation"]
    for row in legacy["sample"]["control_maxima"]["translation"].values():
        del row["relative_input_max"]
    compare_assessments(legacy, original)

    frame = tmp_path / "water.json"
    frame.write_text(json.dumps(EXACT))
    monkeypatch.setattr(sys, "argv", ["enerzyme", "assess", str(FIRST), "--json", "--init-seed", "17",
                                      "--dataset", str(frame), "--dtype", "float32", "--translation", "40", "40", "40",
                                      "--limit", "translation_Fa=1e-4"])
    assert main() in (0, None)
    cli = json.loads(capsys.readouterr().out)
    assert cli["sample"]["translation"] == shifted["sample"]["translation"]
    assert cli["sample"]["control_maxima"]["translation"] == shifted["sample"]["control_maxima"]["translation"]


def test_translation_exposes_rounded_geometry_and_refuses_lost_shift():
    x = dict(EXACT, Ra=[[0., 0., 0.], [.96, 0., 0.], [-.24, .93, 0.]])
    data = dict(dataset=x, init_seed=17, dtype=torch.float32, limits={"translation_Fa": 1.})
    sample = assess(FIRST, **data, translation=(40, 40, 40), compare_fp64=True)["sample"]
    before = torch.tensor(x["Ra"], dtype=torch.double)
    a, b = before.float().double(), (before+40).float().double()
    expected = ((a-a[:1]) - (b-b[:1])).abs().max()
    assert sample["control_maxima"]["translation"]["Fa"]["relative_input_max"] == float(expected) > 0

    unresolved = assess(FIRST, **data, translation=(1.e-90, 0., 0.))
    assert unresolved["status"] == "review"
    assert "unresolved_translation" in unresolved["review"]
    assert "translation_Fa" in unresolved["missing"]
    assert "No representable change" in _summary(unresolved)
    with pytest.raises(ValueError, match="Unresolved translation"):
        compare_assessments(unresolved, unresolved)


@pytest.mark.parametrize("shift", [0, [], [1., 0.], [1., 2., 3., 4.], [0, 0, 0], [True, 0, 1],
                                   [10**500, 0, 0], ["1", 0, 0], [0., 0., float("inf")], [float("nan"), 1., 1.]])
def test_invalid_translation(shift):
    with pytest.raises(ValueError, match="translation"):
        assess(FIRST, dataset=EXACT, translation=shift)
    with pytest.raises(ValueError, match="dataset"):
        assess(FIRST, translation=[1, 0, 0])
