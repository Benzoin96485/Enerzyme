"""Search wall time is evidence for the user, never a dispatch input."""
import json

import pytest

from enerzyme.diagnostics import calibration
from enerzyme.models.mp.fusion_cost import FusionPolicy


@pytest.mark.parametrize("reordered_test", [False, True])
def test_search_payback_includes_fallback_and_excludes_holdout(tmp_path, monkeypatch, reordered_test):
    src, out = tmp_path / "molecules.json", tmp_path / "profile.json"
    frames = [dict(Za=[1, 8, 1], Ra=[[.83+i*.04, .3, .12], [.1, .3, .15], [-.17, .7, .9]]) for i in range(4)]
    if reordered_test:
        frames[2] = dict(frames[0], idx_i=[2, 2, 1, 1, 0, 0], idx_j=[1, 0, 2, 0, 2, 1])
    src.write_text(json.dumps(frames))
    ticks = iter([0., .001, .002, .012])
    monkeypatch.setattr(calibration, "perf_counter", lambda: next(ticks))
    steps = iter([(1, 100, False), (10, 5, True), (20, 21, False)])

    def replay(*args, **kwargs):
        plain, auto, active = next(steps)
        return dict(plain_ms=plain, auto_ms=auto, verified=True,
                    choices=[dict(rule="radial_projection", selected=active)])

    monkeypatch.setattr(calibration, "_replay", replay)
    assert calibration.main(["--only", "schnet", "--dataset", str(src), "--out", str(out),
                             "--holdout", "1", "--test-frames", "2", "3", "--repeats", "3",
                             "--auto-precision", "--expected-calls", "5"]) == 0
    report = json.loads(out.read_text())
    test = report["independent_test"]
    assert test["active"] == 1 and test["median_speedup"] == (2 + 20/21)/2
    assert report["fusion_search_seconds"] == .01
    assert report["precision"]["schnet"]["search_seconds"] == .001
    measured = FusionPolicy(report, expected_calls=5)
    del report["fusion_search_seconds"]
    del report["precision"]["schnet"]["search_seconds"]
    payback = test.pop("search_payback")
    assert FusionPolicy(report, expected_calls=5).records == measured.records
    if reordered_test:
        assert not report["frame_checks"]["exact_graph_matches"]
        assert payback == {"reason": "test inputs repeated across splits"}
    else:
        # Ten milliseconds of search, two saved per call. Five calls only tie.
        assert payback == dict(mean_saving_ms=2., break_even_calls=6, speedup_at_expected_calls=1.)


def test_no_payback_from_unverified_fallback_or_slower_batches():
    for status, active in (("fail", 1), ("pass", 0), ("pass", 1)):
        test = dict(status=status, active=active, trials={0: dict(plain_ms=1., auto_ms=2.)})
        result = calibration._search_payback(test, .01, False)
        assert result["reason"] and "break_even_calls" not in result
