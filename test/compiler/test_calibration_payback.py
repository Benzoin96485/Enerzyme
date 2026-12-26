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
    ticks = iter([0., 0., .001, .002, .012, .025])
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
    assert report["calibration_seconds"] == .025
    assert len(report["execution_tensors_sha256"]) == 64
    assert test["with_choices"] == 2 and test["faster_batches"] == 1
    total = test["calibration_payback"]
    assert report["precision"]["schnet"]["search_seconds"] == .001
    measured = FusionPolicy(report, expected_calls=5)
    del report["fusion_search_seconds"]
    del report["precision"]["schnet"]["search_seconds"]
    payback = test.pop("search_payback")
    assert FusionPolicy(report, expected_calls=5).records == measured.records
    if reordered_test:
        assert not report["frame_checks"]["exact_graph_matches"]
        assert payback == {"reason": "test inputs repeated across splits"}
        assert total == payback
    else:
        # Ten milliseconds of search, two saved per call. Five calls only tie.
        assert payback == dict(mean_saving_ms=2., break_even_calls=6, speedup_at_expected_calls=1.)
        assert total["break_even_calls"] == 13
        assert total["speedup_at_expected_calls"] == pytest.approx(15 / 18)
        assert total["net_seconds_at_expected_calls"] == pytest.approx(-.015)


def test_no_payback_from_unverified_fallback_or_slower_batches():
    for status, active in (("fail", 1), ("pass", 0), ("pass", 1)):
        test = dict(status=status, active=active, trials={0: dict(plain_ms=1., auto_ms=2.)})
        result = calibration._search_payback(test, .01, False)
        assert result["reason"] and "break_even_calls" not in result


def test_budget_is_opt_in_and_does_not_omit_reference_control(tmp_path):
    out = tmp_path / "profile.json"
    options = ["--only", "schnet", "--out", str(out), "--atoms", "8", "--expected-calls", "10",
               "--block-backend", "recipe", "--algebra", "--repeats", "3"]
    for bad in ("-1", "0", "1.1", "inf", "nan"):
        with pytest.raises(SystemExit):
            calibration.main([*options, "--search-fraction", bad])
    assert not out.exists()
    calibration.main([*options, "--search-fraction", ".01"])
    report = json.loads(out.read_text())
    assert report["reference_controls"]["verified"]
    assert report["search_fraction"] == .01 and report["search_budget"]["calls"] == .1
    assert report["search_budget"]["plain_ms"] > 0
    assert report["search_budget"]["skipped"] == len(report["skipped"]) > 0
    assert all(r["reason"] == "search budget" for r in report["skipped"])
    assert not report["records"] and not FusionPolicy(report).records


def test_pruning_is_conservative_even_for_short_confirmation_samples():
    from math import comb

    from enerzyme.models.mp.calibration import _confirmation_pairs, _eliminated
    from enerzyme.models.mp.fusion_cost import MAX_ADJUSTED_TAIL

    for repeats in range(3, 17):
        for graphs in (1, 2, 4, 6, 8, 128):
            confirm = _confirmation_pairs(repeats, graphs)
            total = repeats + confirm
            assert confirm >= repeats and graphs / 2**total <= MAX_ADJUSTED_TAIL
            for lost in range(repeats + 1):
                # All remaining comparisons, including confirmation, are wins.
                wins = total - lost
                best = graphs * sum(comb(total, i) for i in range(wins, total + 1)) / 2**total
                possible = 2 * lost < repeats and best <= MAX_ADJUSTED_TAIL
                assert _eliminated(lost, repeats, graphs) is not possible
    assert _confirmation_pairs(3, 8) == 5
    assert _eliminated(3, 8, 6) and not _eliminated(3, 8, 4)
