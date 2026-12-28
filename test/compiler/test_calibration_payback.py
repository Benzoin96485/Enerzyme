"""Search wall time is evidence for the user, never a dispatch input."""
import json

import pytest
import torch

from enerzyme.diagnostics import calibration
from enerzyme.models.mp.fusion_cost import FusionPolicy


@pytest.mark.parametrize("drift", [False, True])
def test_independent_replay_compares_the_configuration_users_run(monkeypatch, drift):
    from enerzyme.diagnostics.harness import build, make_batch, random_molecules
    from enerzyme.models.mp.fusion import compile_layers

    model = compile_layers(build("schnet").double())
    configured = model.layer_plan
    data = make_batch(random_molecules(3, [5]), torch.double)
    sequence = []

    def step(net, *, check=True):
        if check:
            arm = "configured" if net.layer_plan is configured else "auto" if net.layer_plan is not None else "plain"
            sequence.append(arm)
            error = .01 if drift and arm == "configured" else 0.
            return {"plain": 10., "auto": 6., "configured": 5.}[arm], 0, (
                {"E": data["Ra"].sum(), "Fa": data["Ra"]}, {"weight": torch.tensor(error)})

    monkeypatch.setattr(calibration, "_step_timer", lambda *a, **kw: step)
    policy = FusionPolicy()
    trial = calibration._replay(model, data, policy, 6, configured_plan=configured)
    order = ["plain", "configured", "auto"]
    assert sequence[:3] == order
    assert all(len(set(sequence[i:i+3])) == 3 for i in range(0, 18, 3))
    assert all(sequence[i::3].count(arm) == 2 for arm in order for i in range(3))
    assert all(a != b for a, b in zip(sequence, sequence[1:]))
    assert model.layer_plan.policy is policy
    assert trial["samples"] == [
        {"arm": arm, "round": j // 3, "ms": {"plain": 10., "configured": 5., "auto": 6.}[arm]}
        for j, arm in enumerate(sequence)
    ]
    assert trial["errors_vs_configured"]["gradients_elementwise"] == pytest.approx(.01 / 1.01 if drift else 0.)
    assert trial["configured_ms"] < trial["auto_ms"] < trial["plain_ms"]
    assert trial["verified"] is not drift
    if drift:
        assert trial["failures"]["vs_configured"]["errors"]["gradients_elementwise"] == pytest.approx(.01 / 1.01)
    else:
        test = dict(active=1, status="pass", trials={0: trial}, baseline="configured")
        assert calibration._search_payback(test, .01, False) == dict(reason="no mean saving", mean_saving_ms=-1.)


def test_independent_test_preserves_the_plan_before_holdout(monkeypatch, tmp_path):
    src, out = tmp_path / "three.json", tmp_path / "profile.json"
    src.write_text(json.dumps([dict(Za=[1, 8, 1], Ra=[[.83+i*.04, .3, .12], [.1, .3, .15], [-.17, .7, .9]])
                               for i in range(3)]))
    replay = calibration._replay
    plans = []

    def observe(model, *args, **kwargs):
        plans.append(kwargs.get("configured_plan", ...))
        return replay(model, *args, **kwargs)

    monkeypatch.setattr(calibration, "_replay", observe)
    assert calibration.main(["--only", "schnet", "--block-backend", "recipe", "--dataset", str(src),
                             "--out", str(out), "--repeats", "3", "--holdout", "1", "--test-frames", "2"]) == 0
    test = json.loads(out.read_text())["independent_test"]
    assert plans == [..., None]
    assert test["baseline"] == "configured"
    trial = test["trials"]["2"]
    assert trial["configured_ms"] > 0 and trial["configured_peak_mib"] is None
    assert trial["errors_vs_configured"]["outputs_elementwise"] >= 0.
    assert len(trial["samples"]) == 9
    assert test["median_speedup"] == trial["configured_ms"] / trial["auto_ms"]


def test_recipe_fallback_keeps_static_blocks_and_respects_the_current_budget(tmp_path, monkeypatch):
    from enerzyme.diagnostics.harness import build, make_batch, random_molecules
    from enerzyme.models.mp.fusion import LayerPlan, compile_layers
    from enerzyme.models.mp.fusion_cost import trace_fusions
    from enerzyme.models.presets import default_params

    params, layers = default_params("physnet")
    cfg = dict(architecture="physnet", layers=layers,
               build_params=dict(params, block_backend="recipe", fuse_layers=True))
    path, profile = tmp_path / "static.yaml", tmp_path / "profile.json"
    path.write_text(json.dumps(dict(Modelhub=dict(internal_FFs=dict(FF01=cfg)))))
    # Fit without test frames, then replay at a tight budget on a different input.
    calibration.main(["--config", str(path), "--mode", "frozen", "--repeats", "3",
                      "--workspace-mib", "1", "--algebra", "--max-variants", "1",
                      "--out", str(profile)])
    report = json.loads(profile.read_text())
    assert report["keep_recipe"] is True and report["static_layer_control"]
    assert report["keep_projections"] is True
    for row in [*report["records"], *report["skipped"]]:
        assert row["workload"]["keep_recipe"] is True
        assert row["workload"]["keep_projections"] is True
    with pytest.raises(ValueError, match="fallback differs from the measured workload"):
        FusionPolicy(dict(report, keep_recipe=False, keep_projections=False))
    with pytest.raises(ValueError, match="fallback differs from the measured workload"):
        FusionPolicy(dict(report, keep_projections=False))
    with pytest.raises(ValueError, match="keep_projections"):
        FusionPolicy(dict(report, keep_recipe=False))
    with pytest.raises(ValueError, match="fallback differs from the independent test"):
        FusionPolicy(dict(report, independent_test={"status": "pass", "settings": {}}))
    with pytest.raises(ValueError, match="keep_recipe must be boolean"):
        FusionPolicy(dict(report, keep_recipe=1))
    model = build("physnet", layers, cfg["build_params"]).double().eval().requires_grad_(False)
    data = make_batch(random_molecules(3, [6]), torch.double)
    prepared = []
    original = LayerPlan.prepare

    def observe(plan, net, context, **kwargs):
        original(plan, net, context, **kwargs)
        prepared.append([k for k in context.cache if isinstance(k, tuple) and k[0] == "recipe_execution"])

    monkeypatch.setattr(LayerPlan, "prepare", observe)
    retained = FusionPolicy(profile, workspace_bytes=1)
    assert retained.replay_settings()["keep_recipe"]
    with trace_fusions() as events:
        compile_layers(model, policy=retained)({**data, "Ra": data["Ra"].detach().requires_grad_()})
    assert events and not any(event["selected"] for event in events)
    assert not prepared[-1]
    # A historical profile must still execute its own unselected reference.
    legacy = FusionPolicy(algebra=True, max_variants=1, workspace_bytes=1)
    del legacy.keep_recipe  # Instance state from a serialized pre-flag plan.
    del legacy.keep_projections
    with trace_fusions() as controls:
        compile_layers(model, policy=legacy)({**data, "Ra": data["Ra"].detach().requires_grad_()})
    assert prepared[-1]
    assert all("keep_recipe" in e["workload"] for e in events)
    assert all("keep_recipe" not in e["workload"] for e in controls)


@pytest.mark.parametrize("name", ["schnet", "et"])
def test_static_radial_fallback_matches_configured_forces_and_training_gradients(name, monkeypatch):
    from enerzyme.diagnostics.harness import build, make_batch, random_molecules
    from enerzyme.models.mp import fusion
    from enerzyme.models.mp.calibration import _step_timer, _trial_plan, _unselected
    from enerzyme.models.mp.fusion_cost import trace_fusions
    from enerzyme.models.presets import default_params

    params, layers = default_params(name)
    model = build(name, layers, dict(params, block_backend="recipe")).float().train()
    step = _step_timer(make_batch(random_molecules(17, [6]), torch.float32), False)
    grouped = []
    original = fusion.project_radial_group

    def observe(x, weights, *, biases=None, **kwargs):
        outputs = original(x, weights, biases=biases, **kwargs)
        if outputs is not None:
            packed = sum(t.numel() for t in (*weights, *(biases or ())))
            grouped.append((packed + sum(t.numel() for t in outputs)) * x.element_size())
        return outputs

    monkeypatch.setattr(fusion, "project_radial_group", observe)
    reference = step(fusion.compile_layers(model))[2]
    budget, = grouped
    assert reference[1]  # Exercise the complete force loss.
    grouped.clear()
    for delta in (-1, 0):
        policy = FusionPolicy(algebra=True, workspace_bytes=budget + delta, max_variants=3)
        _trial_plan(model, policy, keep_recipe=True)
        assert policy.keep_projections
        with trace_fusions() as events:
            outputs = step(model)[2]
        assert events and not any(e["selected"] for e in events)
        control = step(_unselected(model, policy))[2]
        torch.testing.assert_close(control, outputs, atol=0, rtol=0)
        assert grouped == ([] if delta else [budget] * 2)
        grouped.clear()
    torch.testing.assert_close(reference, outputs, atol=0, rtol=0)

    # Hooks registered after loading and the FP32 sensitivity switch
    # still disable the static projection. Old profiles retain no group.
    calls = []
    first = model.get_submodule(model.layer_plan.projections[0][0])
    with first.register_forward_hook(lambda *unused: calls.append(True)):
        step(model)
    assert calls and not grouped
    model._calibrate_fp32_projections = True
    step(model)
    model._calibrate_fp32_projections = False
    legacy = FusionPolicy(dict(format=1, records=[], keep_recipe=True, algebra=True))
    step(fusion.compile_layers(model, policy=legacy))
    assert not grouped


@pytest.mark.parametrize("setting", [True, {"profile": "absent.json"}])
def test_independent_yaml_control_keeps_static_layers_and_ignores_old_profiles(tmp_path, setting, capsys):
    from enerzyme.models.presets import default_params

    src, config, out = (tmp_path / name for name in ("three.json", "model.yaml", "profile.json"))
    src.write_text(json.dumps([dict(Za=[1, 8, 1], Ra=[[.83+i*.04, .3, .12], [.1, .3, .15], [-.17, .7, .9]])
                               for i in range(3)]))
    params, layers = default_params("schnet")
    entry = dict(architecture="schnet", layers=layers, build_params=dict(params, fuse_layers=setting))
    config.write_text(json.dumps(dict(Modelhub=dict(internal_FFs=dict(FF01=entry)))))
    assert calibration.main(["--config", str(config), "--dataset", str(src), "--auto-precision",
                             "--out", str(out), "--repeats", "3", "--holdout", "1", "--test-frames", "2"]) == 0
    report = json.loads(out.read_text())
    expected = "configured" if setting is True else "plain"
    assert report["independent_test"]["baseline"] == expected
    assert report.get("static_layer_control", False) is (setting is True)
    assert report.get("prior_policy_ignored", False) is (setting is not True)
    assert ("baseline excludes the existing fuse_layers mapping" in capsys.readouterr().out) is (setting is not True)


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
    assert test["added_operations"] == []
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


def test_added_operation_uses_confirmed_endpoints_without_reselecting_on_test_times():
    def choice(large):
        return dict(rule="recipe_contractions", graph_id="large" if large else "small", selected=large,
                    source_edges=[10, 20], reason="between measured edge counts" if large else "another variant saves more")

    def record(edges, large):
        workload = dict(rule="recipe_contractions", graph_id=choice(large)["graph_id"], shape=[edges, 8],
                        operations=["A", "B"] if large else ["A"], sites=["a:A", "b:B"] if large else ["a:A"])
        return dict(workload=workload, verified=True, target="cpu", edge_kernel=True,
                    workspace_bytes=edges * (1 + large), candidate_ms=[2, 1, 99] if large else [3, 4, 3],
                    confirmation=dict(candidate_ms=[1 if large else 2] * 3))

    rows = [record(n, large) for n in (10, 20) for large in (True, False)]
    trial = dict(verified=True, choices=[choice(True), choice(False)])
    tests = {12: dict(trial, auto_ms=100.), "y": dict(trial, auto_ms=.1), "z": dict(trial, verified=False)}
    compare = calibration._added_operations
    original = json.dumps([rows, tests])
    pair, = compare(rows, tests)
    assert (pair["operation"], pair["wins"], pair["trials"]) == ("B", 4, ["12", "y"])
    assert pair["rounds"][0] == dict(edges=10, phase="fit", extra_workspace_bytes=10, selected_ms=2, smaller_ms=3)
    assert json.dumps([rows, tests]) == original
    rows[-1]["confirmation"]["candidate_ms"] = [1, 1, 1]
    assert compare(rows, tests)[0]["wins"] == 3  # a tie is inconclusive
    assert not compare(rows[:-1], tests) and not compare(rows + rows[-1:], tests)
    for change in (dict(verified=False), dict(workspace_bytes=40), dict(edge_kernel=False),
                   dict(confirmation=None), dict(target="other"), dict(workload=dict(rows[-1]["workload"], sites=["c:A"]))):
        assert not compare([*rows[:-1], dict(rows[-1], **change)], tests)
    for change in (dict(reason="no consistent saving"), dict(source_edges=[10]), dict(source_edges=[10, 21]),
                   dict(node_local=True), dict(source_triplets=[20, 40])):
        trial["choices"][1] = dict(choice(False), **change)
        assert not compare(rows, tests)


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
