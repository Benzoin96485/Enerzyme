"""Exercise the installed diagnostics on named presets, real files and live models."""

import json
from pathlib import Path
import sys

import pytest
import torch

from enerzyme import certify
from enerzyme.certification import load_model
from enerzyme.diagnostics import benchmark, benchmark_pair


def _run(monkeypatch, *argv):
    from enerzyme.cli import main

    monkeypatch.setattr(sys, "argv", ["enerzyme", *map(str, argv)])
    return main()


def _data():
    return dict(Za=[1, 8, 1], Ra=[[.83, .3, .12], [.1, .3, .15], [-.17, .7, .9]])


@pytest.mark.parametrize("device", ["cpu", pytest.param(
    "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
)])
def test_benchmark_pair_alternates_and_measures_output_and_gradient(device):
    calls = []
    x = torch.randn(4, device=device, requires_grad=True)

    def run(label):
        calls.append(label)
        y = x.square() if label == "A" else x * x
        return y, torch.autograd.grad(y.sum(), x)[0]

    row = benchmark_pair(lambda: run("A"), lambda: run("B"), x, 2)
    assert "".join(calls) == "ABAB" + 2 * "ABBA"
    assert row["speedup"] == row["reference_ms"] / row["candidate_ms"] > 0
    assert row["max_abs_delta"] == 0
    assert x.grad is None
    if x.is_cuda:
        assert min(row["incremental_peak_bytes"]) > 0
    else:
        assert "incremental_peak_bytes" not in row


def test_benchmark_pair_snapshots_reused_storage_and_rejects_invalid_data():
    x = torch.zeros(1)
    with pytest.raises(AssertionError):
        benchmark_pair(lambda: x.zero_(), lambda: x.fill_(1), x)
    with pytest.raises(ValueError, match="Non-finite"):
        benchmark_pair(lambda: x.fill_(torch.inf), lambda: x, x)
    with pytest.raises(ValueError, match="tensors"):
        benchmark_pair(lambda: (), lambda: (), x)
    with pytest.raises(ValueError, match="timing cycle"):
        benchmark_pair(lambda: x, lambda: x, x, 0)
    row = benchmark_pair(lambda: x[:0], lambda: x[:0], x, 1)
    assert row["max_abs_delta"] == 0


def test_probe_fields_cannot_leak_across_the_preset_audit():
    from types import SimpleNamespace

    from enerzyme.diagnostics.harness import role_probe_inputs

    data = dict(Za=torch.tensor([1, 8, 8]))
    first = role_probe_inputs(SimpleNamespace(_input_fields=("cluster_ids",)), data)
    first["cluster_ids"] = [0, 0, 1]
    next_input = role_probe_inputs(SimpleNamespace(_input_fields=("hoh_o_mask",)), data)
    assert next_input["hoh_o_mask"].tolist() == [False, True, False]
    assert "cluster_ids" not in next_input
    assert set(data) == {"Za"}


def test_cli_orbits_evaluates_both_backends_and_the_selected_shard(monkeypatch, capsys):
    args = ["audit", "orbits", "painn", "schnet", "--rotations", "2", "--shard", "1", "2"]
    assert _run(monkeypatch, *args, "--activation", "0", "--deterministic") == 0
    row = json.loads(capsys.readouterr().out)
    assert row["model"] == "schnet" and row["rotations"] == 2 and row["changed"] == []
    for backend in ("native", "recipe"):
        assert not row[backend]["random"]
        for change in ("rotation", "permutation", "inversion"):
            assert row[backend][change + "_Fa"] < 1e-10
    assert row["transfer_E"] < 1e-10 and row["transfer_Fa"] < 1e-10
    for bad in (("--activation", "nan"), ("--core-params", "[]"), ("--quadrature-order", "9"),
                ("--preserve-fp64",), ("--compare-tables", "--quadrature-order", "0"),
                ("--compare-tables", "--dtype", "float32"),
                ("--promote-from-fp32", "--dtype", "float32")):
        with pytest.raises(SystemExit, match="2"):
            _run(monkeypatch, *args, *bad)


def test_orbit_precision_control_preserves_activated_model_parameters(monkeypatch, capsys):
    args = ["audit", "orbits", "efa", "--rotations", "1", "--atoms", "3", "--deterministic"]

    def record(*options):
        assert _run(monkeypatch, *args, *options) == 0
        return json.loads(capsys.readouterr().out)

    low = record("--dtype", "float32")
    promoted = record("--promote-from-fp32")
    independent = record("--dtype", "float64")
    assert low["changed"] and low["changed"] == promoted["changed"] == independent["changed"]
    assert promoted["dtype"] == "torch.float64" and promoted["source_dtype"] == "torch.float32"
    for backend in ("native", "recipe"):
        assert promoted[backend]["source_sha256"] == low[backend]["source_sha256"]
        assert promoted[backend]["promoted_sha256"] != independent[backend]["source_sha256"]
        assert abs(promoted[backend]["Fa"] - low[backend]["Fa"]) < 5.e-5*(1 + low[backend]["Fa"])


@pytest.mark.parametrize("name", ["schnet", "grace", "equiformer_v2"])
def test_orbit_table_control_reuses_each_pose_and_records_prediction_change(name, monkeypatch, capsys):
    args = ["audit", "orbits", name, "--promote-from-fp32", "--rotations", "2", "--deterministic"]
    assert _run(monkeypatch, *args) == 0
    baseline = json.loads(capsys.readouterr().out)
    args.append("--compare-tables")
    if name == "equiformer_v2":
        args.extend(["--quadrature-order", "17", "--preserve-fp64"])
    assert _run(monkeypatch, *args) == 0
    row = json.loads(capsys.readouterr().out)
    comparison = row.pop("tables")
    assert row == baseline
    assert comparison["transfer_Fa"] < 1.e-10
    for key in ("native", "recipe"):
        after = comparison[key]
        assert not after["random"]
        if name == "schnet":
            assert after["candidate_sha256"] == row[key]["promoted_sha256"]
            assert after["change_E"] == after["change_Fa"] == 0.
            assert not after["edits"]["changes"]
        else:
            assert after["candidate_sha256"] != row[key]["promoted_sha256"]
            assert after["change_Fa"] > 0.
            assert after["edits"]["changes"]
            if name == "equiformer_v2":
                assert comparison["preserve_fp64"] and after["edits"]["quadrature"]
                assert comparison["quadrature_order"] == 17


def test_cli_catalog_and_template(tmp_path, monkeypatch, capsys):
    assert _run(monkeypatch) == 0
    assert "certify" in capsys.readouterr().out
    assert _run(monkeypatch, "examples", "--match", "painn") == 0
    assert "recipe_painn.yaml" in capsys.readouterr().out
    out = tmp_path / "my_model.yaml"
    assert _run(monkeypatch, "examples", "recipes/vector.yaml", "--output", out, "--with-schema") == 0
    assert (tmp_path / "recipe.schema.json").exists()
    assert certify(out, verify_rewrites=True).status == "certified"
    for extra in [("recipes/vector.yaml", "--output", out), ("../README.md",), ("train.yaml", "--with-schema")]:
        with pytest.raises(SystemExit, match="2"):
            _run(monkeypatch, "examples", *extra)
    assert _run(monkeypatch, "audit", "presets", "schnet", "--backend", "recipe") == 0
    assert "schnet,recipe,eval" in capsys.readouterr().out
    assert _run(monkeypatch, "audit", "migration", "painn", "--export-template", tmp_path / "template.yaml") == 0
    assert (tmp_path / "template.yaml").is_file()


def test_installed_water_walkthrough(tmp_path, monkeypatch, capsys):
    path = tmp_path / "water.extxyz"
    assert _run(monkeypatch, "examples", "water.extxyz", "--output", path) == 0
    assert _run(monkeypatch, "certify", "schnet", "--method", "sampled", "--init-seed", 105,
                "--dataset", path, "--all-frames", "--pairs", 2, "--json") == 0
    rows = [json.loads(row) for row in capsys.readouterr().out.splitlines()]
    assert [row["metadata"]["frame"] for row in rows] == [0, 1, 2]
    assert all(row["metadata"]["atoms"] == 3 and row["metadata"]["edges"] == 6 for row in rows)
    assert len({row["metadata"]["graph_sha256"] for row in rows}) == 3


def test_backend_override_preserves_weights(tmp_path):
    source = load_model("schnet", init_seed=9, dtype=torch.double)
    path = tmp_path / "weights.pt"
    torch.save({"model_state_dict": source.state_dict()}, path)
    m = load_model("schnet", checkpoint=path, block_backend="recipe")
    torch.testing.assert_close(m.state_dict(), source.state_dict(), atol=0, rtol=0)
    assert hasattr(m, "block_recipe")
    report = certify("schnet", checkpoint=path, block_backend="recipe", verify_rewrites=True)
    assert report.status == "certified" and report.metadata["block_backend"] == "recipe"
    with pytest.raises(ValueError, match="named preset"):
        load_model(Path(__file__).resolve().parents[2] / "enerzyme/config/recipe_painn.yaml",
                   init_seed=1, block_backend="native")


@pytest.mark.parametrize("mode", ["eval", "frozen", "train"])
def test_benchmark_keeps_source_model_and_rng(mode):
    model = load_model("schnet", init_seed=42)
    parameter = next(model.parameters())
    state = parameter.detach().clone()
    parameter.grad = torch.ones_like(parameter)
    rng = torch.get_rng_state()
    data = _data()
    result = benchmark(model, data, repeats=2, warmup=1, mode=mode)
    assert result["mode"] == mode and len(result["samples_ms"]) == 2
    assert result["median_ms"] > 0 and result["last_force_norm"] > 0
    assert (result["gradients"] > 0) == (mode == "train")
    assert not model.training and parameter.requires_grad and torch.equal(state, parameter)
    assert torch.equal(rng, torch.get_rng_state()) and torch.all(parameter.grad == 1)
    assert data == _data()


def test_benchmark_frames_and_profile(tmp_path, monkeypatch, capsys):
    path, out = tmp_path / "graphs.json", tmp_path / "timing.jsonl"
    path.write_text(json.dumps([_data(), _data()]))
    args = ["benchmark", "schnet", "--init-seed", 11, "--warmup", 1, "--repeats", 1]
    assert _run(monkeypatch, *args, "--dataset", path, "--all-frames", "--output", out) == 0
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [r["metadata"]["frame"] for r in rows] == [0, 1]
    assert _run(monkeypatch, *args, "--atoms", 4, "--profile", 3, "--json") == 0
    stats = json.loads(capsys.readouterr().out)
    assert len(stats["profile"]["operations"]) == 3
    assert stats["metadata"]["input"] == "synthetic"
    for extra in [[], ["--atoms", 3, "--dataset", path], ["--profile", -2, "--atoms", 3],
                  ["--atoms", 3, "--breakdown", "layers"]]:
        with pytest.raises(SystemExit, match="2"):
            _run(monkeypatch, *args, *extra)


def test_layer_inventory_and_plan(tmp_path, monkeypatch, capsys):
    assert _run(monkeypatch, "audit", "layers", "--inventory") == 0
    inventory = json.loads(capsys.readouterr().out)
    assert "schnet" in inventory["stacks"] and "Core" in inventory["layers"]
    path = tmp_path / "plan.json"
    assert _run(monkeypatch, "audit", "layers", "--only", "schnet", "--plans", "--out", path) == 0
    assert json.loads(path.read_text())["schnet"]
    with pytest.raises(SystemExit, match="2"):
        _run(monkeypatch, "audit", "layers", "--only", "schnet")


def test_calibration_and_diagnostics_with_checkpoint(tmp_path, monkeypatch):
    path, checkpoint = tmp_path / "graphs.json", tmp_path / "weights.pt"
    settings, out = tmp_path / "model.yaml", tmp_path / "check.json"
    path.write_text(json.dumps([_data(), dict(_data(), Ra=[[.83, .3, .12], [.1, .3, .15], [-.1, .68, .9]])]))
    model = load_model("schnet", init_seed=2, dtype=torch.float32)
    torch.save(model.state_dict(), checkpoint)
    settings.write_text("Modelhub:\n  internal_FFs:\n    mine:\n      architecture: schnet\n")
    shared = ["--checkpoint", checkpoint, "--dataset", path, "--dtype", "float32", "--out", out]
    args = ["calibrate", "--only", "schnet", *shared, "--frame", 0, "--repeats", 3, "--max-variants", 2]
    assert _run(monkeypatch, *args, "--holdout", 1) == 0
    profile = json.loads(out.read_text())
    assert profile["weights"] == "stored" and profile["source"] == "graphs.json, frame 0"
    assert profile["holdout"]["schnet"]["1"]["verified"]
    diag = ["diagnose", "--config", settings, "--ff", "mine", *shared, "--conditioning"]
    assert _run(monkeypatch, *diag, "--frame", 1) == 0
    probe = json.loads(out.read_text())
    assert probe["frame"] == 1 and probe["ff"] == "mine" and probe["weights"] == "stored"
    assert probe["tensors_sha256"] == profile["tensors_sha256"]
    assert "amplification" in probe["gradients"]
    for bad in [(*args, "--holdout", 0), (*args, "--holdout-seeds", 1),
                (*args, "--auto-precision", "--calibration-frames", 1, "--holdout", 1),
                (*diag, "--out", settings), (*diag, "--frame", 2)]:
        with pytest.raises(SystemExit, match="2"):
            _run(monkeypatch, *bad)


def test_fresh_recipe_probes_ignore_previous_hosts_profile(tmp_path, monkeypatch):
    from enerzyme.diagnostics.harness import recipe_pipeline

    recipe = Path(__file__).parents[2] / "example/compiler/angle_sum.yaml"
    _, params = recipe_pipeline(recipe)
    params["fuse_layers"] = {"profile": str(tmp_path / "previous-host.json")}
    entry = dict(architecture="recipe", build_params=params)
    src, out, weights = tmp_path / "model.yaml", tmp_path / "result.json", tmp_path / "model.pt"
    src.write_text(json.dumps(dict(Modelhub=dict(internal_FFs=dict(FF01=entry)))))
    # Loading the deployed model must still honor its explicit configuration.
    with pytest.raises(FileNotFoundError, match="previous-host"):
        load_model(src, init_seed=2)
    torch.save(load_model(recipe, init_seed=2, dtype=torch.float32).state_dict(), weights)
    digests = set()
    for flag in ("--recipe", "--config"):
        args = (flag, src, "--checkpoint", weights, "--dtype", "float32", "--atoms", 4, "--out", out)
        for cmd in (("calibrate", "--repeats", 3), ("diagnose", "--conditioning")):
            assert _run(monkeypatch, *cmd, *args) == 0
            digests.add(json.loads(out.read_text())["tensors_sha256"])
    assert len(digests) == 1


@pytest.mark.parametrize("size, objective", [(1, "E"), (2, "E"), (2, "E_per_atom")])
def test_supervised_calibration_uses_matching_labels_for_precision_timing_and_replay(
    monkeypatch, tmp_path, size, objective
):
    import numpy as np
    from enerzyme.models.mp import calibration, precision

    data = tmp_path / "molecules.npz"
    ckpt, path = tmp_path / "model.pt", tmp_path / "profile.json"
    shift = float(2**36)
    model = load_model("schnet", init_seed=43, dtype=torch.float32)
    torch.save(dict(model_state_dict=model.state_dict(), mean=shift, std=3.), ckpt)
    offsets = np.arange(1., 5 * size + 1)
    ids = {"index": np.arange(5 * size) + 900} if size > 1 else {}
    np.savez(data, z=_data()["Za"], R=np.tile(_data()["Ra"], (5 * size, 1, 1)), E=shift + offsets,
             F=np.broadcast_to(-offsets[:, None, None], (5 * size, 3, 3)), **ids)
    call = calibration._force_step
    seen = set()

    def check(net, fields, *args, targets, **kwargs):
        assert not {"E", "Fa", "stress"} & fields.keys()
        (e, w1, energy), (f, w2, force) = targets
        assert (e, w1, f, w2) == (objective, .2, "Fa", 1.)
        if objective == "E_per_atom":
            energy, counts = energy
            assert torch.equal(counts, energy.new_full((size,), 3))
        key = round(energy.flatten()[0].item() * 3)
        dtype = fields["Ra"].dtype
        assert energy.dtype == force.dtype == dtype
        expected = (torch.arange(key, key + size, dtype=torch.double) / 3).to(dtype)
        assert torch.equal(energy.flatten(), expected)
        assert torch.equal(force, -expected.repeat_interleave(3)[:, None].expand(-1, 3))
        if size > 1:
            seg = fields["batch_seg"]
            assert torch.equal(seg, torch.arange(size).repeat_interleave(3))
            assert torch.equal(seg[fields["idx_i"]], seg[fields["idx_j"]])
        seen.add((net.training, key, dtype))
        return call(net, fields, *args, targets=targets, **kwargs)

    monkeypatch.setattr(calibration, "_force_step", check)
    monkeypatch.setattr(precision, "_force_step", check)
    args = ["calibrate", "--only", "schnet", "--checkpoint", ckpt, "--dataset", data,
            "--out", path, "--repeats", 3, "--mode", "train", "--frame", 2*size, "--edge-frame", 0,
            "--train-batch-size", size, "--algebra", "--auto-precision", "--calibration-frames", size,
            "--holdout", 3*size, "--replay", "--test-frames", 4*size,
            "--tolerance", .005, "--loss", "Fa=1", "--loss", f"{objective}=.2",
            "--energy-scale", "std", "--energy-shift", "mean"]
    assert _run(monkeypatch, *args) == 0
    result = json.loads(path.read_text())
    loss = {"mean_square": {objective: .2, "Fa": 1.}}
    assert result["training_loss"] == dict(loss, scale=3., shift=shift)
    assert result["edge_controls"]["training_loss"] == result["precision"]["schnet"]["training_loss"] == loss
    assert result["precision"]["schnet"]["calibration_frames"] == [2*size, size, 0]
    if size > 1:
        assert result["train_batch_size"] == size
        assert result["frame_batches"] == {str(i): [i, i+1] for i in range(0, 10, 2)}
    assert result["precision"]["schnet"]["validation_inputs"] == [f"holdout.{3*size}"]
    test = result["independent_test"]
    assert test["status"] == "pass" and test["failed"] == [] and test["batches"] == 1
    # Identical input graphs with different targets are useful numerical
    # controls. Report the overlap separately from the error budget.
    checks = result["frame_checks"]
    assert checks["source_ids"] == ("disjoint" if ids else "unavailable")
    assert checks["graphs"] == 5 * size
    assert checks["exact_graph_matches"] == {
        split: dict(frame=i * size, other_split="calibration", other_frame=2 * size)
        for i, split in ((3, "holdout"), (4, "test"))
    }
    final = test["trials"][str(4*size)]
    assert test["median_speedup"] == final["plain_ms"] / final["auto_ms"]
    assert test["settings"]["expected_calls"] == result["expected_calls"]
    assert test["settings"]["workspace_bytes"] == result["workspace_bytes"] == 32 * 1024**2
    assert test["active_by_rule"] == {e["rule"]: 1 for e in final["choices"] if e["selected"]}
    assert test["settings"]["algebra"] is result["algebra"] is True
    for check in (result["holdout"]["schnet"][str(3*size)], result["replay"]["schnet"], final):
        assert check["verified"]
        assert any(e.get("reciprocal") for e in check["choices"])
        controls = check["float64_controls"]
        assert controls["float64_repeat"]["tolerance"] == 1e-8
        for key in ("plain_vs_float64", "candidate_vs_float64"):
            assert controls[key]["gradients_elementwise"] <= controls[key]["tolerance"] == .005
    assert seen == {(True, k, t) for k in range(1, 5*size+1, size) for t in [torch.float, torch.double]}


def test_calibration_rejects_shared_source_ids_inside_disjoint_batches(monkeypatch, tmp_path, capsys):
    import numpy as np

    src, out = tmp_path / "data.npz", tmp_path / "profile.json"
    args = ("calibrate", "--only", "schnet", "--dataset", src, "--out", out, "--mode", "train",
            "--train-batch-size", 2, "--auto-precision", "--calibration-frames", 2,
            "--holdout", 4, "--test-frames", 6, "--algebra", "--edge-frame", 8, "--repeats", 3)
    for a, b in ((1, 4), (3, 7), (5, 6), (9, 7)):
        ids = np.arange(10) + 900
        ids[b] = ids[a]
        np.savez(src, z=_data()["Za"], R=[_data()["Ra"]] * 10, index=ids)
        with pytest.raises(SystemExit, match="2"):
            _run(monkeypatch, *args)
        assert f"Source index {ids[a]} appears in both" in capsys.readouterr().err
        assert not out.exists()


def test_independent_batches_see_final_policy_and_cannot_rescue_it(monkeypatch, tmp_path):
    from enerzyme.diagnostics import calibration
    from enerzyme.models.mp.fusion_cost import FusionPolicy

    src, out = tmp_path / "molecules.json", tmp_path / "profile.json"
    src.write_text(json.dumps([_data()] * 5))
    # One selected rule fails on validation. The policy rebuilt for test
    # must not select it. An inaccurate fallback must still fail the test.
    calls = []

    def replay(model, batch, policy, **options):
        calls.append(policy)
        if len(calls) == 1:
            rule = policy.records[0][1]["rule"]
            return dict(verified=False, choices=[dict(rule=rule, selected=True)])
        return dict(verified=len(calls) != 3, plain_ms=2., auto_ms=len(calls), choices=[])

    monkeypatch.setattr(calibration, "_replay", replay)
    assert _run(monkeypatch, "calibrate", "--only", "schnet", "--dataset", src, "--out", out,
                "--repeats", 3, "--holdout", 1, "--test-frames", 2, 3, 4) == 1
    report = json.loads(out.read_text())
    test = report["independent_test"]
    assert len(calls) == 4 and calls[1] is calls[2] is calls[3] and calls[1] is not calls[0]
    assert not calls[1].records[0][2]
    assert report["records"][0]["failed_replays"] == ["holdout.1"]
    assert test["status"] == "fail" and test["active"] == 0 and test["failed"] == [3]
    assert test["median_speedup"] == 2/3 and test["batches"] == 3
    with pytest.raises(ValueError, match="independent test"):
        FusionPolicy(out)


def test_independent_batches_remain_unused_after_a_precision_veto(monkeypatch, tmp_path):
    from enerzyme.models.mp import precision
    from enerzyme.models.mp.fusion_cost import FusionPolicy

    src, out = tmp_path / "molecules.json", tmp_path / "profile.json"
    # The test graph cannot be evaluated. Calibration must stop at the veto.
    src.write_text(json.dumps([_data(), _data(), {}]))

    def reject(model, batch, **kwargs):
        assert len(kwargs["holdouts"]) == 1
        return model, dict(status="unresolved", selected=[], verified=False)

    monkeypatch.setattr(precision, "compile_precision", reject)
    assert _run(monkeypatch, "calibrate", "--only", "schnet", "--dataset", src, "--out", out,
                "--repeats", 3, "--auto-precision", "--holdout", 1, "--test-frames", 2) == 1
    report = json.loads(out.read_text())
    assert not report["records"]
    test = report["independent_test"]
    assert test["status"] == "not_run" and test["requested"] == [2] and "trials" not in test
    assert report["frame_checks"]["graphs"] == 2
    with pytest.raises(ValueError, match="independent test"):
        FusionPolicy(report)


def test_energy_per_atom_divides_the_residual_before_squaring_and_preserves_both_terms():
    from enerzyme.models.mp.calibration import _loss_terms, _split_labels, _targets

    data = dict(Ra=torch.zeros(256, 3), batch_seg=torch.arange(32).repeat_interleave(8),
                N=torch.full((32,), 8, dtype=torch.uint8), E=torch.zeros(32))
    fields, terms = _split_labels(data, {"E_per_atom": 2.})
    assert "E" not in fields
    labels = _targets(terms, "cpu", torch.float32, fields)
    out = {"E": torch.zeros(32)}
    out["E"][0] = 2.e19  # Squaring this total overflows FP32.
    scaled = _loss_terms(out, False, "mean", labels)
    assert torch.isfinite(scaled["E_per_atom"])
    torch.testing.assert_close(scaled["E_per_atom"], torch.tensor(2 * (2.e19 / 8)**2 / 32, dtype=torch.float32))
    out["E"][0] = 16.
    _, terms = _split_labels(data, {"E": .5, "E_per_atom": 2.})
    losses = _loss_terms(out, False, "mean", _targets(terms, "cpu", torch.float32, fields))
    assert losses == {"E": 4., "E_per_atom": .25}
    for counts in (None, [8], [8.] * 32, [0, 16] + [8] * 30, [7, 9] + [8] * 30, [9] * 32):
        with pytest.raises(ValueError, match="E_per_atom"):
            _targets(terms, "cpu", torch.float32, dict(fields, N=counts))

    with pytest.raises(ValueError, match="batch_seg"):
        _targets(terms, "cpu", torch.float32, dict(fields, batch_seg=None))
    # Interleaved molecules are valid. N alone cannot describe membership.
    packed = dict(Ra=torch.zeros(5, 3), N=[3, 2], E=torch.ones(2))
    graph, both = _split_labels(packed, {"E_per_atom": 1.})
    with pytest.raises(ValueError, match="batch_seg"):
        _targets(both, "cpu", torch.float32, graph)
    graph["batch_seg"] = torch.tensor([0, 1, 0, 1, 0])
    assert _targets(both, "cpu", torch.float32, graph)[0][2][1].tolist() == [3, 2]

    mixed = dict(Ra=torch.zeros(5, 3), N=[True, 4], E=torch.ones(2))
    fields, terms = _split_labels(mixed, {"E_per_atom": 1.})
    with pytest.raises(ValueError, match="E_per_atom"):
        _targets(terms, "cpu", torch.float32, fields)


@pytest.mark.parametrize("weight", [1.e-46, 1.e39])
def test_loss_weights_must_survive_the_execution_cast(weight):
    from enerzyme.models.mp.calibration import _split_labels, _targets

    batch = dict(Ra=torch.zeros(3, 3), E=torch.tensor([1.e19]))
    fields, terms = _split_labels(batch, {"E_per_atom": weight})
    with pytest.raises(ValueError, match="weights.*execution precision"):
        _targets(terms, "cpu", torch.float32, fields)
    assert _targets(terms, "cpu", torch.float64, fields)[0][1] == weight


def test_supervised_calibration_rejects_missing_or_invalid_targets(monkeypatch, tmp_path):
    src, out = tmp_path / "molecules.json", tmp_path / "profile.json"
    src.write_text(json.dumps([dict(_data(), E=1.), _data()]))
    start = ["calibrate", "--only", "schnet", "--out", out, "--repeats", 3]
    args = [*start, "--mode", "train", "--dataset", src]
    for bad in [(*start, "--loss", "E=1"), (*start, "--dataset", src, "--loss", "E=1"),
                (*start, "--test-frames", 1), (*args, "--test-frames", 0),
                (*args, "--test-frames", 1, "--holdout", 1),
                (*args, "--train-batch-size", 2, "--test-frames", 1),
                (*args, "--train-batch-size", 0), (*start, "--mode", "train", "--train-batch-size", 2),
                (*start, "--dataset", src, "--train-batch-size", 2),
                (*args, "--train-batch-size", 2, "--holdout", 1), (*args, "--train-batch-size", 3),
                (*args, "--train-batch-size", 2, "--loss", "E=1"),
                (*args, "--loss", "Fa=1"), (*args, "--loss", "E=1", "--holdout", 1),
                (*args, "--loss", "E=1", "--loss", "E=2"), (*args, "--loss", "E=0"),
                (*args, "--loss", "E=1", "--energy-scale", "std"), (*args, "--energy-shift", 1)]:
        with pytest.raises(SystemExit, match="2"):
            _run(monkeypatch, *bad)
        assert not out.exists()
