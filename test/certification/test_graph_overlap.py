"""Detect graph reuse across neighbor-list backends without reordering model inputs."""

import json
from copy import deepcopy

import pytest
import torch

from enerzyme import apply_rotation_precision, assess, compile_rotation_precision
from enerzyme.certification import load_model, molecular_graph
from enerzyme.certification.inputs import edge_multiset_digest, tensor_digest
from enerzyme.diagnostics import compare_assessments
from enerzyme.models.mp.precision_identity import policy_digest


WATER = dict(Za=[1, 8, 1], Ra=[[.83, .3, .12], [.1, .3, .15], [-.17, .7, .9]])
EDGES = ("idx_i", "idx_j", "offsets")


def _permute(graph, rows):
    return dict(graph, **{k: graph[k][rows] for k in EDGES})


def _ordered(graph):
    return tensor_digest((k, t) for k, t in graph.items() if torch.is_tensor(t))


def test_report_can_explain_order_without_pairing_different_workloads():
    graph = molecular_graph(WATER)
    reordered = _permute(graph, [2, 1, 5, 3, 0, 4])

    def measure(sample):
        return assess("painn", dataset=sample, init_seed=156)

    before = measure(graph)
    after = measure(reordered)
    assert before["sample"]["graphs_sha256"] != after["sample"]["graphs_sha256"]
    assert before["sample"]["graph_multisets_sha256"] == after["sample"]["graph_multisets_sha256"]
    with pytest.raises(ValueError, match="graphs_sha256.*different order"):
        compare_assessments(before, after)
    moved = measure(dict(graph, Ra=graph["Ra"] + .2))
    assert before["sample"]["graph_multisets_sha256"] != moved["sample"]["graph_multisets_sha256"]
    with pytest.raises(ValueError, match=r"graphs_sha256\)\.$"):
        compare_assessments(before, moved)
    # Matches to reports without the explanation still require ordered equality.
    before["sample"].pop("graph_multisets_sha256")
    compare_assessments(before, measure(graph))
    with pytest.raises(ValueError, match=r"graphs_sha256\)\.$"):
        compare_assessments(before, after)


def test_multiset_keeps_parallel_edge_images_multiplicity_and_nonedge_inputs():
    offsets = [[2., 0., 0.], [-2., 0., 0.], [0., 0., 0.], [-0., 0., 0.], [2., 0., 0.]]
    graph = molecular_graph(dict(WATER, Q=0, S=1, idx_i=[0, 0, 0, 0, 1], idx_j=[1, 1, 1, 1, 0],
                                 offsets=offsets))
    graph.update(cell=torch.eye(3) * 2, pbc=torch.tensor([True, False, False]))
    graph = _permute(graph, [0, 1, 2, 3, 4, 0])
    moved = _permute(graph, [4, 3, 0, 2, 1, 5])
    raw = _ordered(graph)
    key = edge_multiset_digest(graph)
    assert _ordered(moved) != raw and edge_multiset_digest(moved) == key
    assert _ordered(graph) == raw
    for other in (
        _permute(graph, [0, 1, 2, 3, 4]),
        _permute(graph, [0, 1, 2, 3, 4, 1]),
        dict(graph, offsets=graph["offsets"][[0, 4, 2, 3, 1, 5]]),
        dict(graph, idx_i=graph["idx_j"], idx_j=graph["idx_i"]),
        dict(graph, Q=graph["Q"] + 1),
        dict(graph, S=graph["S"] - 1),
        dict(graph, cell=graph["cell"] * 2),
        dict(graph, pbc=~graph["pbc"]),
    ):
        assert edge_multiset_digest(other) != key
    empty = molecular_graph(dict(WATER, idx_i=[], idx_j=[]))
    assert edge_multiset_digest(empty) == _ordered(empty)


def test_policy_evidence_survives_json_and_rejects_incomplete_evidence(monkeypatch):
    monkeypatch.setattr("enerzyme.models.mp.rotation_precision._latency", lambda *args: [1.])
    source = load_model("schnet", init_seed=43, dtype=torch.float32)
    graph = molecular_graph(dict(WATER, Q=1))
    reordered = _permute(graph, [5, 2, 4, 0, 3, 1])
    _, policy = compile_rotation_precision(
        source, WATER, holdouts=[graph], tolerance={"Fa": .01}, max_local=0,
        screen_pairs=1, max_probability=.5, confidence=.8, repeats=1,
    )
    policy = json.loads(json.dumps(policy))
    assert policy["format"] == "enerzyme.rotation_precision.v4"
    assert policy["design"]["graph_sha256"] == [_ordered(molecular_graph(WATER)), _ordered(graph)]
    opts = dict(dataset=reordered, limits={"symmetry_Fa": .01})
    report = assess(source, precision_policy=policy, **opts)
    assert report["sample"]["policy_reordered_graph_matches"] == {"calibration": 0, "holdout": 1}
    assert "precision_policy_overlap" in report["review"]

    for version in ("v2", "v3"):
        legacy = deepcopy(policy)
        legacy["format"] = "enerzyme.rotation_precision." + version
        del legacy["source"]["parameter_grad"]
        legacy["policy_sha256"] = policy_digest(legacy)
        with pytest.raises(ValueError, match="parameter gradient mask"):
            assess(source, precision_policy=legacy, **opts)

    for key, value in (("graph_sha256", []), ("edge_multiset_sha256", None),
                       ("edge_multiset_sha256", ["!" * 64] * 2), ("input_multiset_sha256", []),
                       ("input_multiset_sha256", None),
                       ("calibration_frames", True)):
        broken = deepcopy(policy)
        if value is None:
            del broken["design"][key]
        else:
            broken["design"][key] = value
        with pytest.raises(ValueError, match="edited"):
            apply_rotation_precision(source, broken)
        broken["policy_sha256"] = policy_digest(broken)
        with pytest.raises(ValueError, match="Invalid precision report"):
            apply_rotation_precision(source, broken)


def test_calibration_reports_reordered_holdout_without_changing_exact_witness(tmp_path):
    from enerzyme.diagnostics.calibration import main

    dataset, output = tmp_path / "molecules.json", tmp_path / "profile.json"
    reverse = dict(WATER, idx_i=[2, 2, 1, 1, 0, 0], idx_j=[1, 0, 2, 0, 2, 1], E=1.)
    dataset.write_text(json.dumps([WATER, reverse, dict(WATER, Q=1)]))
    assert main(["--only", "schnet", "--dataset", str(dataset), "--out", str(output),
                 "--repeats", "3", "--holdout", "1", "--test-frames", "2"]) == 0
    checks = json.loads(output.read_text())["frame_checks"]
    assert checks["exact_graph_matches"] == {}
    assert checks["edge_multiset_matches"] == {
        "holdout": dict(frame=1, other_split="calibration", other_frame=0),
    }

    from enerzyme.models.mp.fusion import compile_layers
    from enerzyme.models.mp.fusion_cost import FusionPolicy

    inputs = checks["frames"]
    assert inputs["0"]["graph_sha256"] == _ordered(molecular_graph(WATER))
    assert inputs["1"]["graph_sha256"] != inputs["0"]["graph_sha256"]
    assert inputs["1"]["edge_multiset_sha256"] == inputs["0"]["edge_multiset_sha256"]
    assert inputs["2"]["input_multiset_sha256"] != inputs["0"]["input_multiset_sha256"]
    assert all("targets_sha256" not in row for row in inputs.values())
    model = load_model("schnet", init_seed=241, dtype=torch.float32)
    compile_layers(model, policy=FusionPolicy(output, expected_calls=3000))
    repeated = assess(model, dataset=WATER)
    assert repeated["sample"]["policy_graph_matches"] == {
        "fusion_calibration": 1, "fusion_holdout": 0, "fusion_test": 0}
    assert repeated["sample"]["policy_reordered_graph_matches"]["fusion_holdout"] == 1
    assert "fusion_policy_overlap" in repeated["review"]
    assert "precision_policy_overlap" not in repeated["review"]
    assert "fusion_policy_overlap" not in assess(model, dataset=dict(WATER, Q=2))["review"]
    assert assess(model, dataset=dict(WATER, Q=1))["sample"]["policy_graph_matches"]["fusion_test"] == 1


def test_assess_replays_cli_budget_and_checks_held_out_inputs(tmp_path, capsys, monkeypatch):
    import sys
    from enerzyme.diagnostics.calibration import main as calibrate
    from enerzyme.cli import main

    data, path = tmp_path / "water.json", tmp_path / "profile.json"
    data.write_text(json.dumps([dict(WATER, Q=q) for q in range(4)]))
    assert calibrate(["--only", "schnet", "--block-backend", "recipe", "--dataset", str(data),
                      "--out", str(path), "--repeats", "3", "--holdout", "1", "--test-frames", "2",
                      "--workspace-mib", "8", "--expected-calls", "7000"]) == 0
    capsys.readouterr()
    monkeypatch.setattr(sys, "argv", ["enerzyme", "assess", "schnet", "--init-seed", "241", "--dtype", "float32",
                                     "--block-backend", "recipe", "--dataset", str(data), "--frames", "3",
                                     "--fusion-profile", str(path), "--repeats", "2", "--json"])
    assert main() == 0
    result = json.loads(capsys.readouterr().out)
    settings = result["fusion_policy"]
    assert settings["workspace_bytes"] == 8 << 20 and settings["expected_calls"] == 7000
    assert settings["same_tensors"] and "fusion_policy_overlap" not in result["review"]
    assert "fusion_warmup" in result["sample"]["timing"]["graphs"][0]

    from enerzyme.diagnostics.assessment import compare_assessments

    plain = assess("schnet", init_seed=241, block_backend="recipe", dtype=torch.float32,
                   dataset=data, indices=[3], repeats=2)
    comparison = compare_assessments(plain, result)
    assert comparison["timing"]["steps"] == 1
    payback = comparison["timing"]["calibration_payback"]
    assert "same model" not in payback.get("reason", "")
    assert settings["calibration_seconds"] > 0
    assert settings["same_source"]
    assert settings["request_changes"] == []

    # Changing a scalar cutoff need not change a single state_dict entry.
    changed = load_model("schnet", init_seed=241, dtype=torch.float32, block_backend="recipe")
    before = assess(changed, dataset=data, indices=[3], fusion_profile=path)
    assert before["fusion_policy"]["same_source"]
    cutoff = next(layer for layer in changed.modules() if isinstance(getattr(layer, "cutoff_sr", None), float))
    cutoff.cutoff_sr += 1.
    after = assess(changed, dataset=data, indices=[3], fusion_profile=path)
    assert after["fusion_policy"]["same_tensors"] and not after["fusion_policy"]["same_source"]
    assert "fusion_source_mismatch" in after["review"]


    net = load_model("schnet", init_seed=42, dtype=torch.float32, block_backend="recipe")
    source_plan = getattr(net, "layer_plan", None)
    profile = json.loads(path.read_text())
    probe = assess(net, dataset=data, indices=[2], fusion_profile=profile)
    assert not probe["fusion_policy"]["same_tensors"]
    assert "fusion_policy_overlap" in probe["review"]
    assert getattr(net, "layer_plan", None) is source_plan

    with pytest.raises(ValueError, match="with a dataset"):
        assess(net, fusion_profile=path)
    with pytest.raises(ValueError, match="workspace_bytes"):
        assess(net, dataset=data, fusion_profile={})
    profile["independent_test"]["status"] = "fail"
    with pytest.raises(ValueError, match="independent test"):
        assess(net, dataset=data, fusion_profile=profile)


def test_discarded_edge_sample_is_still_calibration_data(tmp_path):
    from enerzyme.diagnostics.calibration import main

    data, out = tmp_path / "graphs.json", tmp_path / "profile.json"
    middle = dict(WATER, idx_i=[0, 1, 1, 2], idx_j=[1, 0, 2, 1])
    small = dict(WATER, idx_i=[0, 1], idx_j=[1, 0])
    reverse = dict(WATER, idx_i=[2, 1, 1, 0], idx_j=[1, 2, 0, 1])
    holdout = deepcopy(WATER)
    holdout["Ra"][0][0] += .03
    data.write_text(json.dumps([middle, small, WATER, holdout, reverse]))
    assert main(["--only", "schnet", "--dataset", str(data), "--out", str(out), "--algebra",
                 "--auto-precision", "--repeats", "3", "--edge-frame", "2", "1",
                 "--holdout", "3", "--test-frames", "4"]) == 0
    report = json.loads(out.read_text())
    assert report["edge_sample"] == {"input_edges": {"0": 4, "1": 2, "2": 6}, "endpoints": [1, 2]}
    assert report["source"] == "graphs.json, frame 1" and report["edge_frame"] == 2
    assert report["precision"]["schnet"]["calibration_frames"] == [1, 2]
    checks = report["frame_checks"]
    assert checks["graphs"] == 5 and not checks["exact_graph_matches"]
    assert checks["edge_multiset_matches"] == {
        "test": dict(frame=4, other_split="calibration", other_frame=0),
    }
    assert "repeated" in report["independent_test"]["calibration_payback"]["reason"]


@pytest.mark.parametrize("molecular", [True, False])
def test_compare_box_in_the_calibration_view_only(tmp_path, molecular):
    from enerzyme.diagnostics.calibration import main
    from enerzyme.models.mp.fusion import compile_layers
    from enerzyme.models.mp.fusion_cost import FusionPolicy

    dataset, profile = tmp_path / "water.json", tmp_path / "fit.json"
    sample = WATER if molecular else dict(WATER, cell=(7 * torch.eye(3)).tolist(), pbc=[True, False, True])
    dataset.write_text(json.dumps([sample]))
    main(["--only", "schnet", "--dataset", str(dataset), "--out", str(profile), "--graph-radius", "6",
          "--repeats", "3", "--mode", "md" if molecular else "frozen"])
    model = load_model("schnet", init_seed=241, dtype=torch.float32)
    before = assess(model, dataset=dataset, graph_radius=6.)["sample"]
    compile_layers(model, policy=FusionPolicy(profile))
    result = assess(model, dataset=dataset, graph_radius=6.)
    assert result["sample"]["policy_graph_matches"]["fusion_calibration"] == 1
    assert "fusion_policy_overlap" in result["review"]
    for field in ("graphs_sha256", "periodic_cells_sha256"):
        assert result["sample"].get(field) == before.get(field)
    if not molecular:
        sample["cell"][0][0] = 8.
        dataset.write_text(json.dumps([sample]))
        other = assess(model, dataset=dataset, graph_radius=6.)
        assert "fusion_policy_overlap" not in other["review"]


def test_md_synthetic_box_cannot_hide_either_policy_split(tmp_path, monkeypatch):
    from enerzyme.diagnostics.calibration import main
    from enerzyme.models.mp.fusion import compile_layers
    from enerzyme.models.mp.fusion_cost import FusionPolicy

    data, out = tmp_path / "water.json", tmp_path / "profile.json"
    data.write_text(json.dumps([WATER]))
    main(["--only", "schnet", "--dataset", str(data), "--out", str(out), "--graph-radius", "6", "--repeats", "3"])
    model = compile_layers(load_model("schnet", init_seed=241, dtype=torch.float32), policy=FusionPolicy(out))
    # Keep the original dtype. A full FP64 plan deliberately drops fusion.
    monkeypatch.setattr("enerzyme.models.mp.rotation_precision._latency", lambda *args: [1.])
    net, record = compile_rotation_precision(model, WATER, holdouts=[dict(WATER, Q=1)],
                                        tolerance={"Fa": .01}, max_local=0, screen_pairs=1,
                                        max_probability=.5, confidence=.8, repeats=1)
    assert record["selected"] == "original"
    report = assess(net, dataset=data, graph_radius=6., mode="md")
    assert {"precision_policy_overlap", "fusion_policy_overlap"} <= set(report["review"])
    for field in ("policy_graph_matches", "policy_reordered_graph_matches", "policy_input_graph_matches"):
        assert set(report["sample"][field]) == {"calibration", "holdout", "fusion_calibration"}


def test_reusing_energy_calibration_for_force_training_is_visible(tmp_path):
    from enerzyme.diagnostics.assessment import _summary, compare_assessments
    from enerzyme.diagnostics.calibration import main

    data, path = tmp_path / "water.json", tmp_path / "profile.json"
    data.write_text(json.dumps([dict(WATER, Q=q, E=.13, Fa=[[0., 0., 0.]] * 3) for q in range(4)]))
    assert main(["--only", "schnet", "--block-backend", "recipe", "--dataset", str(data),
                 "--out", str(path), "--repeats", "3", "--holdout", "1", "--test-frames", "2",
                 "--mode", "train", "--loss", "E=1"]) == 0
    opts = dict(block_backend="recipe", init_seed=241, mode="train", dtype=torch.float32,
                dataset=data, indices=[3], repeats=2)
    same = assess("schnet", fusion_profile=path, loss_weights={"E": 1.}, **opts)
    assert same["fusion_policy"]["request_changes"] == []
    baseline = assess("schnet", loss_weights={"Fa": 1.}, **opts)
    changed = assess("schnet", fusion_profile=path, loss_weights={"Fa": 1.}, **opts)
    settings = changed["fusion_policy"]
    assert settings["same_tensors"] and settings["same_source"]
    assert settings["request_changes"] == ["training_loss"]
    assert "fusion_request_mismatch" in changed["review"] and "training_loss" in _summary(changed)
    timing = compare_assessments(baseline, changed)["timing"]
    assert "training loss" in timing["calibration_payback"]["reason"]


def test_calibration_requires_the_same_effective_training_request():
    from enerzyme.diagnostics.assessment import _request_changes

    forces = dict(mean_square={"Fa": .5}, scale=2., shift=12.)
    profile = dict(mode="train", training_loss=forces)
    assert _request_changes(profile, dict(profile, training_loss=dict(forces, shift=0.)), False) == []
    assert _request_changes(profile, dict(profile, training_loss=dict(forces, scale=1.)), False) == ["training_loss"]
    assert _request_changes(profile, dict(mode="train", train_batch_size=2), False) == [
        "train_batch_size", "training_loss"
    ]
    assert _request_changes(dict(mode="eval"), dict(mode="md"), True) == ["mode", "stress"]


def test_checkpoint_free_profile_keeps_each_training_row(tmp_path):
    from enerzyme.diagnostics.calibration import main

    dataset, output = tmp_path / "targets.json", tmp_path / "profile.json"
    dataset.write_text(json.dumps([dict(WATER, E=3.), dict(WATER, E=-3.)]))
    main(["--only", "schnet", "--dataset", str(dataset), "--out", str(output), "--dtype", "float64",
          "--repeats", "3", "--mode", "train", "--loss", "E=1", "--train-batch-size", "2"])
    checks = json.loads(output.read_text())["frame_checks"]
    left, right = (checks["frames"][str(i)] for i in range(2))
    assert checks["input_dtype"] == "float64"
    assert left["split"] == right["split"] == "calibration"
    assert left["graph_sha256"] == right["graph_sha256"]
    assert left["targets_sha256"] != right["targets_sha256"]


def test_edge_sampling_uses_graph_size_and_stable_ties():
    from enerzyme.diagnostics.calibration import _edge_endpoints

    def sample(i, edges=6, atoms=3):
        return i, dict(Ra=torch.zeros(atoms, 3), idx_i=torch.zeros(edges, dtype=torch.long))

    first, extra, info = _edge_endpoints(iter([sample(2), sample(0), sample(1)]))
    assert first["idx_i"].numel() == 6 and extra is None and info["endpoints"] == [2]
    _, _, info = _edge_endpoints(iter([sample(3), sample(1, 4), sample(2, 4), sample(0)]))
    assert info["endpoints"] == [1, 3]
    with pytest.raises(ValueError, match="same atom count"):
        _edge_endpoints([sample(0), sample(1, atoms=4)])
    with pytest.raises(ValueError, match="distinct"):
        _edge_endpoints([sample(0), sample(0)])


def test_edge_sampling_tracks_source_ids_and_interior_batch_rows(tmp_path, capsys):
    import numpy as np
    from enerzyme.diagnostics.calibration import main

    data, out = tmp_path / "train.npz", tmp_path / "profile.json"
    np.savez(data, z=WATER["Za"], R=np.tile(WATER["Ra"], (8, 1, 1)), index=[0, 1, 2, 3, 4, 5, 6, 3])
    args = ["--only", "schnet", "--dataset", str(data), "--out", str(out), "--mode", "train",
            "--train-batch-size", "2", "--algebra", "--repeats", "3", "--test-frames", "6"]
    with pytest.raises(SystemExit):
        main([*args, "--edge-frame", "2", "4"])
    assert "Source index 3" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main([*args, "--edge-frame", "2", "3"])
    assert not out.exists()


def test_rounded_input_match_precludes_payback_even_if_coordinates_differ(tmp_path):
    from enerzyme.diagnostics.calibration import main

    dataset, output = tmp_path / "rounding.json", tmp_path / "profile.json"
    nearby = deepcopy(WATER)
    nearby["Ra"][0][0] += 1.e-10
    dataset.write_text(json.dumps([WATER, nearby]))
    assert main(["--only", "schnet", "--dataset", str(dataset), "--out", str(output), "--dtype", "float32",
                 "--repeats", "3", "--test-frames", "1"]) == 0
    report = json.loads(output.read_text())
    checks = report["frame_checks"]
    assert checks["exact_graph_matches"] == checks["edge_multiset_matches"] == {}
    assert checks["input_matches"] == {"test": dict(frame=1, other_frame=0, other_split="calibration")}
    assert "repeated" in report["independent_test"]["search_payback"]["reason"]

    from enerzyme.models.mp.fusion import compile_layers
    from enerzyme.models.mp.fusion_cost import FusionPolicy

    policy = FusionPolicy(report, expected_calls=report["expected_calls"])
    model = compile_layers(load_model("schnet", init_seed=241, dtype=torch.float32), policy=policy)
    checks["frames"].pop("0")
    rounded = assess(model, dataset=WATER)["sample"]
    assert rounded["policy_input_graph_matches"] == {"fusion_calibration": 0, "fusion_test": 1}
    with pytest.raises(ValueError, match="Incomplete fusion"):
        assess(compile_layers(model, policy=FusionPolicy(report)), dataset=WATER)


@pytest.mark.parametrize("named", [True, False])
def test_radius_check_allows_self_rows_added_after_masking(named):
    from pathlib import Path

    from enerzyme.diagnostics.assessment import _input_radius
    from enerzyme.models.mp.fusion import direct_range

    source = "visnet" if named else Path(__file__).resolve().parents[2] / "enerzyme/config/recipe_visnet.yaml"
    model = load_model(source, init_seed=241)
    assert direct_range(model) is None
    _, select = direct_range(model, allow_added_self=True)
    assert select.include_self
    assert _input_radius(model, select.cutoff_sr, None, WATER) is None
    with pytest.raises(ValueError, match="covering"):
        _input_radius(model, select.cutoff_sr - .1, None, WATER)
    # A mapped input can no longer be compared with the original row list.
    select._name_mapping["idx_j_lr"] = "other"
    assert direct_range(model, allow_added_self=True) is None


def test_cell_dependent_model_cannot_replay_offsets_alone(tmp_path, capsys):
    from enerzyme.diagnostics.calibration import main

    dataset, output = tmp_path / "images.json", tmp_path / "profile.json"
    fields = dict(Za=[6, 1], idx_i=[0, 1], idx_j=[1, 0], Ra=[[.2, .4, .3], [5.4, .2, .35]])
    dataset.write_text(json.dumps([fields, dict(fields, offsets=[[-6., 0., 0.], [6., 0., 0.]])]))
    with pytest.raises(SystemExit):
        main(["--only", "penne", "--dataset", str(dataset), "--out", str(output), "--dtype", "float64",
              "--test-frames", "1", "--repeats", "3"])
    assert "Image offsets alone" in capsys.readouterr().err
    assert not output.exists()


@pytest.mark.parametrize("pbc", [[True, True, True], [True, True, False]])
def test_calibration_and_ase_keep_the_same_periodic_force_workload(tmp_path, pbc):
    from pathlib import Path
    from types import SimpleNamespace

    import numpy as np
    from ase.build import bulk
    from ase.units import Bohr

    from enerzyme.diagnostics.calibration import _dataset_batches
    from enerzyme.models.mp.fusion import compile_layers
    from enerzyme.models.mp.fusion_cost import FORMAT, FusionPolicy, trace_fusions
    from enerzyme.models.mp.nn.md_kernels import md_inference_kernels
    from enerzyme.tasks.calculator import ASECalculator

    recipe = Path(__file__).resolve().parents[2] / "example/compiler/indexed_channels.yaml"
    model = load_model(recipe, init_seed=241, dtype=torch.float32).eval().requires_grad_(False)
    atoms = bulk("Si", "diamond", a=5.43, cubic=True)
    atoms.pbc = pbc
    if not pbc[2]:
        atoms.cell[2] = 0.
    data = tmp_path / "si.npz"
    np.savez(data, R=atoms.positions[None], cell=atoms.cell.array, z=atoms.numbers, pbc=atoms.pbc)
    args = SimpleNamespace(dataset=data, train_batch_size=1, stress=False, graph_radius=5., device="cpu", mode="md")
    (_, sample), = _dataset_batches(args, model, [0], torch.float32, None, None)
    assert torch.equal(sample["pbc"], torch.tensor(pbc))
    calc = ASECalculator(model, device="cpu", dtype=torch.float32, neighbor_list_type="cutoff",
                         neighbor_list_cutoff=5, Bohr_in_R=Bohr, use_fused_kernels=False)
    real = calc._prepare_input(atoms)
    for key in ("Ra", "Za", "idx_i", "idx_j", "offsets", "cell", "pbc"):
        torch.testing.assert_close(sample[key], real[key].reshape_as(sample[key]), rtol=0., atol=0.)

    from enerzyme.models.layers.gradient import single_force_output

    def run(graph, *, retained=False, **settings):
        policy = FusionPolicy({"format": FORMAT, "algebra": True, "records": [], **settings})
        compile_layers(model, policy=policy)
        with trace_fusions() as events:
            fields = dict(graph, Ra=graph["Ra"].clone().requires_grad_())
            if retained:
                model(fields)
            else:
                single_force_output(model, fields)
        return [e for e in events if e["workload"].get("operations") == ["indexed_cg"]]

    with md_inference_kernels():
        event, = run(sample)
    assert not event["workload"]["cell_grad"] and not event["workload"]["offsets_grad"]
    row = dict(event, verified=True, plain_ms=[2] * 3, candidate_ms=[1] * 3, first_ms=1)
    def measured_pose(enabled):
        calc.use_fused_kernels = enabled
        calc.reset()
        with trace_fusions() as events:
            calc.calculate(atoms, properties=["forces"])
        return [e for e in events if e["workload"].get("operations") == ["indexed_cg"]]

    compile_layers(model, policy=FusionPolicy(dict(format=FORMAT, algebra=True, records=[row])))
    hit, = measured_pose(True)
    assert hit["selected"] and hit["workload"] == event["workload"]
    assert event["workload"]["force_readout"] == "single"
    with md_inference_kernels():
        kept, = run(sample, retained=True, records=[row])
    assert kept["target"] == event["target"] and not kept["selected"]
    assert "force_readout" not in kept["workload"]
    compile_layers(model, policy=FusionPolicy(dict(format=FORMAT, algebra=True, records=[row])))
    assert not any(e["selected"] for e in measured_pose(False))
    with_derivatives = dict(real, cell=real["cell"].requires_grad_(), offsets=real["offsets"].requires_grad_())
    with md_inference_kernels():
        miss, = run(with_derivatives, records=[row])
    assert not miss["selected"] and miss["workload"]["cell_grad"] and miss["workload"]["offsets_grad"]


def test_md_calibration_matches_molecular_ase_and_freezes_only_on_request(tmp_path):
    from pathlib import Path

    from ase import Atoms
    from ase.units import Bohr

    from enerzyme.diagnostics.calibration import main
    from enerzyme.models.mp.fusion import compile_layers
    from enerzyme.models.mp.fusion_cost import FusionPolicy, trace_fusions
    from enerzyme.models.mp.nn.md_kernels import md_kernel_settings
    from enerzyme.tasks.calculator import ASECalculator

    recipe = Path(__file__).resolve().parents[2] / "example/compiler/indexed_channels.yaml"
    source, result = tmp_path / "data.json", tmp_path / "md.json"
    second = deepcopy(WATER)
    second["Ra"][0][0] += .02
    source.write_text(json.dumps([WATER, second]))
    settings = md_kernel_settings()
    assert main(["--recipe", str(recipe), "--mode", "md", "--device", "cpu", "--dtype", "float32",
                 "--algebra", "--repeats", "3", "--dataset", str(source), "--graph-radius", "5",
                 "--test-frames", "1", "--out", str(result)]) == 0
    assert md_kernel_settings() == settings
    report = json.loads(result.read_text())
    assert report["mode"] == "md" and report["records"]
    model = load_model(recipe, init_seed=241, dtype=torch.float32).eval()
    compile_layers(model, policy=FusionPolicy(result))
    calc = ASECalculator(model, device="cpu", dtype=torch.float32, neighbor_list_type="cutoff",
                         neighbor_list_cutoff=5, Bohr_in_R=Bohr)
    assert any(p.requires_grad for p in model.parameters())
    calc.freeze_inference_weights()
    assert not any(p.requires_grad for p in model.parameters())
    with trace_fusions() as events:
        calc.calculate(Atoms(numbers=WATER["Za"], positions=WATER["Ra"]), properties=["forces"])
    for trial in report["records"]:
        assert any(trial["target"] == e["target"] and trial["workload"] == e["workload"] for e in events)
    assert md_kernel_settings() == settings


def test_periodic_calibration_uses_same_stress_objective_on_all_splits(tmp_path):
    import numpy as np
    from pathlib import Path

    from enerzyme.diagnostics.calibration import main
    from enerzyme.models.mp.fusion_cost import FusionPolicy

    recipe = Path(__file__).resolve().parents[2] / "example/compiler/indexed_channels.yaml"
    dataset, output = tmp_path / "cell.npz", tmp_path / "profile.json"
    cells = np.repeat(np.diag([6., 7., 8.])[None], 4, axis=0)
    cells[:, 1, 0] = np.linspace(.3, .5, 4)
    # Atom one enters through an image. Avoid a zero stress-only update.
    xyz = np.array([[[.21, .3, .4], [5.09+.02*i, .31, .41], [1.4, .88, .51]] for i in range(4)])
    np.savez(dataset, R=xyz, z=[6, 8, 1], cell=cells, stress=np.ones_like(cells)*.03)
    args = ["--recipe", str(recipe), "--dataset", str(dataset), "--out", str(output), "--mode", "train",
            "--loss", "stress=.3", "--dtype", "float64", "--algebra", "--edge-frame", "1", "--repeats", "3",
            "--holdout", "2", "--test-frames", "3", "--stress"]
    assert main(args + ["--graph-radius", "5"]) == 0
    result = json.loads(output.read_text())
    FusionPolicy(result)
    assert result["graph_radius"] == 5. and result["stress"] and result["edge_controls"]["stress"]
    assert result["training_loss"]["mean_square"] == {"stress": .3}
    for row in (result["holdout"]["recipe"]["2"], result["independent_test"]["trials"]["3"]):
        assert row["verified"] and row["errors"]["gradients"] > 0 and "stress" in row["abs_error_vs_plain"]
    from enerzyme.diagnostics.numerics import main as diagnose

    diagnostics = tmp_path / "diagnostics.json"
    diagnose(["--recipe", str(recipe), "--dataset", str(dataset), "--out", str(diagnostics), "--graph-radius", "5",
              "--loss", "stress=.3", "--dtype", "float64", "--stress", "--operation", "indexed_cg"])
    probe = json.loads(diagnostics.read_text())
    assert probe["stress"] and probe["training_loss"] == result["training_loss"]
    assert "stress" in probe["comparison"]["errors"]
    for bad in ([], ["--graph-radius", "4.99"], ["--graph-radius", "5", "--train-batch-size", "2"]):
        with pytest.raises(SystemExit):
            main(args + bad)
