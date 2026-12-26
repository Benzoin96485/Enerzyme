"""Detect graph reuse across neighbor-list backends without reordering model inputs."""

import json
from copy import deepcopy

import pytest
import torch

from enerzyme import apply_rotation_precision, assess, compile_rotation_precision
from enerzyme.certification import load_model, molecular_graph
from enerzyme.certification.inputs import edge_multiset_digest, tensor_digest
from enerzyme.diagnostics.assessment import _summary
from enerzyme.models.mp.precision_identity import policy_digest


WATER = dict(Za=[1, 8, 1], Ra=[[.83, .3, .12], [.1, .3, .15], [-.17, .7, .9]])
EDGES = ("idx_i", "idx_j", "offsets")


def _permute(graph, rows):
    return dict(graph, **{k: graph[k][rows] for k in EDGES})


def _ordered(graph):
    return tensor_digest((k, t) for k, t in graph.items() if torch.is_tensor(t))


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


def test_policy_evidence_survives_json_and_rejects_incomplete_v3(monkeypatch):
    monkeypatch.setattr("enerzyme.models.mp.rotation_precision._latency", lambda *args: [1.])
    source = load_model("schnet", init_seed=43, dtype=torch.float32)
    graph = molecular_graph(dict(WATER, Q=1))
    reordered = _permute(graph, [5, 2, 4, 0, 3, 1])
    _, policy = compile_rotation_precision(
        source, WATER, holdouts=[graph], tolerance={"Fa": .01}, max_local=0,
        screen_pairs=1, max_probability=.5, confidence=.8, repeats=1,
    )
    policy = json.loads(json.dumps(policy))
    assert policy["format"] == "enerzyme.rotation_precision.v3"
    assert policy["design"]["graph_sha256"] == [_ordered(molecular_graph(WATER)), _ordered(graph)]
    opts = dict(dataset=reordered, limits={"symmetry_Fa": .01})
    report = assess(source, precision_policy=policy, **opts)
    assert report["sample"]["policy_reordered_graph_matches"] == {"calibration": 0, "holdout": 1}
    assert "precision_policy_overlap" in report["review"]

    legacy = deepcopy(policy)
    legacy["format"] = "enerzyme.rotation_precision.v2"
    del legacy["design"]["edge_multiset_sha256"]
    legacy["policy_sha256"] = policy_digest(legacy)
    old = assess(source, precision_policy=legacy, **opts)
    assert "policy_reordered_graph_matches" not in old["sample"]
    assert "edge orders can hide overlap" in _summary(old)
    assert "precision_policy_overlap" not in old["review"]
    assert old["sample"]["graphs_sha256"] == report["sample"]["graphs_sha256"]
    assert old["metrics"] == report["metrics"]
    assert "precision_policy_overlap" in assess(source, precision_policy=legacy, dataset=graph)["review"]

    for key, value in (("graph_sha256", []), ("edge_multiset_sha256", None),
                       ("edge_multiset_sha256", ["!" * 64] * 2), ("input_multiset_sha256", []),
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
    for bad in ([], ["--graph-radius", "4.99"], ["--graph-radius", "5", "--train-batch-size", "2"]):
        with pytest.raises(SystemExit):
            main(args + bad)
