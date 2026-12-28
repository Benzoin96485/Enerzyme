"""Reassess a saved inference policy on new inputs without inheriting its verdict."""

import json
import sys

import pytest
import torch

from enerzyme import apply_rotation_precision, assess, compile_rotation_precision
from enerzyme.certification import load_model, molecular_graph
from enerzyme.cli import main
from enerzyme.models.mp.recipe.precision_report import _format, _mixed_input_policy, _prepare, _promoted
from enerzyme.models.mp.rotation_precision import _input_policies


PILOT = dict(Za=[6, 1], Ra=[[0., 0., 0.], [1., .13, -.2]])
HELD_OUT = dict(Za=[6, 8, 1, 1], Ra=[[.11, -.2, .3], [1.2, .8, -.1], [1.8, -.2, .4], [-1.3, .21, .63]])


def test_explicit_fusion_must_survive_precision_replay(monkeypatch):
    from enerzyme.models.mp.fusion import compile_layers
    from enerzyme.models.mp.fusion_cost import FORMAT, FusionPolicy

    profile = dict(format=FORMAT, records=[], expected_calls=100, workspace_bytes=1 << 20)
    net = load_model("schnet", init_seed=24, dtype=torch.float32)
    source = compile_layers(net, policy=FusionPolicy(profile, expected_calls=100, workspace_bytes=1 << 20))
    monkeypatch.setattr("enerzyme.models.mp.rotation_precision._latency",
                        lambda m, *args: [1. if _format(m)[1] == torch.float64 else 2.])
    _, record = compile_rotation_precision(source, PILOT, tolerance={"Fa": .01}, max_local=0,
                                            screen_pairs=1, max_probability=.5, confidence=.8, repeats=1)
    assert record["selected"] == "fp64"
    with pytest.raises(ValueError, match="precision policy removed"):
        assess(net, dataset=HELD_OUT, precision_policy=record, fusion_profile=profile)


@pytest.mark.parametrize("policy", ["fp32_fp64_inputs", "fp32_fp64_geometry"])
def test_policy_replay_scores_only_the_current_graph(tmp_path, monkeypatch, capsys, policy):
    # Make only the latency order deterministic. Keep the actual selection,
    # identity checks, independent validation, and JSON round trip.
    monkeypatch.setattr("enerzyme.models.mp.rotation_precision._latency",
                        lambda net, *args: [1. if _mixed_input_policy(net) == policy else 2.])
    source = load_model("schnet", init_seed=24, dtype=torch.float32)
    _, record = compile_rotation_precision(
        source, PILOT, tolerance={"Fa": .01}, max_local=0, try_fp64_inputs=True, screen_pairs=1,
        max_probability=.5, confidence=.8, repeats=1,
    )
    assert record["status"] == "statistical_pass" and record["selected"] == policy
    config, inputs = tmp_path / "policy.json", tmp_path / "heldout.json"
    config.write_text(json.dumps(record))
    inputs.write_text(json.dumps(HELD_OUT))
    monkeypatch.setattr(sys, "argv", [
        "enerzyme", "assess", "schnet", "--init-seed", "24", "--dtype", "float32",
        "--dataset", str(inputs), "--precision-policy", str(config),
        "--limit", "fp64_Fa=0", "--require-pass", "--json",
    ])
    assert main() == 1
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "fail" and report["exceeded"] == ["fp64_Fa"]
    assert report["precision_policy"]["policy_sha256"] == record["policy_sha256"]
    assert report["precision_policy"]["selected"] == policy
    sample = report["sample"]
    assert sample["policy_graph_matches"] == {"calibration": 0, "holdout": 0}
    assert sample["mode"] == "eval" and not sample["frozen"] and sample["atoms"] == 4
    assert sample["input_dtype"] == "torch.float64" and sample["dtype"] == "torch.float32"
    assert sample["fp64_control"]["input_rounding"] == 0.
    python = assess(source, dataset=HELD_OUT, precision_policy=record, limits={"fp64_Fa": .01})
    assert python["status"] == "pass" and python["metrics"] == report["metrics"]

    target = apply_rotation_precision(source, record)
    control, _ = _promoted(target)
    assert _mixed_input_policy(target) == policy and _mixed_input_policy(control) is None
    graph = molecular_graph(HELD_OUT)
    a, b = (net(_prepare(graph, *_format(net), None)) for net in (target, control))
    assert b["Dij_lr"].dtype == b["E"].dtype == b["Fa"].dtype == torch.float64
    assert a["Dij_lr"].dtype == (torch.float32 if policy == "fp32_fp64_geometry" else torch.float64)
    assert report["metrics"]["fp64_Fa"] == pytest.approx((a["Fa"] - b["Fa"]).norm().item(), rel=1.e-9)
    # The control must decide membership in double precision as well.
    # Casting already-selected rows to double would miss both directions.
    radius = target.pre_sequence[1].cutoff_sr
    near = molecular_graph(dict(Za=[6, 1, 8], Ra=[[0., 0., 0.], [radius - 1.e-8, 0., 0.], [0., .8, 0.]]))
    counts = [len(net(_prepare(near, *_format(net), None))["idx_i_sr"]) for net in (target, control)]
    assert counts == ([2, 4] if policy == "fp32_fp64_geometry" else [4, 4])
    assert not hasattr(source, "precision_input_dtype")
    with pytest.raises(ValueError, match="model tensors"):
        assess("schnet", init_seed=25, dtype=torch.float32, dataset=HELD_OUT, precision_policy=record)


def test_policy_reuse_flags_exact_graphs_even_outside_control_frames(monkeypatch):
    from enerzyme.diagnostics.assessment import _summary

    monkeypatch.setattr("enerzyme.models.mp.rotation_precision._latency", lambda *args: [1.])
    source = load_model("schnet", init_seed=43, dtype=torch.float32)
    _, record = compile_rotation_precision(
        source, PILOT, holdouts=[HELD_OUT], tolerance={"Fa": .01}, max_local=0,
        screen_pairs=1, max_probability=.5, confidence=.8, repeats=1,
    )
    # The row number and labels can change without changing the graph hash.
    # A reversed list is an additional match, never counted as an exact one.
    reordered = dict(PILOT, idx_i=[1, 0], idx_j=[0, 1])
    dataset = [dict(g, E=float(i)) for i, g in enumerate((reordered, PILOT, HELD_OUT, PILOT))]
    opts = dict(dataset=dataset, control_indices=[0], precision_policy=record, limits={"symmetry_Fa": .01})
    first = assess(source, **opts)
    assert first["sample"]["policy_graph_matches"] == {"calibration": 0, "holdout": 0}
    assert first["sample"]["policy_reordered_graph_matches"] == {"calibration": 1, "holdout": 0}
    assert "Additional matches after reordering edges" in _summary(first)
    assert first["status"] == "review" and "precision_policy_overlap" in first["review"]
    report = assess(source, all_frames=True, **opts)
    assert report["sample"]["policy_graph_matches"] == {"calibration": 2, "holdout": 1}
    assert report["sample"]["policy_reordered_graph_matches"] == {"calibration": 1, "holdout": 0}
    assert report["status"] == "review" and "precision_policy_overlap" in report["review"]
    assert report["metrics"]["symmetry_Fa"] == first["metrics"]["symmetry_Fa"]
    assert "calibration 2  holdout 1" in _summary(report)


def test_chained_selection_cannot_drop_earlier_graphs_on_replay():
    source = load_model("schnet", init_seed=43, dtype=torch.float64)
    options = dict(tolerance={"Fa": .01}, max_local=0, allow_downcast=False,
                   screen_pairs=1, max_probability=.5, confidence=.8, repeats=1)
    first, parent = compile_rotation_precision(source, PILOT, holdouts=[HELD_OUT], **options)
    other = dict(PILOT, Ra=[[0., 0., 0.], [1.3, .13, -.2]])
    second, child = compile_rotation_precision(first, other, seed=23, **options)
    parent, child = json.loads(json.dumps([parent, child]))
    assert parent["selected"] == child["selected"] == "original"
    assert "prior_policies" not in parent["design"]
    with pytest.raises(ValueError, match="preceding precision policies"):
        apply_rotation_precision(source, child)
    replay = apply_rotation_precision(apply_rotation_precision(source, parent), child)
    for net in (second, replay):
        report = assess(net, dataset=[PILOT, HELD_OUT], all_frames=True, mode="eval",
                        limits={"rotation_Fa": .01})
        assert report["status"] == "review" and "precision_policy_overlap" in report["review"]
        assert report["sample"]["policy_graph_matches"] == {"calibration": 1, "holdout": 1}


def test_returned_models_remember_selection_inputs_and_rounding(tmp_path, monkeypatch):
    from copy import deepcopy
    from example.compiler.paired import summarize
    from enerzyme.diagnostics.assessment import _summary

    monkeypatch.setattr("enerzyme.models.mp.rotation_precision._latency", lambda *args: [1.])
    original = load_model("schnet", init_seed=43, dtype=torch.float32)
    path = tmp_path / "weights.pt"
    torch.save(original.state_dict(), path)
    source = load_model("schnet", checkpoint=path, dtype=torch.float32)
    selected, record = compile_rotation_precision(
        source, PILOT, holdouts=[HELD_OUT], tolerance={"Fa": .01}, max_local=0, screen_pairs=1,
        max_probability=.5, confidence=.8, repeats=1,
    )
    replay = apply_rotation_precision(source, json.loads(json.dumps(record)))
    assert not hasattr(source, "_certification_policies")
    assert selected.state_dict().keys() == replay.state_dict().keys()
    # Both perturbations survive a raw graph hash and the edge-order check.
    x = torch.tensor(PILOT["Ra"], dtype=torch.float32).double()
    pilot = dict(PILOT, Ra=x, E=1., idx_i=[1, 0], idx_j=[0, 1])
    holdout = dict(HELD_OUT, Ra=torch.tensor(HELD_OUT["Ra"], dtype=torch.float32), E=2.)
    options = dict(dataset=[pilot, holdout], all_frames=True, mode="eval")
    explicit = assess(source, precision_policy=record, **options)
    assert explicit["precision_policy"]["source"] == "replay"
    record["design"]["input_multiset_sha256"].clear()
    for net in (selected, replay):
        report = assess(net, **options)
        assert report["precision_policy"]["source"] == "attached"
        assert report["metrics"] == explicit["metrics"] and "precision_policy_overlap" in report["review"]
        assert not any(report["sample"]["policy_graph_matches"].values())
        assert not any(report["sample"]["policy_reordered_graph_matches"].values())
        assert report["sample"]["policy_input_graph_matches"] == {"calibration": 1, "holdout": 1}
        assert "Additional matches at policy input precision" in _summary(report)
        blocked = summarize([("a", report, report)], ["energy_mae_per_atom"])
        assert "precision" in blocked["incomplete"]["a.candidate"] and not blocked["summary"]
    assert "precision_policy" not in assess(source, **options)
    signed = deepcopy(PILOT)
    signed["Ra"][0][0] = -0.
    assert assess(selected, dataset=signed)["sample"]["policy_input_graph_matches"]["calibration"] == 1
    other = dict(PILOT, Ra=[[0., 0., 0.], [1., .14, -.2]])
    assert "precision_policy_overlap" not in assess(selected, dataset=other)["review"]


@pytest.mark.parametrize("options", [dict(mode="frozen"), dict(mode="train"), dict(mode="md"), dict(stress=True),
                                     dict(reference_device="cpu"), dict(check_batch=True), dict(trajectory="test.npz")])
def test_inference_policy_cannot_silently_change_workload(options):
    with pytest.raises(ValueError, match="precision-policy"):
        assess("schnet", dataset=HELD_OUT, precision_policy={}, **options)


def test_mixed_graph_training_has_an_independent_double_control():
    source = load_model("painn", init_seed=24, dtype=torch.float32)
    for _, net, _ in _input_policies(source):
        r = assess(net, mode="train", dataset=HELD_OUT, limits={"fp64_dL": 0.})
        assert r["exceeded"] == ["fp64_dL"]
        assert r["metrics"]["fp64_dL"] > 0 and r["metrics"]["fp64_repeat_dL"] == 0.
