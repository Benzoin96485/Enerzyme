"""Screening, fresh validation, and replay of inference precision choices."""

import json
import sys

import pytest
import torch

from enerzyme import apply_rotation_precision, compile_rotation_precision


class Harmonic(torch.nn.Module):
    def __init__(self, *, fragile=False):
        super().__init__()
        self.spring = torch.nn.Parameter(torch.tensor(1., dtype=torch.float32))
        self.fragile = fragile

    def forward(self, data):
        x = data["Ra"]
        energy = self.spring * x.square().sum()
        if self.fragile and self.spring.dtype == torch.float32:
            energy = energy + 1.e-2*x[:, 0].sum()
        f, = torch.autograd.grad(energy, x)
        return {"E": energy[None], "Fa": -f}


DATA = dict(Za=[1, 1], Ra=[[0., 0., 0.], [1., .13, -.2]])
OPTIONS = dict(tolerance={"E": 1.e-4, "Fa": 1.e-4}, max_probability=.2, confidence=.9, repeats=1)


@pytest.mark.parametrize("backend", ["native", "recipe"])
def test_preserve_graph_precision_through_selection_and_trace(monkeypatch, backend):
    from enerzyme import certify
    from enerzyme.certification import load_model, molecular_graph
    from enerzyme.models.mp.precision_identity import policy_digest
    from enerzyme.models.mp.recipe.precision_report import _format, _prepare

    model = load_model("schnet", init_seed=24, block_backend=backend, dtype=torch.float32)
    monkeypatch.setattr("enerzyme.models.mp.rotation_precision._latency",
                        lambda net, *a: [1. if hasattr(net, "precision_input_dtype") else 2.])
    limits = dict(Fa=.001)
    _, report = compile_rotation_precision(
        model, DATA, tolerance=limits, try_fp64_inputs=True, max_local=0,
        fp64_tolerance={"reverse_Fa": .001}, fp64_mode="trace", max_probability=.5, confidence=.8,
    )
    assert report["selected"] == "fp32_fp64_inputs"
    assert report["selected_model"]["input_dtype"] == "torch.float64"
    assert report["selected_model"]["dtype"] == "torch.float32"
    assert not hasattr(model, "precision_input_dtype")
    net = apply_rotation_precision(model, json.loads(json.dumps(report)))
    for stage in ("identity_drift", "validation"):
        old = json.loads(json.dumps(report))
        selected, = [r for r in old["candidates"] if r["name"] == old["selected"]]
        assert selected[stage]["fp64_control"].pop("cast_rule") == "preserve_fp64_operands"
        old["policy_sha256"] = policy_digest(old)
        with pytest.raises(ValueError, match="mixed-input table cast"):
            apply_rotation_precision(model, old)
    assert _format(net)[1] == torch.float64
    graph = molecular_graph(DATA)
    with pytest.raises(ValueError, match="requires torch.float64 inputs"):
        net(_prepare(graph, *_format(model), None))
    trace = certify(net, DATA, method="trace", split_vjp=True)
    assert trace.metadata["input_dtype"] == "torch.float64"
    assert trace.evidence["output_dtypes"] == {"E": "torch.float64", "Fa": "torch.float64"}
    assert trace.evidence["saved_forward"]["reverse"]["frobenius"] >= 0.
    check = certify(net, DATA, method="risk", tolerance=limits, max_probability=.5)
    assert check.status == "statistical_pass"
    assert check.evidence["candidate"]["input_dtype"] == "torch.float64"
    assert check.evidence["candidate"]["dtype"] == "torch.float32"


def test_mixed_policy_can_end_at_distances_before_an_incompatible_projection(monkeypatch):
    from enerzyme import certify
    from enerzyme.certification import load_model, molecular_graph
    from enerzyme.models.mp.recipe.precision_report import _format, _prepare

    def latency(model, *args):
        return [1. if hasattr(model, "_precision_after_geometry") else 2.]

    monkeypatch.setattr("enerzyme.models.mp.rotation_precision._latency", latency)
    model = load_model("chgnet", init_seed=105, dtype=torch.float32)
    graph = molecular_graph(dict(Za=[1, 6, 8], Ra=[[0., 0., 0.], [1., .13, -.2], [2.1, .4, .18]]))
    _, record = compile_rotation_precision(
        model, graph, tolerance={"Fa": .01}, try_fp64_inputs=True, max_local=0,
        fp64_tolerance={"Fa": .01}, max_probability=.5, confidence=.8,
    )
    assert record["selected"] == "fp32_fp64_geometry"
    policy, = [row for row in record["candidates"] if row["name"] == record["selected"]]
    net = apply_rotation_precision(model, json.loads(json.dumps(record)))
    assert set(net.state_dict()) == set(model.state_dict())
    assert policy["policy"]["boundary"] == "pre_sequence.0"
    assert net._precision_after_geometry.dtype == torch.float32
    assert not hasattr(model, "_precision_after_geometry")
    assert certify(net, graph, method="trace").evidence["output_dtypes"]["Fa"] == "torch.float64"
    batch = _prepare(graph, *_format(net), None)
    batch["offsets"] = batch["offsets"].float()
    with pytest.raises(ValueError, match="offsets"):
        net(batch)
    # Promotion follows the boundary marker on the private copy.
    assert net.double()._precision_after_geometry.dtype == torch.float64


def test_distance_policy_sums_both_coordinate_paths_and_rejects_rewritten_positions():
    from enerzyme.certification import molecular_graph
    from enerzyme.models.layers._base_layer import BaseFFCore
    from enerzyme.models.layers.geometry import DistanceLayer
    from enerzyme.models.layers.gradient import ForceLayer
    from enerzyme.models.mp.rotation_precision import _input_policies

    class PairEnergy(BaseFFCore):
        def __init__(self):
            super().__init__({"Dij", "Ra"}, {"E"})
            self.scale = torch.nn.Parameter(torch.tensor(1., dtype=torch.float32))
            self.build([DistanceLayer(), ForceLayer()])

        def build(self, built_layers):
            distance, force = built_layers
            distance.with_vector_on()
            self.pre_sequence.append(distance)
            self.post_sequence.append(force)

        def get_output(self, Dij, Ra):
            assert Dij.dtype == Ra.dtype == self.scale.dtype
            return {"E": (self.scale * (Dij.sum() + Ra.square().sum())).reshape(1)}

    model = PairEnergy().eval()
    _, mixed, _ = list(_input_policies(model))[-1]
    graph = molecular_graph(DATA)
    x = graph["Ra"].requires_grad_()
    result = mixed(graph)
    assert result["Ra"] is x and graph["Ra"] is x
    assert list(result).index("Dij") < list(result).index("vij")
    delta = x[1] - x[0]
    pair = 2 * delta / delta.norm()
    expected = torch.stack([pair, -pair]) - 2 * x.float().double()
    torch.testing.assert_close(result["Fa"], expected, rtol=1e-14, atol=1e-14)
    model._output_fields.add("Ra")
    assert [name for name, *_ in _input_policies(model)] == ["fp32_fp64_inputs"]


def test_geometry_boundary_preserves_nested_cloud_fields_and_protects_tied_weights():
    from enerzyme import certify
    from enerzyme.certification import molecular_graph
    from enerzyme.models.mp.recipe.precision_report import _format, _prepare
    from enerzyme.models.mp.rotation_precision import _identity, _input_policies
    from ..recipe_models.test_recipe_tucip import tiny

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(175)
        source = tiny(num_layers=1).float().eval()
    original = _identity(source)
    name, mixed, policy = list(_input_policies(source))[-1]
    assert name == "fp32_fp64_geometry" and policy["layer"] == "CloudLiftLayer"
    assert next(mixed.pre_sequence[0].parameters()).dtype == torch.float64
    info = _identity(mixed)
    assert info["dtype"] == info["graph_after_geometry"] == "torch.float32"
    assert info["input_dtype"] == info["geometry_dtype"] == "torch.float64"
    graph = molecular_graph(DATA)
    captured = []
    with mixed.embed.register_forward_pre_hook(lambda _, args: captured.append(args[0]["cloud_lift"])):
        out = mixed(_prepare(graph, *_format(mixed), None))
    assert "cloud_lift" not in out
    h, v, _, centers, _, _, _, sites, *_ = captured[0]
    assert h.dtype == v.dtype == centers.dtype == torch.float32
    assert sites.i.dtype == torch.long
    assert out["Fa"].dtype == torch.float64 and torch.isfinite(out["Fa"]).all()
    trace = certify(mixed, graph, method="trace", split_vjp=True)
    assert trace.status == "estimated"
    assert trace.metadata["graph_after_geometry"] == trace.evidence["dtype"] == "torch.float32"
    assert _identity(source) == original
    source.tied = next(source.pre_sequence[0].parameters())
    assert [name for name, *_ in _input_policies(source)] == ["fp32_fp64_inputs"]


def test_input_candidates_are_opt_in_and_respect_downcast_and_autocast_guards():
    from enerzyme.certification import load_model, molecular_graph
    from enerzyme.models.mp.rotation_precision import _candidates

    model = load_model("schnet", init_seed=2, dtype=torch.float64)
    assert not any(name.startswith("fp32") for name, *_ in _candidates(model, 0, False, True))
    assert not any("input_dtype" in policy for _, _, policy in _candidates(model, 0, True))
    with pytest.raises(ValueError, match="options"):
        compile_rotation_precision(model, DATA, try_fp64_inputs=1, **OPTIONS)
    mixed = next(m for name, m, _ in _candidates(model, 0, True, True) if name == "fp32_fp64_geometry")
    with torch.autocast("cpu"), pytest.raises(ValueError, match="autocast"):
        mixed(molecular_graph(DATA))
    # Recalibrating must remove both markers before considering pure FP32.
    single = next(m for name, m, _ in _candidates(mixed, 0, True) if name == "fp32")
    assert not hasattr(single, "precision_input_dtype")
    assert not hasattr(single, "_precision_after_geometry")


def test_replay_rebuilds_only_the_selected_eligible_policy():
    from unittest.mock import patch

    from enerzyme.certification import load_model
    from enerzyme.models.mp import rotation_precision as policies

    model = load_model("schnet", init_seed=2, dtype=torch.float32)
    design = dict(max_local=4, allow_downcast=True, try_fp64_inputs=True)
    pilot = {name: (dict(name=name, policy=policy), policies._identity(net))
             for name, net, policy in policies._candidates(model, **design)}
    assert {"local_3", "fp32_fp64_geometry", "fp64"} <= pilot.keys()
    for name, (entry, identity) in pilot.items():
        with patch.object(policies, "_copy_model", wraps=policies._copy_model) as copied, \
             patch.object(policies, "_install", wraps=policies._install) as installed:
            restored = policies._retrieve(model, design, entry)
        assert policies._identity(restored) == identity
        assert installed.call_count == int(name.startswith("local_"))
        assert copied.call_count <= (0 if name == "fp64" else 2)

    local = pilot["local_3"][0]
    with pytest.raises(ValueError, match="no longer available"):
        policies._retrieve(model, dict(design, max_local=3), local)
    with pytest.raises(ValueError, match="no longer available"):
        policies._retrieve(model, design, dict(local, policy=pilot["local_0"][0]["policy"]))
    with pytest.raises(ValueError, match="no longer available"):
        policies._retrieve(model, dict(design, try_fp64_inputs=False), pilot["fp32_fp64_geometry"][0])


def test_pilot_survivors_only_and_replay():
    model = Harmonic(fragile=True).eval()
    state = torch.get_rng_state()
    chosen, report = compile_rotation_precision(model, DATA, change_tolerance={"E": .1, "Fa": .1}, **OPTIONS)
    assert torch.equal(state, torch.get_rng_state())
    assert model.spring.dtype == torch.float32 and model.spring.grad is None
    assert report["selected"] == "fp64" and report["status"] == "statistical_pass"
    a, b = report["candidates"]
    assert a["screen"]["failures"] and "validation" not in a
    assert b["screen"]["seed"] != b["validation"]["seed"]
    assert b["validation"]["comparisons"] == 1 and b["validation"]["complete"]
    restored = apply_rotation_precision(model, json.loads(json.dumps(report, allow_nan=False)))
    assert chosen.spring.dtype == restored.spring.dtype == torch.float64
    with torch.no_grad():
        model.spring.add_(.1)
    with pytest.raises(ValueError, match="model tensors"):
        apply_rotation_precision(model, report)


def test_drift_can_veto_a_more_equivariant_model():
    model = Harmonic(fragile=True).eval()
    result, report = compile_rotation_precision(model, DATA, **OPTIONS)
    assert result is not model and result.spring.dtype == torch.float32
    assert report["status"] == "unresolved" and report["selected"] is None
    trial = report["candidates"][-1]["screen"]
    assert trial["exceedances"]["change_Fa"] > 0 and trial["exceedances"]["rotation_Fa"] == 0
    with pytest.raises(ValueError, match="successful"):
        apply_rotation_precision(model, report)


def test_confirmation_uses_holdouts_and_adjusts_all_policies(monkeypatch):
    monkeypatch.setattr("enerzyme.models.mp.rotation_precision._latency",
                        lambda net, *args: [1. if net.spring.dtype == torch.float32 else 2.])
    model = Harmonic(fragile=True).eval()
    # An anisotropic energy term disappears at zero. Only the disjoint
    # nonzero holdout can discard the faster (FP32) candidate here.
    zero = dict(DATA, Ra=[[0., 0., 0.], [0., 0., 0.]])
    result, report = compile_rotation_precision(
        model, zero, holdouts=[DATA], tolerance={"E": 1.e-4}, change_tolerance={"E": .1},
        max_probability=.25, repeats=1, min_latency_gain=.1,
    )
    assert report["selected"] == "fp64" and result.spring.dtype == torch.float64
    assert report["design"]["comparisons"] == 2
    a, b = report["candidates"]
    assert a["screen"]["frames"] == 1 and a["validation"]["frames"] == 2
    assert not a["validation"]["complete"] and a["validation"]["probability_upper"] is None
    assert b["validation"]["alpha"] == pytest.approx(.025)
    assert b["validation"]["pairs"] == 13
    assert b["latency_gain"] == -1.


@pytest.mark.parametrize("gain,expected", [(0., "fp64"), (.05, "original")])
def test_latency_margin_only_changes_order(monkeypatch, gain, expected):
    monkeypatch.setattr("enerzyme.models.mp.rotation_precision._latency",
                        lambda net, *args: [9., 10., 11.] if net.spring.dtype == torch.float32 else [9., 9.9, 10.])
    _, report = compile_rotation_precision(Harmonic().eval(), DATA, min_latency_gain=gain,
                                          **{**OPTIONS, "repeats": 3})
    assert report["selected"] == report["design"]["validation_order"][0] == expected
    assert report["design"]["comparisons"] == 2
    a, b = report["candidates"]
    assert a["median_ms"] == 10. and a["mad_ms"] == 1.
    assert b["median_ms"] == 9.9 and b["latency_gain"] == pytest.approx(.01)
    assert len(b["samples_ms"]) == 3


def test_insufficient_count_or_malformed_budgets_fail_closed():
    model = Harmonic().eval()
    _, report = compile_rotation_precision(model, DATA, pairs=1, **OPTIONS)
    assert report["status"] == "unresolved" and "At least" in report["reason"]
    for opts in [dict(holdouts=[{}]), dict(tolerance={}), dict(screen_pairs=0), dict(seed=2**32), dict(max_probability=1.),
                 dict(change_tolerance={"Fa": 1.}), dict(allow_downcast=1), dict(max_local=-1),
                 dict(min_latency_gain=True), dict(min_latency_gain=float("nan")), dict(min_latency_gain=1)]:
        with pytest.raises(ValueError):
            compile_rotation_precision(model, DATA, **{**OPTIONS, **opts})
    with pytest.raises(ValueError, match="evaluation mode"):
        compile_rotation_precision(model.train(), DATA, **OPTIONS)


def test_cli_budget_check_does_not_search_or_apply_a_policy(tmp_path, monkeypatch, capsys):
    from enerzyme.cli import main

    dataset = tmp_path / "data.json"
    dataset.write_text(json.dumps([DATA, DATA]))
    path = tmp_path / "check.json"
    args = ["enerzyme", "precision", "schnet", "--init-seed", "24", "--dataset", str(dataset),
            "--check-budgets", "--all-frames", "--frame-sampling", "uniform", "--pairs", "8"]
    easy = [*args, "--tolerance", "Fa=.001"]
    monkeypatch.setattr(sys, "argv", [*easy, "--output", str(path), "--json"])
    assert main() == 0
    result = json.loads(path.read_text())
    assert result == json.loads(capsys.readouterr().out)
    assert result["frames"] == [0, 1] and sum(result["pairs_per_frame"]) == 8
    assert result["status"] == "undetermined" and result["seed"] == 23177
    monkeypatch.setattr(sys, "argv", easy)
    assert main() == 0 and "Mean failure probability" in capsys.readouterr().out
    for extra in (["--fp64-tolerance", "Fa=.01"], ["--max-local", "1"], ["--holdout-frames", "1"],
                  ["--output", str(path)], ["--try-fp64-inputs"]):
        monkeypatch.setattr(sys, "argv", [*easy, *extra])
        with pytest.raises(SystemExit, match="2"):
            main()
    monkeypatch.setattr("enerzyme.certification.cli.load_model", lambda *a, **kw: Harmonic(fragile=True).eval())
    monkeypatch.setattr(sys, "argv", [*args, "--tolerance", "Fa=0", "--seed", "97"])
    assert main() == 1 and "statistical_conflict" in capsys.readouterr().out
    monkeypatch.setattr(sys, "argv", [*sys.argv, "--check-at", "1", "--check-at", "4"])
    assert main() == 1 and "Used 4 of 8 pairs" in capsys.readouterr().out
    for flags in ([*easy, "--check-at", "8"], [x for x in sys.argv if x != "--check-budgets"]):
        monkeypatch.setattr(sys, "argv", flags)
        with pytest.raises(SystemExit, match="2"):
            main()


def test_cli_calibrate_and_apply(tmp_path, monkeypatch, capsys):
    from enerzyme.certification import cli
    from enerzyme.cli import main

    dataset = tmp_path / "data.json"
    dataset.write_text(json.dumps([DATA, DATA]))
    policy = tmp_path / "policy.json"
    source = ["schnet", "--init-seed", "24", "--dataset", str(dataset)]
    args = ["enerzyme", "precision", *source, "--holdout-frames", "1", "--tolerance", "Fa=.001",
            "--screen-pairs", "1", "--repeats", "1", "--max-probability", ".5", "--max-local", "2",
            "--min-latency-gain", ".1"]
    reads = []
    frames = cli.frames

    def record(path, selected, *args, **kwargs):
        reads.append(selected)
        return frames(path, selected, *args, **kwargs)

    monkeypatch.setattr(cli, "frames", record)
    monkeypatch.setattr(sys, "argv", [*args, "--output", str(policy)])
    assert main() == 0
    data = json.loads(policy.read_text())
    assert data["frames"] == [0] and data["holdout_frames"] == [1]
    assert reads == [[0, 1]]
    assert data["design"]["min_latency_gain"] == .1
    assert any(row["name"].startswith("local_") for row in data["candidates"])
    assert "Joint exceedance" in capsys.readouterr().out
    monkeypatch.setattr(sys, "argv", [*args, "--frame-sampling", "uniform"])
    assert main() == 0 and "Mean exceedance" in capsys.readouterr().out
    check = ["enerzyme", "certify", *source, "--method", "risk", "--precision-policy", str(policy),
             "--tolerance", "Fa=.001", "--max-probability", ".5", "--seed", "12"]
    monkeypatch.setattr(sys, "argv", check)
    assert main() == 0 and "statistical_pass" in capsys.readouterr().out
    for flags in (["--all-frames"], ["--frames", "1"]):
        monkeypatch.setattr(sys, "argv", [*args, *flags])
        with pytest.raises(SystemExit, match="2"):
            main()


def test_replay_requires_the_same_parameter_gradient_mask():
    from enerzyme.models.mp.precision_identity import policy_digest

    model = Harmonic().eval()
    model.other = torch.nn.Parameter(torch.tensor(1.), requires_grad=False)
    _, report = compile_rotation_precision(model, DATA, **OPTIONS)
    restored = apply_rotation_precision(model, json.loads(json.dumps(report)))
    assert [p.requires_grad for p in restored.parameters()] == [True, False]
    for first, second in ((False, True), (False, False), (True, True)):
        model.spring.requires_grad_(first)
        model.other.requires_grad_(second)
        with pytest.raises(ValueError, match="parameter_grad"):
            apply_rotation_precision(model, report)
    model.other.requires_grad_(False)
    for key in ("source", "selected_model"):
        report[key].pop("parameter_grad")
    report["policy_sha256"] = policy_digest(report)
    with pytest.raises(ValueError, match="parameter_grad"):
        apply_rotation_precision(model, report)


def test_precision_replay_binds_fusion_measurements_and_receiver_schedule():
    from pathlib import Path
    from enerzyme.certification import load_model
    from enerzyme.models.mp.fusion import compile_layers
    from enerzyme.models.mp.fusion_cost import FusionPolicy
    from enerzyme.models.mp.rotation_precision import _identity

    path = Path(__file__).parents[2] / "example/compiler/first_network.yaml"
    model = load_model(path, init_seed=105, dtype=torch.float32)

    def plan(**kwargs):
        return compile_layers(model, policy=FusionPolicy(**kwargs))

    plan(receiver_tile_edges=4)
    graph = dict(Za=[8, 1, 1], Ra=[*DATA["Ra"], [.12, .81, .2]])
    _, report = compile_rotation_precision(model, graph, **OPTIONS, max_local=0)
    apply_rotation_precision(plan(receiver_tile_edges=4), report)
    with pytest.raises(ValueError, match="dispatch_sha256"):
        apply_rotation_precision(plan(receiver_tile_edges=1024), report)

    before = _identity(plan(expected_calls=1))
    assert before != _identity(plan(expected_calls=100))
    skip = dict(target={}, workload=dict(rule="recipe_contractions"), reason="budget")
    veto = dict(format=1, records=[], skipped=[skip])
    assert before != _identity(plan(profile=veto, expected_calls=1))
    row = dict(target={}, workload=skip["workload"], verified=True, first_ms=1.,
               plain_ms=[2.] * 3, candidate_ms=[1.] * 3)
    assert before != _identity(plan(profile=dict(format=1, records=[row]), expected_calls=1))


def test_replay_checks_options_and_completed_evidence():
    from copy import deepcopy
    from torch.nn.attention import SDPBackend, sdpa_kernel

    model = Harmonic().eval()
    _, report = compile_rotation_precision(model, DATA, **OPTIONS)
    assert report["status"] == "statistical_pass"
    with pytest.raises(ValueError, match="Re-run precision selection"):
        apply_rotation_precision(model, dict(report, format="enerzyme.rotation_precision.v1"))
    with pytest.raises(ValueError, match="program"):
        apply_rotation_precision(Harmonic(fragile=True).eval(), report)
    with sdpa_kernel(SDPBackend.MATH), pytest.raises(ValueError, match="target"):
        apply_rotation_precision(model, report)
    with model.register_forward_hook(lambda *args: None):
        with pytest.raises(ValueError, match="hooks"):
            apply_rotation_precision(model, report)
    for mutate in ("thresholds", "counts", "frames", "candidate"):
        altered = deepcopy(report)
        if mutate == "thresholds":
            altered["design"]["thresholds"]["rotation_Fa"] = 1.e-8
        elif mutate == "counts":
            altered["design"]["pairs"] += 10
        elif mutate == "frames":
            altered["design"]["graph_sha256"].pop()
        else:
            row = next(c for c in altered["candidates"] if c["name"] == report["selected"])
            row["validation"]["complete"] = False
        with pytest.raises(ValueError, match="edited"):
            apply_rotation_precision(model, altered)


def test_cuda_policy_binds_kernel_context_and_triton_version(monkeypatch):
    from enerzyme.models.mp import fusion_cost, precision_identity
    from enerzyme.models.mp.nn.md_kernels import md_inference_kernels

    # Exercise the replay guard even on a CPU-only runner.
    monkeypatch.setattr(fusion_cost, "_hardware", lambda device: dict(device="cuda"))
    original = precision_identity._version
    monkeypatch.setattr(precision_identity, "_version", lambda key: "initial" if key == "triton" else original(key))
    model = Harmonic().eval()
    _, report = compile_rotation_precision(model, DATA, **OPTIONS)
    assert report["source"]["target"]["triton"] == "initial"
    with md_inference_kernels(False), pytest.raises(ValueError, match="target"):
        apply_rotation_precision(model, report)
    with md_inference_kernels(True, edge_limit=64), pytest.raises(ValueError, match="target"):
        apply_rotation_precision(model, report)
    apply_rotation_precision(model, report)
    monkeypatch.setattr(precision_identity, "_version", lambda key: "changed")
    with pytest.raises(ValueError, match="target"):
        apply_rotation_precision(model, report)


def test_replay_detects_semantic_change_on_equal_weights():
    from dataclasses import replace

    from enerzyme.certification import load_model
    from enerzyme.models.mp.rotation_precision import _identity

    model = load_model("spinconv", init_seed=105)
    old = _identity(model)
    model.embed.projection = replace(model.embed.projection, angular_smoothing=1.e-4)
    new = _identity(model)
    assert old["tensors_sha256"] == new["tensors_sha256"]
    assert old["options_sha256"] != new["options_sha256"]


def test_uniform_validation_keeps_all_pilot_and_identity_checks(monkeypatch):
    monkeypatch.setattr("enerzyme.models.mp.rotation_precision._latency",
                        lambda net, *args: [1. if net.spring.dtype == torch.float64 else 2.])
    model = Harmonic(fragile=True).eval()
    zero = dict(DATA, Ra=[[0., 0., 0.], [0., 0., 0.]])
    # The FP64 candidate clears a pilot made of zero inputs. A single
    # difficult holdout out of 128 triggers the exact identity check.
    _, report = compile_rotation_precision(
        model, [zero, zero], holdouts=[zero]*125+[DATA],
        frame_sampling="uniform", tolerance={"E": 1.e-4}, change_tolerance={"E": .001},
        max_probability=.25, repeats=1, seed=23,
    )
    original, fp64 = report["candidates"]
    assert report["status"] == "statistical_pass" and report["selected"] == "original"
    assert report["design"]["frame_sampling"] == "uniform"
    assert original["screen"]["frame_pairs"] == 2*report["design"]["screen_pairs"]
    assert original["validation"]["frame_pairs"] == report["design"]["pairs"]
    assert len(original["validation"]["pairs_per_frame"]) == 128
    assert fp64["screen"]["failures"] == 0
    assert not fp64["identity_drift"]["accepted"] and "validation" not in fp64
    apply_rotation_precision(model, json.loads(json.dumps(report, allow_nan=False)))


def test_deterministic_cli_restores_warn_only_after_failure_and_success(tmp_path, monkeypatch):
    from enerzyme.cli import main

    dataset = tmp_path / "data.json"
    dataset.write_text(json.dumps([DATA]))
    policy = tmp_path / "p.json"
    previous = (torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled())
    source = ["schnet", "--init-seed", "24", "--dataset", str(dataset)]
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
        monkeypatch.setattr(sys, "argv", [
            "enerzyme", "precision", *source, "--tolerance", "Fa=.001", "--holdout-frames", "0",
            "--deterministic", "--output", str(policy),
        ])
        with pytest.raises(SystemExit, match="2"):
            main()
        assert torch.is_deterministic_algorithms_warn_only_enabled() and not policy.exists()
        monkeypatch.setattr(sys, "argv", [
            "enerzyme", "precision", *source, "--tolerance", "Fa=.001", "--screen-pairs", "1",
            "--repeats", "1", "--max-probability", ".5", "--max-local", "0",
            "--deterministic", "--output", str(policy),
        ])
        assert main() == 0 and torch.is_deterministic_algorithms_warn_only_enabled()
        report = json.loads(policy.read_text())
        assert report["source"]["target"]["deterministic"] is True
        assert report["source"]["target"]["deterministic_warn_only"] is False
        check = ["enerzyme", "certify", *source, "--method", "sampled", "--pairs", "1",
                 "--precision-policy", str(policy)]
        monkeypatch.setattr(sys, "argv", check)
        with pytest.raises(SystemExit, match="2"):
            main()
        monkeypatch.setattr(sys, "argv", [*check, "--deterministic"])
        assert main() == 0 and torch.is_deterministic_algorithms_warn_only_enabled()
    finally:
        torch.use_deterministic_algorithms(previous[0], warn_only=previous[1])


def test_cli_context_restores_threads_and_determinism_together():
    from enerzyme._execution import execution

    threads = torch.get_num_threads()
    before = torch.are_deterministic_algorithms_enabled()
    with pytest.raises(RuntimeError, match="stop"):
        with execution(True, threads=2 if threads == 1 else 1):
            assert torch.are_deterministic_algorithms_enabled()
            assert not torch.is_deterministic_algorithms_warn_only_enabled()
            assert torch.get_num_threads() != threads
            raise RuntimeError("stop")
    assert torch.get_num_threads() == threads
    assert torch.are_deterministic_algorithms_enabled() == before


def test_replay_tolerates_torchscript_method_cache_only():
    from copy import deepcopy

    from enerzyme.models.mp.rotation_precision import _identity

    class ScriptSpring(Harmonic):
        def __init__(self):
            super().__init__()
            self.power = torch.jit.script(torch.nn.SiLU())

        def forward(self, data):
            x = data["Ra"]
            energy = self.spring * self.power(x.square().sum())
            return dict(E=energy[None], Fa=-torch.autograd.grad(energy, x)[0])

    spring = ScriptSpring().eval()
    clone = deepcopy(spring)
    first = _identity(clone)
    clone.power(torch.ones(1))
    assert _identity(clone) == first
    _, policy = compile_rotation_precision(spring, DATA, **OPTIONS)
    assert policy["status"] == "statistical_pass"
    apply_rotation_precision(ScriptSpring().eval(), json.loads(json.dumps(policy)))
    clone.power.forward = torch.nn.Identity().forward
    with pytest.raises(ValueError, match="overridden"):
        _identity(clone)
