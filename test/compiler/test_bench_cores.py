"""The performance gate requires complete measurements for matching workloads."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.benchmarks.compiler.bench_cores import _add_fixture_features, _build_fixture_model, _fixture_configuration, compare, run_all


def test_replay_passes_check_late_force_errors_and_charge_misses():
    import torch
    from scripts.benchmarks.architectures.bench_replay import measure_passes

    # Both routes reuse a buffer. The discrepancy appears only on the second pass.
    shared = torch.zeros(2, 3)
    calls = []
    misses = 0

    def run(k, candidate=False):
        nonlocal misses
        trial = len(calls) // 4
        calls.append((candidate, k))
        if candidate and trial and not k:
            misses += 1
            return torch.zeros(1), shared.fill_(0.5)
        return torch.zeros(1), shared.zero_()

    stats = measure_passes(
        {"recipe": run, "fixed": lambda k: run(k, True)}, 2, 2, 2, torch.device("cpu"),
        missed={"fixed": lambda previous: misses > previous},
    )["fixed"]
    assert [flag for flag, _ in calls] == [False, True, True, False, True, False, False, True]
    assert stats["fallback_frames"] == [[], [0]] and stats["hits"] == 3 and stats["misses"] == 1
    assert stats["pass_ms"] == [sum(stats["samples_ms"][i:i + 2]) for i in (0, 2)]
    assert stats["vs_recipe"]["Fa"] == dict(trial=1, frame=0, max_abs=0.5,
                                              scaled_trial=1, scaled_frame=0, max_scaled=0.5)


def test_replay_checks_candidate_against_publisher_directly():
    import torch
    from scripts.benchmarks.architectures.bench_replay import measure_passes

    # Both agree with the recipe separately. Their direct gap exceeds the limit.
    routes = {name: lambda k, e=value: (torch.tensor(e), torch.zeros(1, 3))
              for name, value in (("recipe", 0.), ("upstream", -9.e-5), ("replay", 9.e-5))}
    with pytest.raises(ValueError, match="replay disagrees with upstream in E"):
        measure_passes(routes, 1, 1, 1, torch.device("cpu"), tolerance=1.e-4)


@pytest.mark.parametrize("bad", ["shape", "nan"])
def test_replay_passes_reject_invalid_repeated_outputs(bad):
    import torch
    from scripts.benchmarks.architectures.bench_replay import measure_passes

    good = torch.zeros(1), torch.ones(2, 3)
    fail = torch.zeros(1), torch.ones(3, 2) if bad == "shape" else torch.full((2, 3), torch.nan)
    results = iter([good, fail])
    with pytest.raises(ValueError, match="pass 1, frame 0"):
        measure_passes({"recipe": lambda k: good, "test": lambda k: next(results)},
                       1, 2, 2, torch.device("cpu"))


def test_molecular_trajectory_uses_selected_endpoint_and_rejects_cells(tmp_path):
    import numpy as np
    import torch
    from scripts.benchmarks.architectures.bench_tucip import trajectory

    path = tmp_path / "input.npz"
    xyz = np.arange(18, dtype=float).reshape(3, 2, 3)
    np.savez(path, z=[1, 8], r=xyz)
    batch, x = trajectory(path, "cpu", True)
    torch.testing.assert_close(x, torch.tensor(xyz).float().flip(0))
    assert batch["Za"].tolist() == [1, 8] and batch["N"] == [2]
    torch.testing.assert_close(batch["Ra"], x[0])
    np.savez(path, z=[1, 8], R=xyz, cell=np.eye(3))
    with pytest.raises(ValueError, match="nonperiodic"):
        trajectory(path, "cpu", False)


def test_radius_replay_checks_named_backend_and_distance_prefix():
    from types import SimpleNamespace
    from enerzyme.certification import load_model
    from enerzyme.models.mp.recipe.receivers import MaskedReceivers
    from scripts.benchmarks.architectures.bench_replay import _replay_cutoff

    with pytest.raises(ValueError, match="Distance and RangeSeparation"):
        _replay_cutoff(SimpleNamespace(pre_sequence=[]))
    with pytest.raises(ValueError, match="--block-backend recipe"):
        _replay_cutoff(load_model("painn", init_seed=43))
    model = load_model("painn", init_seed=43, block_backend="recipe")
    assert _replay_cutoff(model) == 5.0
    assert MaskedReceivers(model).regions


@pytest.mark.parametrize("script,options,message", [
    ("bench_replay", ["input.npz", "--models", "painn", "--block-backend", "recipe"], "--source"),
    ("bench_replay", ["input.npz", "--tolerance", "nan"], "--tolerance"),
    ("bench_tucip", ["--k", "0", "--live", "compact"], "--live full"),
    ("bench_tucip", ["--replay"], "--device cuda"),
])
def test_replay_cli_rejects_incompatible_options(script, options, message, monkeypatch, capsys):
    from importlib import import_module

    monkeypatch.setattr(sys, "argv", [script, *options])
    with pytest.raises(SystemExit) as exc:
        import_module("scripts.benchmarks.architectures." + script).main()
    assert exc.value.code == 2 and message in capsys.readouterr().err


def test_tucip_compares_separate_replay_layouts_and_fallbacks(monkeypatch):
    from types import SimpleNamespace
    import torch
    from enerzyme.models.mp import fusion
    from enerzyme.models.tucip import inference
    from scripts.benchmarks.architectures.bench_tucip import compare_inference

    class Model(torch.nn.Module):
        blocks = range(2)

        def forward(self, inputs):
            return dict(E=inputs["Ra"].sum(), Fa=-torch.ones_like(inputs["Ra"]))

    class Replay:
        def __init__(self, model, data, *, kernels, **kwargs):
            self.topology = None, SimpleNamespace(i=range(5 if kernels else 6))
            self.plans = [SimpleNamespace(graph=SimpleNamespace(i=range(n))) for n in (4, 3)] if kernels else []

        def __call__(self, x):
            self.expired = bool(self.plans) and bool(x[0, 0])
            return x.sum(), -torch.ones_like(x)

    monkeypatch.setattr(fusion, "compile_layers", lambda model: model)
    monkeypatch.setattr(inference, "MolecularReplay", Replay)
    args = SimpleNamespace(upstream=False, live=None, replay=True, kernels=True, compare_portable=True,
                           pair_skin=None, skin=0.4, k=1, repeats=2, reverse=False)
    frames = torch.stack([torch.zeros(3, 3), torch.ones(3, 3)])
    data = dict(Ra=frames[0], Za=torch.ones(3, dtype=torch.long))
    result = compare_inference(Model(), data, args, frames)
    setup = result["setup"]
    assert (setup["replay_candidates"], setup["replay_edges"]) == (5, [4, 3])
    assert (setup["portable_candidates"], setup["portable_edges"]) == (6, [6, 6])
    assert setup["replay_kernels_requested"] and not setup["portable_kernels_requested"]
    assert result["routes"]["replay"]["fallback_frames"] == [[1], [1]]
    assert result["routes"]["portable"]["hits"] == 4


def _timings():
    return {"device": "cpu", "mol_batch": {"infer_ms": 10.0, "train_ms": 20.0}}


def test_frozen_benchmark_rejects_a_different_model_checkout(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from scripts.benchmarks.compiler.bench_frozen_compile import run

    monkeypatch.setattr(sys, "path", sys.path.copy())
    with pytest.raises(ValueError, match="Expected to load Enerzyme"):
        run(SimpleNamespace(model_tree=tmp_path))


def test_force_check_requires_matching_tensor_shapes_dtypes_and_finite_values():
    import torch
    from enerzyme.diagnostics.audit.forces import compare_fields

    expected = {"E": torch.ones(2), "Fa": torch.ones(2, 3), "weight": torch.tensor(float("inf"))}
    actual = {"E": torch.ones(2, 1), "Fa": torch.ones(2, 3, dtype=torch.float64), "weight": expected["weight"]}
    errors, changed, failed = compare_fields(expected, actual, atol=1e-5, rtol=1e-5)
    assert failed == ["E", "Fa", "weight"] and not changed
    assert errors["E"]["actual_shape"] == [2, 1] and errors["E"]["reference_shape"] == [2]
    assert errors["Fa"]["actual_dtype"] == "torch.float64" and errors["Fa"]["reference_dtype"] == "torch.float32"
    assert errors["weight"]["max_abs"] is None


@pytest.mark.parametrize("entry", [
    {}, {"error": "timeout"},
    {"device": "cpu", "mol_large": {"infer_ms": 10.0, "train_ms": 20.0}},
    {"device": "cpu", "mol_batch": {"infer_ms": 10.0}},
    {"device": "cpu", "mol_batch": {"infer_ms": float("nan"), "train_ms": 20.0}},
    dict(_timings(), precision="float64"), dict(_timings(), compile=True),
])
def test_compare_rejects_incomplete_or_different_workloads(tmp_path, entry):
    old, new = tmp_path / "before.json", tmp_path / "after.json"
    old.write_text(json.dumps({"schnet": _timings()}))
    new.write_text(json.dumps({"schnet": entry}))
    with pytest.raises(ValueError):
        compare(old, new, 0.03)


def test_compare_checks_each_measurement(tmp_path):
    old, new = tmp_path / "before.json", tmp_path / "after.json"
    old.write_text(json.dumps({"schnet": _timings()}))
    new.write_text(old.read_text())
    assert compare(old, new, 0.03) == []
    entry = _timings()
    entry["mol_batch"]["train_ms"] = 20.8
    new.write_text(json.dumps({"schnet": entry}))
    failures = compare(old, new, 0.03)
    assert [row[:3] for row in failures] == [("schnet", "mol_batch", "train_ms")]


def test_compare_distinguishes_native_and_reference_compilation(tmp_path):
    old, new = tmp_path / "before.json", tmp_path / "after.json"
    record = dict(_timings(), compile=True)
    old.write_text(json.dumps({"schnet": record}))
    record["compile_reference"] = True
    new.write_text(json.dumps({"schnet": record}))
    with pytest.raises(ValueError, match="compile_reference"):
        compare(old, new, 0.03)
    old.write_text(new.read_text())
    assert compare(old, new, 0.03) == []


@pytest.mark.parametrize("before, after", [(17, 18), (17, None), (None, 17)])
def test_compare_requires_matching_parameter_counts(tmp_path, before, after):
    paths = []
    for label, params in (("before", before), ("after", after)):
        path = tmp_path / f"{label}.json"
        record = _timings()
        if params is not None:
            record["params"] = params
        path.write_text(json.dumps({"schnet": record}))
        paths.append(path)
    with pytest.raises(ValueError, match="params"):
        compare(*paths, 0.03)


def test_fixture_retains_shared_architecture_configuration():
    fixture = Path(__file__).parents[1] / "fixtures" / "main_legacy" / "mace_ff04.pt.gz"
    config, digest, state, _ = _fixture_configuration(fixture)
    assert config["architecture"] == "mace"
    assert len(config["layers"]) > 1
    assert config["build_params"]["cutoff_sr"] > 0
    assert len(digest) == 64
    assert "interactions.0.linear_up.weight" in state


def test_fixture_includes_external_atomic_embeddings():
    import torch

    fixture = Path(__file__).parents[1] / "fixtures" / "main_legacy" / "physnet_ff01.pt.gz"
    _, _, _, features = _fixture_configuration(fixture)
    assert set(features) == {"Qa_xTB"}
    assert features["Qa_xTB"].shape == (21,)
    batch = _add_fixture_features({"Za": torch.ones(44)}, features, torch.float64)
    torch.testing.assert_close(batch["Qa_xTB"], features["Qa_xTB"].repeat(3)[:44].double())
    explicit = torch.zeros(44)
    batch["Qa_xTB"] = explicit
    assert _add_fixture_features(batch, features, torch.float32)["Qa_xTB"] is explicit


@pytest.mark.parametrize("name", ["schnet_default", "physnet_ff01", "spookynet_ff02", "mace_ff04"])
def test_trained_benchmark_keeps_original_parameter_names_and_weights(name):
    import torch

    fixture = Path(__file__).parents[1] / "fixtures" / "main_legacy" / f"{name}.pt.gz"
    config, _, state, _ = _fixture_configuration(fixture)
    model, loaded_state, names = _build_fixture_model(config, state, torch.float64)
    assert names.keys() == dict(model.named_parameters()).keys()
    assert len(set(names.values())) == len(names)
    assert loaded_state.keys() == model.state_dict().keys()
    for key, parameter in model.named_parameters():
        torch.testing.assert_close(parameter, state[names[key]].double(), rtol=0, atol=0)


def test_compare_rejects_different_fixture_configs_at_same_parameter_count(tmp_path):
    paths = []
    for label in ("left", "right"):
        path = tmp_path / f"{label}.json"
        record = dict(_timings(), params=7, config_sha256=label)
        path.write_text(json.dumps({"mace": record}))
        paths.append(path)
    with pytest.raises(ValueError, match="config_sha256"):
        compare(*paths, 0.03)


def test_compiled_checkpoint_comparison_requires_cross_branch_weight_gradients(tmp_path):
    import torch
    from scripts.benchmarks.compiler.bench_frozen_compile import compare_main_runs

    measurement = {
        "fixture_kind": "main_trained", "snapshot": "fixture.pt.gz", "snapshot_sha256": "fixture",
        "config_sha256": "config", "compile": True, "torch": "2.13", "precision": "float32",
        "device": "cuda", "device_uuid": "test-card", "params": 1,
        "requested_systems": ["large_2000"], "modes": ["train"], "reps": 5,
        "large_2000": {"train_ms": 10.0, "train_peak_mb": 64.0},
        "numerical": {"large_2000": {"train": {"passed": True}}},
    }
    paths = [tmp_path / (side + ".json") for side in ("base", "new")]
    refs = [tmp_path / (side + ".pt") for side in ("base", "new")]
    values = {"E": torch.tensor([1.0]), "Fa": torch.zeros(1, 3)}
    for path, ref in zip(paths, refs):
        path.write_text(json.dumps({"schnet": measurement}))
        torch.save({("large_2000", "train"): (values, {"w": torch.ones(1)})}, ref)

    def cell():
        return compare_main_runs(paths, refs)["comparisons"]["large_2000"]["train"]

    assert cell()["delta_percent"] == {"ms": 0.0, "peak_MiB": 0.0}
    paths[0].write_text(json.dumps({"schnet": dict(measurement, large_2000={"train_error": "compiler error"})}))
    assert cell()["status"] == "candidate_only_validated"
    assert "delta_percent" not in cell()
    torch.save({("large_2000", "train"): (values, {"other": torch.ones(1)})}, refs[1])
    mismatch = cell()
    assert mismatch["status"] == "cross_native_mismatch"
    assert mismatch["cross_native"]["different_gradient_names"] == ["other", "w"]
    # Equal values must not pass through allclose's broadcasting or dtype conversions.
    torch.save({("large_2000", "train"): (dict(values, E=torch.ones(1, 1)), {"w": torch.ones(1).double()})}, refs[1])
    incompatible = cell()["cross_native"]
    assert not incompatible["passed"]
    assert set(incompatible["incompatible_tensors"]) == {"E", "w"}
    torch.save({("large_2000", "train"): "missing external field"}, refs[1])
    missing = cell()
    assert missing["status"] == "cross_native_unavailable"
    assert missing["native_reference_errors"]["candidate"] == "missing external field"
    paths[1].write_text(json.dumps({"schnet": dict(measurement, torch="other")}))
    with pytest.raises(ValueError, match="different torch"):
        cell()
    paths[1].write_text(json.dumps({"schnet": dict(measurement, device_uuid="second-card")}))
    with pytest.raises(ValueError, match="different device_uuid"):
        cell()
    paths[1].write_text(json.dumps({"schnet": dict(measurement, gate_layout="historical")}))
    with pytest.raises(ValueError, match="different gate_layout"):
        cell()


def test_worker_failure_preserves_completed_measurements(tmp_path, monkeypatch):
    output = 'BENCH_PROGRESS {"bulk_256":{"infer_ms":1.2}}\nBENCH_PROGRESS {"bulk_'

    def run(*args, **kwargs):
        return subprocess.CompletedProcess([], -9, stdout=output, stderr="")

    monkeypatch.setattr(subprocess, "run", run)
    path = tmp_path / "partial.json"
    assert not run_all(["schnet"], path, 5, 2, False, timeout=60, systems="acceptance")
    result = json.loads(path.read_text())["schnet"]
    assert result["bulk_256"] == {"infer_ms": 1.2}
    assert result["error"] == "killed by signal 9"


def test_compare_checks_declared_workload_against_historical_measurements(tmp_path):
    old, new = tmp_path / "old.json", tmp_path / "new.json"
    old.write_text(json.dumps({"schnet": _timings()}))
    new.write_text(json.dumps({"schnet": dict(_timings(), system_set="default")}))
    with pytest.raises(ValueError, match="incomplete default"):
        compare(old, new, 0.03)


def test_cuda_pair_assesses_mirrored_timings_only_after_numerical_parity():
    from scripts.benchmarks.compiler.bench_cuda_pair import assess

    def comparison(base, candidate, status="both_validated"):
        return {"requested_systems": ["bulk_256"], "modes": ["train"], "comparisons": {
            "bulk_256": {"train": {"status": status, "baseline": {"ms": base, "peak_MiB": 100},
                                    "candidate": {"ms": candidate, "peak_MiB": 103}}}}}

    a = comparison(8.0, 8.24)
    b = comparison(12.0, 12.36)
    result = assess([a, b], 3)
    assert result["passed"]
    assert result["cells"]["bulk_256"]["train"]["ms"]["baseline"] == 10.0
    assert not assess([a, b], 2.9)["passed"]
    result = assess([a, comparison(12, 12, "cross_native_mismatch")], 3)
    cell = result["cells"]["bulk_256"]["train"]
    assert not result["passed"] and not cell["numerically_valid"] and "ms" not in cell
