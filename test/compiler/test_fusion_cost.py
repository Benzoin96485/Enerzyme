"""Guarded calibration, device isolation and deployment of layer costs."""

from copy import deepcopy
import json

import pytest
import torch

from enerzyme.models.ff import get_ff_core
from enerzyme.models.mp.calibration import calibrate_layers
from enerzyme.models.mp import fusion
from enerzyme.models.mp.fusion import compile_layers
from enerzyme.models.mp.fusion_cost import FORMAT, FusionPolicy, estimate, target, trace_fusions
from enerzyme.diagnostics.harness import build, make_batch, random_molecules
from ..helpers import perturb_output


def record(event=None, **kwargs):
    if event is None:
        event = dict(target=target("cpu"), workload={"rule": "radial_projection"})
    return dict(
        dict(
            target=event["target"],
            workload=event["workload"],
            verified=True,
            plain_ms=[10, 11, 9, 10],
            candidate_ms=[8, 9, 7, 8],
            first_ms=28.0,
            peak_extra_bytes=10,
        ),
        **kwargs,
    )


def profile(*rows):
    return dict(format=FORMAT, records=list(rows))


def decision(row, calls=11, workspace=0, budget=100, **change):
    policy = FusionPolicy(profile(row), expected_calls=calls, workspace_bytes=budget)
    return policy.decide(row["target"], {**row["workload"], **change}, workspace)[:2]


def test_amortization_memory_and_noise():
    row = record()
    assert estimate(row).break_even_calls == 11
    assert decision(row, 10) == (False, "startup cost")
    assert decision(row) == (True, "measured saving")
    assert decision(row, workspace=101) == (False, "workspace budget")
    assert decision(row, budget=9) == (False, "measured memory budget")
    assert decision(record(verified=False)) == (False, "validation failed")
    assert decision(record(candidate_ms=[11, 12, 1, 2])) == (False, "no consistent saving")
    # Three wins but their dispersion exceeds the median paired gain.
    assert decision(record(candidate_ms=[9.99, 2, 8.99, 12]), calls=100000) == (False, "no consistent saving")
    assert decision(row, dtype="torch.float64") == (False, "unmeasured workload")
    assert FusionPolicy(profile(row, row)).decide(row["target"], row["workload"], 0)[1] == "ambiguous measurements"


def test_scratch_can_exceed_the_extra_peak_when_the_old_path_is_larger():
    row = record(peak_extra_bytes=0, backend_workspace_bytes=80)
    assert decision(row, budget=79) == (False, "measured memory budget")
    assert decision(row, budget=81) == (True, "measured saving")
    with pytest.raises(ValueError, match="backend workspace"):
        FusionPolicy(profile(record(backend_workspace_bytes=-1)))


def test_cpu_profiles_require_matching_dispatch_and_libraries(monkeypatch):
    from enerzyme.models.mp import precision_identity
    from enerzyme.models.mp.nn.md_kernels import channel_product_kernels

    row = record()
    policy = FusionPolicy(profile(row), expected_calls=100)

    def here():
        return policy.decide(target("cpu"), row["workload"], 0)[1]

    assert here() == "measured saving"
    with channel_product_kernels("grouped"):
        assert here() == "target mismatch"
    with monkeypatch.context() as context:
        context.setattr(torch.backends.cpu, "get_cpu_capability", lambda: "other")
        assert here() == "target mismatch"
    for name in ("MKL_CBWR", "OPENBLAS_CORETYPE", "ONEDNN_MAX_CPU_ISA"):
        with monkeypatch.context() as context:
            context.setenv(name, "different")
            assert target("cpu")["cpu_environment"][name] == "different"
            assert here() == "target mismatch"
        assert here() == "measured saving"
    with torch.backends.mkldnn.flags(enabled=not torch.backends.mkldnn.enabled):
        assert here() == "target mismatch"
    original = precision_identity._version
    for library in ("torch-scatter", "e3nn"):
        monkeypatch.setattr(precision_identity, "_version", lambda key: "different" if key == library else original(key))
        assert here() == "target mismatch"


def test_evidence_uses_loaded_sources_even_after_querying_distribution(monkeypatch):
    import sys
    from types import ModuleType
    from enerzyme.models.mp import precision_identity

    # Simulate a checkout on PYTHONPATH with a different wheel installed.
    monkeypatch.setattr(precision_identity, "_distribution_version", lambda package: "wheel")
    for package in ("e3nn", "torch_scatter"):
        monkeypatch.delitem(sys.modules, package, raising=False)
    row = record()
    policy = FusionPolicy(profile(row), expected_calls=100)
    assert precision_identity.runtime()["e3nn"] == row["target"]["e3nn"] == "wheel"
    assert "e3nn" not in sys.modules and "torch_scatter" not in sys.modules
    for module in ("e3nn", "torch_scatter"):
        with monkeypatch.context() as context:
            source = ModuleType(module)
            source.__version__ = "checkout"
            context.setitem(sys.modules, module, source)
            here = target("cpu")
            assert here[module] == precision_identity.runtime()[module.replace("_", "-")] == "checkout"
            assert policy.decide(here, row["workload"], 0)[1] == "target mismatch"
            del source.__version__
            assert target("cpu") == row["target"]


def test_cuda_cost_needs_matching_library_and_execution_settings(monkeypatch):
    from enerzyme.models.mp import fusion_cost, precision_identity
    from enerzyme.models.mp.nn.md_kernels import channel_product_kernels, md_inference_kernels

    # No accelerator required to test the identity used by the lookup.
    monkeypatch.setattr(fusion_cost, "_hardware", lambda device: dict(device="cuda", capability=[8, 0]))
    row = record(target=target("cuda"))
    policy = FusionPolicy(profile(row), expected_calls=100)

    def here():
        return policy.decide(target("cuda"), row["workload"], 0)[1]

    assert here() == "measured saving"
    with md_inference_kernels():
        assert here() == "target mismatch"
    for name in ("mem_efficient_sdp_enabled", "cudnn_sdp_enabled"):
        with monkeypatch.context() as context:
            before = getattr(torch.backends.cuda, name)()
            context.setattr(torch.backends.cuda, name, lambda: not before)
            assert here() == "target mismatch"
    with channel_product_kernels("grouped"):
        assert here() == "target mismatch"
    with monkeypatch.context() as context:
        context.setenv("NVIDIA_TF32_OVERRIDE", "changed")
        assert here() == "target mismatch"
    original = precision_identity._version
    for library in ("triton", "e3nn"):
        monkeypatch.setattr(precision_identity, "_version", lambda key: "different" if key == library else original(key))
        assert here() == "target mismatch"


def test_changed_replay_settings_warn_at_load_without_blocking_reuse(recwarn):
    row = record()
    saved = dict(profile(row), expected_calls=10)
    settings = FusionPolicy(saved, expected_calls=10).replay_settings()
    saved["independent_test"] = dict(status="pass", active=0, batches=2, settings=settings)
    args = row["target"], row["workload"], 0
    assert not FusionPolicy(saved, expected_calls=10).decide(*args)[0]
    assert not recwarn
    with pytest.warns(UserWarning, match="independent test .*expected_calls, workspace_bytes"):
        policy = FusionPolicy(saved, expected_calls=11, workspace_bytes=100)
    for _ in range(2):
        assert policy.decide(*args)[0]
    # Older profiles did not record workspace. Only check known settings.
    del saved["independent_test"]["settings"]
    FusionPolicy(saved, expected_calls=10, workspace_bytes=100)
    assert not recwarn
    with pytest.warns(UserWarning, match="independent test .*expected_calls"):
        FusionPolicy(saved, expected_calls=11)


def test_recipe_shortlist_tracks_program_horizon_and_budget():
    key = dict(rule="recipe_contractions", program="encoder", graph_id="candidate")
    row = record(workload=key)
    policy = FusionPolicy(profile(row), expected_calls=10, workspace_bytes=10)
    assert not policy.recipe_graph_ids("encoder")
    policy.expected_calls = 11
    assert policy.recipe_graph_ids("encoder") == {"candidate"}
    assert not policy.recipe_graph_ids("another")
    policy.workspace_bytes = 9
    assert not policy.recipe_graph_ids("encoder")
    policy._trial = dict(key, graph_id="trial")
    assert set(policy.recipe_graph_ids("encoder")) == {"trial"}
    with trace_fusions():
        assert policy.recipe_graph_ids("encoder") is None
    # A shortlist may contain an ambiguous graph. The full lookup must reject it.
    policy = FusionPolicy(profile(row, row), expected_calls=11)
    assert policy.recipe_graph_ids("encoder") == {"candidate"}
    assert policy.decide(row["target"], key, 0)[1] == "ambiguous measurements"


@pytest.mark.parametrize("route", ["candidate", "reference"])
def test_holdout_rejects_gradient_drift_with_identical_predictions(monkeypatch, route):
    from enerzyme.diagnostics import calibration as cli

    model = build("schnet").double().train()
    data = make_batch(random_molecules(3, [5]), torch.double)
    reference = [0., .01 if route == "reference" else 0., 0.]
    candidate = [0., .01 if route == "candidate" else 0., 0.]
    values = {False: iter(reference), True: iter(candidate)}

    def step(net, *, check=True):
        if check:
            grad = torch.tensor([next(values[net.layer_plan is not None])], dtype=torch.double)
            return 1., 0, ({"E": data["Ra"].sum(), "Fa": data["Ra"]}, {"w": grad})

    monkeypatch.setattr(cli, "_step_timer", lambda *a, **kw: step)
    replay = cli._replay(model, data, FusionPolicy(), repeats=3, tolerance=1e-4)
    assert replay["abs_error_vs_plain"] == {"E": 0.0, "Fa": 0.0}
    assert not replay["verified"]
    assert replay["failures"][route]["step"] == 1
    assert replay["failures"][route]["errors"]["gradients_elementwise"] == pytest.approx(0.01)


@pytest.mark.parametrize("unstable", [False, True])
def test_replay_checks_fp64_independently_of_plain_agreement(monkeypatch, unstable):
    from enerzyme.diagnostics import calibration as cli

    model = build("schnet").float().train()
    data = make_batch(random_molecules(3, [5]), torch.float)
    gold = iter([0., 0., 5e-7 if unstable else 0.])

    def step(net, *, check=True, promote=False):
        if check:
            expected = torch.double if promote else torch.float
            assert next(net.parameters()).dtype == expected
            grad = next(gold) if promote else (0. if unstable else 2e-4)
            return 1., 0, ({"E": data["Ra"].sum().to(expected)}, {"w": torch.tensor([grad], dtype=expected)})

    monkeypatch.setattr(cli, "_step_timer", lambda *a, **kw: step)
    result = cli._replay(model, data, FusionPolicy(), repeats=3, reference="float64", tolerance=1e-4)
    assert not result["verified"] and result["errors"]["gradients_elementwise"] == 0.
    assert result["float64_controls"]["float64_repeat"]["tolerance"] == 1e-8
    if unstable:
        assert list(result["failures"]) == ["float64_repeat"]
        assert result["failures"]["float64_repeat"]["step"] == 2
    else:
        assert set(result["failures"]) == {"plain_vs_float64", "candidate_vs_float64"}
        for item in result["failures"].values():
            assert item["errors"]["gradients_details"]["worst"]["name"] == "w"


def test_joint_replay_vetoes_only_participating_rules():
    from enerzyme.diagnostics.calibration import _guard_replay

    records = [record(workload=dict(rule=name)) for name in ("radial_projection", "recipe_contractions", "other")]
    choices = [dict(item["workload"], selected=i < 2) for i, item in enumerate(records)]
    checks = dict(first=dict(verified=False, choices=choices), second=dict(verified=False, choices=choices[:1]))
    assert _guard_replay(records, checks) == ["first", "second"]
    assert records[0]["failed_replays"] == ["first", "second"]
    assert records[1]["failed_replays"] == ["first"]
    assert [r["verified"] for r in records] == [False, False, True]


def test_failed_recipe_replay_disables_the_runner_up_too():
    from enerzyme.diagnostics.calibration import _guard_replay

    key = dict(rule="recipe_contractions", program="encoder")
    graphs = [record(workload=dict(key, graph_id=name)) for name in ("winner", "runner_up")]
    data = profile(*graphs, record())
    choice = dict(rule="recipe_contractions", selected=True, graph_id="winner")
    checks = {
        "replay": dict(verified=True, choices=[choice]),
        "holdout_seeds.81": dict(verified=False, choices=[dict(choice, selected=False)]),
    }
    assert not _guard_replay(data["records"], checks)
    assert FusionPolicy(data, expected_calls=11).recipe_graph_ids("encoder") == {"winner", "runner_up"}
    checks["holdout_seeds.207"] = dict(verified=False, choices=[choice])
    assert _guard_replay(data["records"], checks) == ["holdout_seeds.207"]
    policy = FusionPolicy(json.loads(json.dumps(data)), expected_calls=11)
    assert not policy.recipe_graph_ids("encoder")
    for row in graphs:
        assert row["failed_replays"] == ["holdout_seeds.207"]
        assert decision(row) == (False, "validation failed")
    assert decision(data["records"][-1]) == (True, "measured saving")


def test_independent_confirmation_constrains_time_and_memory():
    row = record(confirmation={"plain_ms": [10] * 4, "candidate_ms": [9] * 4, "peak_extra_bytes": 30})
    assert estimate(row).saving_ms == 1
    assert decision(row) == (False, "startup cost")
    assert decision(row, calls=50, budget=29) == (False, "measured memory budget")
    assert decision(row, calls=50) == (True, "measured saving")
    row["confirmation"]["candidate_ms"] = [11] * 4
    assert decision(row, calls=50000) == (False, "no consistent saving")
    row["confirmation"] = None
    with pytest.raises(ValueError, match="confirmation"):
        FusionPolicy(profile(row))


@pytest.mark.parametrize(
    "data",
    [
        {"plain_ms": [0] * 4},
        {"first_ms": float("nan")},
        {"first_ms": 0},
        {"first_ms": 10**400},
        {"candidate_ms": [1.0]},
        {"peak_extra_bytes": -1},
        {"verified": "true"},
    ],
)
def test_corrupt_evidence(data):
    with pytest.raises(ValueError):
        FusionPolicy(profile(record(**data)))


@pytest.mark.parametrize(
    "change",
    [
        dict(device="cpu"),
        dict(accelerator="other"),
        dict(multiprocessors=10),
        dict(capability=[8, 0]),
        dict(torch="other"),
        dict(threads=2),
        dict(precision="medium"),
    ],
)
def test_no_performance_transfer_from_another_device(change):
    # A metadata-only fixture exercises the mismatch policy without simulating timings on other hardware.
    device = dict(
        device="cuda",
        accelerator="test target",
        multiprocessors=12,
        capability=[7, 0],
        torch="test",
        threads=1,
        precision="highest",
    )
    row = record(target=device)
    policy = FusionPolicy(profile(row), expected_calls=100)
    assert policy.decide(device, row["workload"], 0)[0]
    assert policy.decide({**device, **change}, row["workload"], 0)[:2] == (False, "target mismatch")


def batch(n=10, device="cpu"):
    data = make_batch(random_molecules(30, [n]), torch.float32)
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in data.items()}


def step(model, data):
    with trace_fusions() as events:
        result = model({**data, "Ra": data["Ra"].detach().requires_grad_()})
    return (result["E"], result["Fa"]), events


def test_configured_plan_uses_final_generated_kernel_owners():
    from enerzyme.models.mp.fusion_cost import program_signature
    from enerzyme.models.presets import default_params

    params, layers = default_params("allegro")
    opts = dict(params, block_backend="recipe", e3nn_codegen="dual")
    data = make_batch(random_molecules(183, [6]), torch.float32)
    net = build("allegro", layers, opts).eval().requires_grad_(False)
    compile_layers(net, policy=FusionPolicy(algebra=True))
    _, events = step(net, data)
    event = next(e for e in events if e["workload"].get("operations") == ["channel_products"])
    settings = dict(profile=profile(record(event)), algebra=True, expected_calls=300)
    configured = build("allegro", layers, dict(opts, fuse_layers=settings)).eval().requires_grad_(False)
    assert configured.layer_plan.signature == program_signature(configured) == net.layer_plan.signature
    _, calls = step(configured, data)
    assert [e["workload"] for e in calls if e["selected"]] == [event["workload"]]


def _indexed_replay():
    from pathlib import Path
    from enerzyme.certification import load_model

    spec = Path(__file__).resolve().parents[2] / "example/compiler/indexed_channels.yaml"
    return load_model(spec, init_seed=1542, dtype=torch.float32)


def _replay_record(net, data, rule, *, legacy=False):
    algebra = rule == "indexed_cg"
    compile_layers(net, policy=FusionPolicy(algebra=algebra))
    _, events = step(net, data)
    row, = (e for e in events if rule in (e["workload"].get("operations") or [e["workload"]["rule"]]))
    key = row["workload"]
    if legacy:
        key.pop("input_dtype" if key["frozen"] else "parameter_grad")
        key["trainable"] = [p.requires_grad for p in net.blocks.parameters()]
    saved = dict(profile(record(row)), algebra=algebra)
    compile_layers(net, policy=FusionPolicy(saved, expected_calls=100))
    return key


def test_exact_shape_miss_skips_backend_probe_but_keeps_rejection_in_traces(monkeypatch):
    from enerzyme.models.mp import fusion_cost

    net = build("schnet").train()
    source, other = batch(6), batch(8)
    key = _replay_record(net, source, "radial_projection")
    calls = []

    def probe(device):
        calls.append(device)
        return target(device)

    monkeypatch.setattr(fusion_cost, "target", probe)
    result = net(dict(other, Ra=other["Ra"].detach().requires_grad_()))
    assert not calls
    with trace_fusions(include_unmeasured=False) as events:
        again = net(dict(other, Ra=other["Ra"].detach().requires_grad_()))
    torch.testing.assert_close(result["Fa"], again["Fa"])
    assert len(calls) == 1 and events[0]["reason"] == "unmeasured workload"
    assert events[0]["workload"]["shape"] != key["shape"]
    net(dict(source, Ra=source["Ra"].detach().requires_grad_()))
    assert len(calls) == 2
    assert any(row["selected"] for row in step(net, source)[1])


@pytest.mark.parametrize("recipe", [True, False])
def test_replay_rechecks_parameters_outside_the_selected_sites(recipe):
    net = (_indexed_replay() if recipe else build("schnet")).train()
    data = batch(6)
    net.pre_sequence.requires_grad_(False)
    key = _replay_record(net, data, "indexed_cg" if recipe else "radial_projection")
    assert key["parameter_grad"] == [p.requires_grad for p in net.parameters()]

    def run():
        net.zero_grad(set_to_none=True)
        (e, f), rows = step(net, data)
        (e.square().mean() + f.square().mean()).backward()
        return [row["workload"] for row in rows if row["selected"]]

    assert run() == [key]
    torch.optim.SGD(net.parameters(), lr=1.e-5).step()
    assert run() == [key]
    net.pre_sequence.requires_grad_(True)
    assert run() == []
    assert any(p.grad is not None for p in net.pre_sequence.parameters())
    net.pre_sequence.requires_grad_(False)
    assert run() == [key]
    net.post_sequence.requires_grad_(False)
    assert run() == []


@pytest.mark.parametrize("training", [True, False])
def test_force_mode_is_live_at_replay(training):
    net, data = build("schnet").train(training), batch(6)
    key = _replay_record(net, data, "radial_projection")
    assert "force_mode_overrides" not in key
    force = net.post_sequence[-1]
    force.train(not training)
    (_, fa), rows = step(net, data)
    assert fa.requires_grad != training
    assert not any(r["selected"] for r in rows)
    assert any(r["workload"].get("force_mode_overrides") for r in rows)
    mixed = _replay_record(net, data, "radial_projection")
    assert mixed != key
    force.train(training)
    assert not any(r["selected"] for r in step(net, data)[1])
    force.train(not training)
    assert any(r["selected"] for r in step(net, data)[1])


def test_detached_force_rejects_force_training_but_allows_energy():
    from enerzyme.diagnostics.assessment import assess
    from enerzyme.diagnostics.numerics import _objective, diagnose
    from enerzyme.models.layers.gradient import ForceLayer
    from enerzyme.models.mp.precision import compile_precision

    net, data = build("schnet").train(), batch(6)
    force = net.post_sequence[-1]
    assert isinstance(force, ForceLayer)
    force.eval()
    # E still supplies gradients and the forward loss stays finite, even
    # though the derivative of the force term was lost.
    with pytest.raises(ValueError, match="ForceLayer"):
        calibrate_layers(net, data)
    with pytest.raises(ValueError, match="ForceLayer"):
        compile_precision(net, data, loss_weights={"Fa": 1.0, "E": 1.0})
    with pytest.raises(ValueError, match="ForceLayer"):
        diagnose(net, data, "radial_projection", loss="forces")
    with pytest.raises(ValueError, match="ForceLayer"):
        assess(net, dataset=[data], mode="train")
    _objective(net, data, "energy", False)
    _objective(net, data, {"E_per_atom": 1.0}, False)
    result = calibrate_layers(net, dict(data, E=torch.zeros(1)), repeats=3, loss_weights={"E": 1.0})
    assert result["reference_repeat_verified"]
    periodic = dict(data, cell=torch.eye(3) * 20, offsets=torch.zeros(len(data["idx_i"]), 3))
    with pytest.raises(ValueError, match="ForceLayer"):
        _objective(net, periodic, {"stress": 1.0}, True)
    force.eval_only = True
    with pytest.raises(ValueError, match="ForceLayer"):
        _objective(net, data, "joint", False)
    force.eval_only = False
    force.train_only = True
    _objective(net, data, "joint", False)
    force.train_only = False
    force.test_only = True
    _objective(net, data, "joint", False)
    force.test_only = False
    force.reset_field_name(Fa="auxiliary_force")
    _objective(net, data, "joint", False)


@pytest.mark.parametrize("frozen", [False, True])
def test_recalibrate_legacy_profiles_without_input_precision_or_parameter_mask(frozen):
    net = _indexed_replay().eval().requires_grad_(not frozen)
    data = batch(6)
    with pytest.warns(UserWarning, match="Recalibrate"):
        key = _replay_record(net, data, "indexed_cg", legacy=True)
    assert net.layer_plan.policy.decide(target("cpu"), key, 0)[:2] == (False, "incomplete calibration key")
    assert not any(r["selected"] for r in step(net, data)[1])


@pytest.mark.parametrize("training", [True, False])
def test_replay_binds_structure_count_without_reading_segment_values(training):
    net = _indexed_replay().train(training).requires_grad_(training)
    packed = make_batch(random_molecules(1542, [6, 3]), torch.float32)
    whole = dict(packed, N=[9], batch_seg=torch.zeros(9, dtype=torch.long), Q=packed["Q"][:1], S=packed["S"][:1])
    key = _replay_record(net, whole, "indexed_cg")
    assert key["structures"] == 1
    assert any(e["selected"] for e in step(net, whole)[1])
    # Same coordinates, topology, atom and edge counts, different readout.
    assert not any(e["selected"] for e in step(net, packed)[1])
    key = _replay_record(net, packed, "indexed_cg")
    assert key["structures"] == 2
    policy = net.layer_plan.policy
    assert any(e["selected"] for e in step(net, dict(packed, N=torch.tensor([6, 3])))[1])
    for n in (9, None):
        _, events = step(net, dict(packed, N=n))
        row, = [e for e in events if e["workload"]["operations"] == ["indexed_cg"]]
        assert row["reason"] == "incomplete calibration key" and not row["selected"]
        assert row["workload"]["structures"] is None
        assert not policy.decide(row["target"], row["workload"], 0)[0]
    old = dict(key)
    del old["structures"]
    with pytest.warns(UserWarning, match="Recalibrate"):
        legacy = FusionPolicy(profile(record(workload=old)), expected_calls=100)
    assert not legacy.decide(target("cpu"), old, 0)[0]
    assert not legacy.decide(target("cpu"), key, 0)[0]


def test_unresolved_segment_count_does_not_create_a_record():
    data = batch(6)
    del data["N"]
    result = calibrate_layers(build("schnet").train(), data, repeats=3)
    assert not result["records"]
    assert {r["reason"] for r in result["skipped"]} == {"incomplete calibration key"}


def test_binding_radial_precision_after_compilation_rebuilds_workload():
    from enerzyme.models.mp.fusion_cost import program_signature
    from enerzyme.models.mp.precision_core import bind_precision_spans

    net, data = _indexed_replay().train(), batch(6)
    key = _replay_record(net, data, "indexed_cg")
    policy = net.layer_plan.policy
    assert [r["workload"] for r in step(net, data)[1] if r["selected"]] == [key]
    bind_precision_spans(net, [["pre_sequence.0.distance", "pre_sequence.1.cutoff", "pre_sequence.2.rbf"]])
    assert net.layer_plan.policy is policy
    assert net.layer_plan.signature == program_signature(net) != key["program"]
    assert not any(r["selected"] for r in step(net, data)[1])


def test_frozen_replay_checks_precision_before_the_edge_tensor():
    from enerzyme.models.mp.rotation_precision import _input_policies

    net = _indexed_replay().eval().requires_grad_(False)
    mixed, = (m for name, m, _ in _input_policies(net) if name == "fp32_fp64_geometry")
    data = batch(6)
    wide = {k: v.double() if torch.is_tensor(v) and v.is_floating_point() else v for k, v in data.items()}
    shifted = dict(data, offsets=torch.zeros(len(data["idx_i"]), 3, dtype=torch.float64))
    differentiate = dict(shifted, offsets=shifted["offsets"].clone().requires_grad_())
    # All paths enter the same FP32 core. The second needs no precision policy.
    cases = [(net, data), (net, wide), (mixed, wide), (net, shifted), (net, differentiate)]
    keys = []
    for i, (source, sample) in enumerate(cases):
        key = _replay_record(source, sample, "indexed_cg")
        keys.append(key)
        policy = source.layer_plan.policy
        for j, (recipient, graph) in enumerate(cases):
            compile_layers(recipient, policy=policy)
            (_, forces), rows = step(recipient, graph)
            assert forces.dtype == graph["Ra"].dtype
            assert [r["workload"] for r in rows if r["selected"]] == ([key] if i == j else [])
    plain, direct, cast, offsets, gradients = keys
    assert plain["input_dtype"] == plain["dtype"] == "torch.float32"
    assert direct == dict(plain, input_dtype="torch.float64")
    assert cast == dict(direct, graph_after_geometry="torch.float32")
    assert offsets == dict(plain, offsets_dtype="torch.float64", offsets_grad=False)
    assert gradients == dict(offsets, offsets_grad=True)


def test_nested_pyg_workload_restores_the_parent_even_on_error():
    from torch_geometric.data import Data
    from enerzyme.models.mp.fusion_cost import _MODEL_INPUTS, workload_inputs

    net, data = _indexed_replay().eval().requires_grad_(False), batch(6)
    key = _replay_record(net, data, "indexed_cg")

    def graph(dtype):
        fields = dict(data, Ra=data["Ra"].detach().to(dtype).requires_grad_())
        fields["batch"] = fields.pop("batch_seg")
        return Data(**fields)

    with trace_fusions(include_unmeasured=False) as rows:
        net(graph(torch.float32))
    assert [r["workload"] for r in rows if r["selected"]] == [key]

    # The same model re-entered under FP32 must see its *own* FP64 input.
    previous = _MODEL_INPUTS.get()
    with workload_inputs(net, data):
        parent = _MODEL_INPUTS.get()
        with trace_fusions(include_unmeasured=False) as rows:
            net(graph(torch.float64))
        assert rows and not any(r["selected"] for r in rows)
        assert all(r["workload"]["input_dtype"] == "torch.float64" for r in rows)
        assert _MODEL_INPUTS.get() is parent
        bad = graph(torch.float64)
        bad.idx_i = torch.full_like(bad.idx_i, len(bad.Ra))
        with pytest.raises(IndexError):
            net(bad)
        assert _MODEL_INPUTS.get() is parent
    assert _MODEL_INPUTS.get() is previous


def test_program_distinguishes_distance_formulas_with_equal_parameter_shapes():
    from enerzyme.models.mp.basis.radial import GaussianBasis
    from enerzyme.models.mp.fusion_cost import program_signature

    def net(flavor):
        return GaussianBasis(32, 5., flavor=flavor, apply_cutoff_fn=False)

    base, other = net("SchNet"), net("spinconv")
    assert list(base.parameters()) == list(other.parameters()) == []
    assert program_signature(base) != program_signature(other)
    assert program_signature(base) != program_signature(GaussianBasis(32, 4., flavor="SchNet", apply_cutoff_fn=False))
    assert program_signature(base.train()) == program_signature(net("SchNet").eval())


@pytest.mark.parametrize("backend, rule", [
    ("native", "radial_projection"), ("recipe", "radial_projection"), ("recipe", "reciprocal_projection"),
])
def test_cpu_projection_profiles_separate_radial_tails_without_changing_the_graph(monkeypatch, backend, rule):
    from enerzyme.models.mp.recipe import basis_linear
    from enerzyme.models.schnet import DEFAULT_BUILD_PARAMS as params, DEFAULT_LAYER_PARAMS as layers

    # With 15 centers over [0, 5] only the first distance produces
    # a subnormal tail. The two directed edges and all tensor shapes agree.
    model = build("schnet", layers[:4] + layers[-2:], dict(params, num_rbf=15, block_backend=backend)).float().eval()
    data = batch(2)
    frames = [dict(data, Ra=torch.tensor([[0., 0., 0.], [d, 0., 0.]], dtype=torch.float32)) for d in (4.8, 4.)]
    algebra = rule == "reciprocal_projection"
    compile_layers(model, policy=FusionPolicy(algebra=algebra))

    def install(row, **opts):
        evidence = dict(profile(row), algebra=algebra)
        compile_layers(model, policy=FusionPolicy(evidence, expected_calls=100, **opts))

    def observe(frame):
        result, calls = step(model, frame)
        return result, next(e for e in calls if rule in e["workload"].get("operations", [e["workload"]["rule"]]))

    baselines, rows = zip(*(observe(frame) for frame in frames))
    a, b = rows
    assert a["workload"]["basis_subnormal"] is True
    assert b["workload"]["basis_subnormal"] is False
    assert a["workload"] == dict(b["workload"], basis_subnormal=True)

    for fit in (a, b):
        install(record(fit))
        for frame, baseline, row in zip(frames, baselines, rows, strict=True):
            actual, trial = observe(frame)
            assert trial["selected"] == (row is fit)
            torch.testing.assert_close(actual, baseline)

    # Old profiles lacking this observation cannot establish a match.
    legacy = deepcopy(record(a))
    del legacy["workload"]["basis_subnormal"]
    install(legacy)
    assert not observe(frames[0])[1]["selected"]
    install(record(a), workspace_bytes=1)
    monkeypatch.setattr(basis_linear, "_scale_range", lambda *a, **k: pytest.fail("over-budget range scan"))
    assert observe(frames[0])[1]["reason"] == "workspace budget"


def test_grouped_projection_profiles_check_each_distinct_basis(monkeypatch):
    from enerzyme.models.mp.recipe import basis_linear
    from enerzyme.models.presets import default_params

    params, layers = default_params("mattersim")
    model = build("mattersim", layers, dict(params, dim_embedding=8, block_backend="recipe")).float().train()
    compile_layers(model, policy=FusionPolicy())
    assert model.layer_plan.projection_fields == ("rbf", "graphormer_rbf")
    data = dict(batch(3), Za=torch.tensor([3, 9, 3]))
    scan = basis_linear._scale_range
    widths = []

    def count(x, *, down):
        widths.append(x.shape[1])
        return scan(x, down=down)

    monkeypatch.setattr(basis_linear, "_scale_range", count)

    def observe(distance):
        ra = torch.tensor([[0., 0., 0.], [distance, 0., 0.], [1., 1., 0.]], dtype=torch.float32)
        widths.clear()
        result, calls = step(model, dict(data, Ra=ra))
        assert sorted(widths) == [9, 16]
        return result, next(e for e in calls if e["workload"].get("operations") == ["radial_projection"])

    # Only the attention basis changes class. A record of the primary
    # Bessel basis alone would match both geometries.
    a, fit = observe(4.8)
    b, other = observe(4.2)
    assert fit["workload"]["basis_subnormal"] == {"rbf": False, "graphormer_rbf": True}
    assert other["workload"] == dict(fit["workload"], basis_subnormal={"rbf": False, "graphormer_rbf": False})
    compile_layers(model, policy=FusionPolicy(profile(record(fit)), expected_calls=100))
    for distance, baseline, expected in [(4.8, a, True), (4.2, b, False)]:
        result, event = observe(distance)
        assert event["selected"] is expected
        torch.testing.assert_close(result, baseline)


def test_projection_profile_roundtrip_and_runtime_rejections(tmp_path, monkeypatch):
    model = build("schnet").eval()
    compile_layers(model, policy=FusionPolicy())
    data = batch()
    plain, events = step(model, data)
    (event,) = events
    assert event["reason"] == "no measurements"
    assert event["flops"] > 0 and event["workspace_bytes"] > 0
    path = tmp_path / "profile.json"
    path.write_text(json.dumps(profile(record(event))))
    _, params, _ = get_ff_core("schnet")
    opts = dict(profile=str(path), expected_calls=100)
    loaded = build("schnet", build_params={**params, "fuse_layers": opts}).eval()
    loaded.load_state_dict(model.state_dict(), strict=True)
    fast, events = step(loaded, data)
    assert events[0]["selected"]
    torch.testing.assert_close(fast, plain)
    assert step(loaded, batch(6))[1][0]["reason"] == "unmeasured workload"
    assert step(loaded.train(), data)[1][0]["reason"] == "unmeasured workload"
    loaded.eval().requires_grad_(False)
    assert step(loaded, data)[1][0]["reason"] == "unmeasured workload"
    loaded.requires_grad_(True)
    calls = []
    first = loaded.blocks[0].message.filter[0]
    with first.register_forward_hook(lambda *args: calls.append(1)):
        value, rows = step(loaded, data)
        assert calls == [1] and not any(r["selected"] for r in rows)
        torch.testing.assert_close(value, plain)
    compile_layers(model, policy=FusionPolicy(**opts, workspace_bytes=1))
    assert step(model, data)[1][0]["reason"] == "workspace budget"
    monkeypatch.setattr(fusion, "project_radial_group", lambda *a, **kw: None)
    fallback, (row,) = step(loaded, data)
    assert not row["selected"] and row["reason"] == "backend declined"
    torch.testing.assert_close(fallback, plain)
    compile_layers(model, enabled=False)
    assert step(model, data)[1] == []


@pytest.mark.parametrize("route", ["candidate", "reference"])
def test_late_training_gradient_drift_cannot_win_a_timing_trial(monkeypatch, route):
    from enerzyme.models.mp import calibration

    call = calibration._force_step
    counts = dict(candidate=0, reference=0)

    def corrupt(net, fields, stress, **kwargs):
        out = call(net, fields, stress, **kwargs)
        name = "candidate" if net.layer_plan.policy._trial is not None else "reference"
        counts[name] += 1
        # Cold, warm, repeat and untimed setup all agree. Only one of
        # the timed loss backwards has a discrepant gradient.
        if name == route and counts[name] == 6:
            next(p.grad for p in net.parameters() if p.grad is not None).flatten()[0] += 100
        return out

    monkeypatch.setattr(calibration, "_force_step", corrupt)
    report = calibrate_layers(build("schnet").train(), batch(8), repeats=3)
    assert not report["records"]
    row, = report["skipped"]
    assert row["reason"] == "timed validation failed"
    assert row["failure"]["route"] == route and row["failure"]["pair"] == 1
    assert row["failure"]["errors"]["gradients_details"]["worst"]["error"] > report["tolerance"]


def test_calibration_preserves_caller_rng_mode_weights_and_gradients():
    model = build("schnet").train()
    data = batch(8)
    data["Ra"] = data["Ra"].detach()
    p = next(p for p in model.parameters() if p.requires_grad)
    p.grad = torch.randn_like(p)
    before = p.grad.clone()
    state = deepcopy(model.state_dict())
    rng = torch.get_rng_state()
    result = calibrate_layers(model, data, repeats=3)
    (row,) = result["records"]
    assert row["verified"] and row["errors"]["gradients"] > 0
    assert row["workload"]["training"] and len(row["candidate_ms"]) == 3
    FusionPolicy(json.loads(json.dumps(result, allow_nan=False)))
    torch.testing.assert_close(torch.get_rng_state(), rng)
    torch.testing.assert_close(model.state_dict(), state)
    torch.testing.assert_close(p.grad, before)
    assert model.training and getattr(model, "layer_plan", None) is None
    assert not data["Ra"].requires_grad
    constrained = calibrate_layers(model, data, workspace_bytes=1, repeats=3)
    assert constrained["workspace_bytes"] == 1 and not constrained["records"]


def test_recheck_against_promoted_weights_and_inputs():
    torch.manual_seed(241)
    model = build("schnet").float().eval()
    result = calibrate_layers(model, batch(8), repeats=3, reference="float64")
    (record,) = result["records"]
    assert record["verified"] and record["errors"]["outputs_scaled"] < 1e-4
    assert result["native_errors"]["E"] > 0
    assert next(model.parameters()).dtype == torch.float32
    with pytest.raises(ValueError, match="reference"):
        calibrate_layers(model, batch(8), reference="fp16")


@pytest.mark.parametrize("arch,rule", [("physnet", "exponential_gaussian"), ("penne", "drude_pairs")])
def test_explain_kernel_candidates(arch, rule):
    candidates = fusion.explain_layers(build(arch))["calibration_candidates"]
    assert rule in candidates.values()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
@pytest.mark.parametrize("arch,rule", [("physnet", "exponential_gaussian"), ("penne", "drude_pairs")])
def test_local_kernels_follow_policy_without_mutating_layers(arch, rule):
    model = compile_layers(build(arch).float().cuda().eval().requires_grad_(False), policy=FusionPolicy())
    data = batch(36, "cuda")
    ref, events = step(model, data)
    (hit,) = [r for r in events if r["workload"]["rule"] == rule]
    assert not hit["selected"]
    tuned = FusionPolicy(profile(record(hit)), expected_calls=100)
    fast, events = step(compile_layers(model, policy=tuned), data)
    assert [r["workload"]["rule"] for r in events if r["selected"]] == [rule], events
    torch.testing.assert_close(fast, ref, rtol=2e-4, atol=2e-3)
    plain, events = step(compile_layers(model, enabled=False), data)
    assert not events
    torch.testing.assert_close(plain, ref, rtol=2e-4, atol=2e-3)
    assert not any(getattr(m, "fused_pairs", False) or getattr(m, "use_fused_rbf", False) for m in model.modules())


@pytest.mark.parametrize("training", [True, False])
def test_default_zero_targets_never_supply_missing_predictions(training):
    from enerzyme.models.mp.calibration import LOSS_FIELDS, _split_labels
    from enerzyme.models.mp.precision import compile_precision

    net = _indexed_replay().train(training)
    assert type(net.post_sequence[-1]).__name__ == "ForceLayer"
    del net.post_sequence[-1]
    data = batch(6)
    data.update(E=torch.zeros(1), E_per_atom=torch.zeros(1), Fa=torch.full_like(data["Ra"], 42.), stress=torch.eye(3))
    fields, terms = _split_labels(data, None)
    assert terms is None and not fields.keys() & set(LOSS_FIELDS)
    for check in (calibrate_layers, compile_precision):
        with pytest.raises(ValueError, match="energy and force outputs"):
            check(net, data, max_variants=1)
    from enerzyme.diagnostics.numerics import conditioning, diagnose

    for check, options in ((diagnose, dict(operation="indexed_cg")), (conditioning, {})):
        with pytest.raises(ValueError, match="energy and force outputs"):
            check(net, data, **options)
    assert data["Fa"].eq(42).all()


@pytest.mark.parametrize("field", ["E", "Fa"])
def test_calibration_cannot_check_only_the_first_structure(field):
    from enerzyme.diagnostics.numerics import diagnose
    from enerzyme.models.mp.precision import compile_precision

    model = _indexed_replay().eval()
    data = make_batch(random_molecules(30, [3, 4]), torch.float32)

    def first(data, out):
        return dict(out, **{field: out[field][:(1 if field == "E" else 3)]})

    perturb_output(model, first)
    for check in (calibrate_layers, compile_precision):
        with pytest.raises(ValueError, match="per atom per member"):
            check(model, data, max_variants=1)
    with pytest.raises(ValueError, match="per atom per member"):
        diagnose(model, data, "indexed_cg")


def test_calibration_validates_loss_on_each_graph_and_at_execution_precision():
    from enerzyme.models.mp.precision import compile_precision

    net = build("schnet").float().train()
    data = batch(6)
    one = dict(data, E=torch.tensor(2.))
    opts = dict(loss_weights={"E": 1.})
    with pytest.raises(ValueError, match="enabled stress"):
        calibrate_layers(net, one, loss_weights={"stress": 1.})
    with pytest.raises(ValueError, match="label tensors"):
        calibrate_layers(net, data, **opts)
    with pytest.raises(ValueError, match="finite"):
        calibrate_layers(net, dict(data, E=torch.tensor(1e50, dtype=torch.double)), **opts)
    with pytest.raises(ValueError, match="matching the Fa"):
        calibrate_layers(net, dict(data, Fa=torch.zeros(3)), loss_weights={"Fa": 1.})
    with pytest.raises(ValueError, match="mean reduction"):
        compile_precision(net, one, loss_reduction="sum", **opts)
    with pytest.raises(ValueError, match="train mode"):
        calibrate_layers(net.eval(), one, **opts)


@pytest.mark.parametrize("kind", ["d3", "d4", "coulomb"])
def test_pair_scores_need_the_exact_measured_layer_and_workspace(kind):
    from enerzyme.models.mp.fusion_cost import workload_inputs

    n = 78
    rng = torch.Generator().manual_seed(3)
    x = torch.rand(n, 3, dtype=torch.double, generator=rng).requires_grad_()
    i, j = torch.randint(n, (2, n * n), generator=rng)
    q = torch.rand(n, 8, dtype=x.dtype, generator=rng).requires_grad_()
    if kind == "d3":
        layer = fusion.GrimmeD3EnergyLayer(learnable=False)
    elif kind == "d4":
        layer = fusion.GrimmeD4EnergyLayer()
    else:
        layer = fusion.WeightedCoulombEnergyLayer(pairs="directed", layer_weights=[.125] * 8)
    field = "E_coul_a" if kind == "coulomb" else "E_disp_a"
    net = torch.nn.Module()
    net.test_mode = False
    net.post_sequence = torch.nn.ModuleList([layer.double()])

    def run(policy, *, types=3, count=len(i)):
        net.layer_plan = fusion.LayerPlan(None, (), (), (), (), policy)
        a, b = i[:count], j[:count]
        d = (x[a] - x[b] + x.new_tensor([1., 2., 3.])).norm(dim=1)
        state = dict(Ra=x, Za=torch.arange(n) % types + 1, Qa=q[:, 0], charge_channels=q, Dij_lr=d,
                     idx_i=a, idx_j=b)
        with workload_inputs(net, state), trace_fusions() as events:
            e = net.layer_plan.invoke(net, layer, state)[field]
        dx, = torch.autograd.grad(e.sum(), x, create_graph=True)
        grads = torch.autograd.grad(dx.square().sum(), (x, q), allow_unused=True)
        return (e, dx, grads), events

    reference, events = run(None)
    assert not events
    assert not run(FusionPolicy())[1]
    values, (event,) = run(FusionPolicy(algebra=True))
    torch.testing.assert_close(values, reference, rtol=0, atol=0)
    assert not event["selected"] and event["workload"]["rule"] == "dense_pair_scores"
    assert event["workload"]["position"] == "post_sequence.0"
    assert len(event["workload"]["shape"]) == (2 if kind == "coulomb" else 3)
    document = dict(profile(record(event)), algebra=True)
    budget = event["workspace_bytes"]
    policy = FusionPolicy(document, expected_calls=100, workspace_bytes=budget)
    values, (hit,) = run(policy)
    assert hit["selected"]
    torch.testing.assert_close(values, reference, rtol=1e-10, atol=1e-12)
    assert not run(policy, count=len(i)-1)[1][0]["selected"]
    if kind != "coulomb":
        assert not run(policy, types=2)[1][0]["selected"]
    smaller = FusionPolicy(document, expected_calls=100, workspace_bytes=budget-1)
    assert run(smaller)[1][0]["reason"] == "workspace budget"
    with layer.register_forward_hook(lambda *args: None):
        assert not run(policy)[1]
