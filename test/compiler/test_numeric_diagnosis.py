"""Numerical controls are isolated from calibration and dispatch."""

import json
from pathlib import Path

import pytest
import torch

from enerzyme.models.mp.recipe import load_recipe
from enerzyme.diagnostics.harness import make_batch, random_molecules
from enerzyme.diagnostics.numerics import _select, compare, conditioning, diagnose
from ..helpers import perturb_output
from ..recipes.test_recipe import HERE, full_model


def test_cpu_observation_owns_the_preceding_values():
    from enerzyme.models.mp.calibration import _snapshot

    model = torch.nn.Linear(1, 2)
    out = {"E": torch.ones(2)}
    model.bias.grad = torch.ones(2)
    values, grads = _snapshot(model, out)
    model.bias.grad.zero_()
    out["E"].zero_()
    assert values["E"].eq(1).all() and grads["bias"].eq(1).all()


def test_training_control_keeps_rebuilt_tables_at_the_stored_values(channel_mixing):
    from enerzyme.models.mp.precision_tables import _control_double

    class Rebuilding(torch.nn.Linear):
        def forward(self, batch):
            return dict(E=self.table, Fa=batch["Ra"])

        def _apply(self, fn, recurse=True):
            super()._apply(fn, recurse)
            self.table = torch.tensor([1. / 3], dtype=self.weight.dtype)
            return self

    net = Rebuilding(1, 1)
    net.register_buffer("table", torch.tensor([1. / 3], dtype=torch.float), persistent=False)
    high, restored, _ = _control_double(net)
    assert restored == ["table"]
    assert high.table.item() == net.table.item() != 1. / 3
    assert high.training and high.weight.dtype == high.table.dtype == torch.double
    model, batch = channel_mixing
    model.add_module("extra", net)
    result = diagnose(model, batch, "project_uvw", fp64_anchor=True)
    assert "extra.table" in result["float64_controls"]["restored"]
    with pytest.raises(ValueError, match="per atom per member"):
        conditioning(net.eval(), batch)  # a single energy for three molecules
    single = make_batch(random_molecules(31, [4]), torch.float32)
    assert conditioning(net.eval(), single)["outputs"]["E"]["norm"] == net.table.item()


def test_locate_small_gradient_hidden_by_tensor_peak():
    a = torch.tensor([[1e6, 0.01], [0.0, 0.0]])
    b = torch.tensor([[1e6, -0.01], [0.0, 1e-7]])
    result = compare(({}, {"w": a}), ({}, {"w": b}), 1e-4)
    assert result["errors"]["gradients_scaled"] < 1e-4
    assert not result["verified"]
    details = result["gradients"]
    assert details["elements"] == 4
    assert details["outside"] == details["sign_changes_outside"] == 1
    assert details["relative_l2"] == pytest.approx(2e-8)
    assert details["worst"]["name"] == "w" and details["worst"]["index"] == 1
    assert details["worst"]["error"] == result["errors"]["gradients_elementwise"]


@pytest.mark.parametrize(
    "bad", [{}, {"w": torch.tensor(float("nan"))}, {"w": torch.ones(2)}]
)
def test_invalid_snapshots_are_not_comparable(bad):
    result = compare(({}, {"w": torch.ones(())}), ({}, bad), 1e-4)
    assert not result["verified"] and "reason" in result["errors"]
    assert "gradients" not in result
    json.dumps(result, allow_nan=False)


def test_isolated_rule():
    def event(*ops, site=0):
        return {
            "workload": dict(
                rule="recipe_contractions", operations=list(ops), site=site
            )
        }

    with pytest.raises(ValueError, match="no isolated"):
        _select([event("a", "b")], "a")
    with pytest.raises(ValueError, match="ambiguous"):
        _select([event("a"), event("a", site=2)], "a")
    largest = event("a", "a")
    with pytest.raises(ValueError, match="one operation"):
        _select([largest], "a", graph_id="x")
    joint = event("a", "b")
    joint["workload"]["graph_id"] = "x"
    assert _select([largest, joint], None, graph_id="x") == joint["workload"]
    alternate = dict(joint, workload=dict(joint["workload"], site=4))
    with pytest.raises(ValueError, match="ambiguous"):
        _select([joint, alternate], None, graph_id="x")
    assert (
        _select([event("a"), largest, event("a", "a", "b")], "a") == largest["workload"]
    )


@pytest.fixture
def channel_mixing():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        model = (
            full_model(load_recipe(HERE / "channel_mixing.yaml"), True).float().train()
        )
    batch = make_batch(random_molecules(31, [4, 3, 1]), torch.float32)
    batch["Ra"] = batch["Ra"].detach()
    return model, batch


def test_mixed_geometry_anchor_keeps_double_coordinates(channel_mixing):
    from enerzyme.models.mp.rotation_precision import _input_policies

    model, batch = channel_mixing
    wide = {k: v.double() if torch.is_tensor(v) and v.is_floating_point() else v for k, v in batch.items()}
    wide["Ra"][0, 0] += 1e-11
    name, mixed, _ = next(_input_policies(model.eval(), selected="fp32_fp64_geometry"))
    mixed.train()
    result = diagnose(mixed, wide, "project_uvw", fp64_anchor=True)
    assert result["input_policy"] == name
    assert result["dtype"] == "torch.float64" and result["tolerance"] == 1e-8
    assert result["float64_controls"]["verified"]
    assert result["against_fp64"]["reference"]["errors"]["outputs_elementwise"] > 0
    assert any(t.dtype == torch.float32 for t in mixed.parameters())
    assert not torch.equal(wide["Ra"], wide["Ra"].float().double())
    with pytest.raises(ValueError, match="explicit mixed"):
        diagnose(mixed.double(), wide, "project_uvw", fp64_anchor=True)


def test_output_contract_allows_packed_ensembles_and_checks_precision():
    from enerzyme.models.layers.gradient import energy_force_outputs

    data = make_batch(random_molecules(31, [4, 3]), torch.float32)
    shape = data["Ra"].shape
    good = {"E": torch.ones(2, 3), "Fa": torch.ones(*shape, 3)}
    for counts in ([4, 3], 7, None):
        energy_force_outputs(good, shape, counts, segment=data["batch_seg"])
    with pytest.raises(ValueError, match="per atom per member"):
        energy_force_outputs(dict(good, Fa=good["Fa"][..., :1]), shape, data["N"])
    with pytest.raises(ValueError, match="floating-point"):
        energy_force_outputs(dict(good, E=good["E"].int()), shape, data["N"])


def test_training_diagnosis_cannot_use_an_inference_only_reduction(channel_mixing):
    model, batch = channel_mixing
    model.test_mode = True
    for check, args in ((conditioning, ()), (diagnose, ("project_uvw",))):
        with pytest.raises(ValueError, match="test_mode=False"):
            check(model, batch, *args)


def test_recipe_diagnostics_preserve_model_batch_and_rng(channel_mixing):
    model, batch = channel_mixing
    plan = getattr(model, "layer_plan", None)
    params = list(model.parameters())
    params[0].grad = torch.ones_like(params[0])
    rng = torch.random.get_rng_state()
    result = diagnose(model, batch, "project_uvw", fp64_anchor=True)
    assert result["comparison"]["verified"]
    assert result["comparison"]["gradients"]["elements"] > 0
    for arm in ("reference", "candidate"):
        assert result[arm + "_repeats"][0]["verified"]
        assert arm in result["first_to_warm"]
        assert result["warm_repeat"][arm]["verified"]
        assert result["against_fp64"][arm]["verified"]
    assert result["float64_controls"]["verified"]
    assert result["paired_repeats"][0]["verified"]
    assert result["loss"] == "joint"
    json.dumps(result, allow_nan=False)
    assert torch.equal(rng, torch.random.get_rng_state())
    assert not batch["Ra"].requires_grad
    assert model.training and getattr(model, "layer_plan", None) is plan
    assert torch.equal(params[0].grad, torch.ones_like(params[0]))
    assert all(p.grad is None for p in params[1:])


def test_energy_bias_cannot_validate_force_training_or_a_nonfinite_loss(channel_mixing):
    model, batch = channel_mixing
    model.requires_grad_(False)
    bias = model.post_sequence[0].head[1].bias.requires_grad_(True)
    joint = diagnose(model, batch, "project_uvw")
    assert joint["comparison"]["verified"]
    assert "Combined loss only" in joint["gradient_scope"]
    for loss, reason in (("forces", "no parameter gradients"), ("energy", "nonfinite")):
        if loss == "energy":
            # The squared loss overflows while its bias gradient is representable.
            with torch.no_grad():
                bias.fill_(1e20)
        result = diagnose(model, batch, "project_uvw", loss=loss, fp64_anchor=True)
        for check in (result["comparison"], result["paired_repeats"][0],
                      *result["against_fp64"].values()):
            assert not check["verified"] and reason in check["errors"]["reason"]
        json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("drifting_call", [1, 3])
def test_fp64_anchor_requires_stable_repeats_without_extra_passes(
    monkeypatch, channel_mixing, drifting_call
):
    from enerzyme.diagnostics import numerics

    model, batch = channel_mixing
    model.eval().requires_grad_(False)
    snapshot = numerics._snapshot
    calls = 0

    def drift(net, out):
        nonlocal calls
        if out["E"].dtype == torch.double:
            calls += 1
            if calls == drifting_call:
                out = dict(out, E=out["E"] + 5e-7 * (1 + out["E"].abs()))
        return snapshot(net, out)

    monkeypatch.setattr(numerics, "_snapshot", drift)
    result = diagnose(model, batch, "project_uvw", fp64_anchor=True)
    assert calls == 3 and result["comparison"]["verified"]
    controls = result["float64_controls"]
    assert not controls["verified"] and controls["tolerance"] == 1e-8
    assert controls["first_to_warm"]["verified"] == (drifting_call != 1)
    assert controls["warm_repeat"]["verified"] == (drifting_call != 3)
    for check in result["against_fp64"].values():
        assert not check["verified"] and check["outputs"]["outside"] == 0
        assert check["errors"]["reason"] == "unstable float64 reference"


@pytest.mark.parametrize(
    "arm,reason",
    [
        ("trial", "unstable candidate"),
        ("float64", "unstable float64 reference"),
    ],
)
def test_unstable_repeats_reject_an_initially_matching_trial(monkeypatch, arm, reason):
    from enerzyme.models.mp import calibration
    from enerzyme.diagnostics.harness import build

    batch = make_batch(random_molecules(30, [8]), torch.float32)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(241)
        model = build("schnet").float().eval()
    original = calibration._snapshot
    count = 0

    def drift(net, out):
        nonlocal count
        plan = getattr(net, "layer_plan", None)
        trial = plan is not None and plan.policy._trial is not None
        if (arm == "trial" and trial) or (
            arm == "float64" and out["E"].dtype == torch.double
        ):
            count += 1
            if count == 3:
                out = dict(out, E=out["E"] + (5e-7 * (1 + out["E"].abs()) if arm == "float64" else 1.0))
        return original(net, out)

    monkeypatch.setattr(calibration, "_snapshot", drift)
    report = calibration.calibrate_layers(model, batch, repeats=3, reference="float64")
    assert report["reference_repeat_verified"] and report["native_verified"]
    assert not report["records"]
    (row,) = report["skipped"]
    assert row["reason"] == reason
    assert report["float64_controls"]["tolerance"] == 1e-8
    control = (
        row["candidate_controls"] if arm == "trial" else report["float64_controls"]
    )
    assert (
        control["first_to_warm"]["verified"] and not control["warm_repeat"]["verified"]
    )
    assert control["warm_repeat"]["errors"]["outputs_details"]["worst"]["name"] == "E"
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize("static", [True, False])
def test_supervised_diagnosis_replays_the_calibration_control(tmp_path, static):
    from enerzyme.diagnostics import calibration, numerics

    root = Path(__file__).resolve().parents[2]
    spec = load_recipe(root / "enerzyme/config/recipes/species_filter.yaml")
    spec.update(channels=8, num_rbf=5)
    params = dict(recipe=spec, max_Za=94, cutoff_sr=5., dim_embedding=8, num_rbf=5, fuse_layers=static)
    entry = dict(architecture="recipe", build_params=params)
    config, dataset, output = (tmp_path / p for p in ("config.json", "poses.json", "out.json"))
    config.write_text(json.dumps(dict(Modelhub=dict(internal_FFs=dict(FF01=entry)))))
    pose = dict(Za=[1, 8, 1], Ra=[[0., 0., 0.], [1., .1, 0.], [.7, .6, 0.]],
                E=2., Fa=[[.2, -.3, .4]] * 3)
    dataset.write_text(json.dumps([pose, dict(pose, E=.4)]))
    args = ["--config", str(config), "--dataset", str(dataset), "--dtype", "float32", "--out", str(output),
            "--max-variants", "8", "--loss", "E_per_atom=.2", "--loss", "Fa=1", "--energy-shift", "1",
            "--energy-scale", "2", "--train-batch-size", "2"]
    calibration.main([*args, "--mode", "train", "--algebra", "--repeats", "3"])
    profile = json.loads(output.read_text())
    for op in ("gather_weighted_sum", "factor_sum"):
        row, = (r for r in profile["records"] if r["workload"].get("operations") == [op])
        numerics.main([*args, "--operation", op, "--fp64-anchor"])
        probe = json.loads(output.read_text())
        assert probe["keep_recipe"] is static and probe["training_loss"] == profile["training_loss"]
        assert probe["sites"] == row["workload"]["sites"]
        assert probe["workload"] == row["workload"]
        assert probe["batch_sha256"] == profile["batch_sha256"]
        assert probe["float64_controls"]["verified"]
        for field in ("outputs_elementwise", "gradients_elementwise"):
            assert probe["comparison"]["errors"][field] == row["errors"][field]

    # A joint program is a distinct comparison, even at one shared block.
    joint, = (r for r in profile["records"] if len(r["workload"].get("operations", ())) == 2)
    graph_id = joint["workload"]["graph_id"]
    numerics.main([*args, "--graph-id", graph_id])
    probe = json.loads(output.read_text())
    assert probe["operation"] is None and probe["workload"] == joint["workload"]
    assert probe["comparison"]["errors"] == joint["warm_comparison"]["errors"]
    with pytest.raises(ValueError, match="graph_id"):
        numerics.main([*args, "--graph-id", graph_id[:12]])
    dataset.write_text(json.dumps([pose, dict(pose, E=.5)]))
    numerics.main([*args, "--graph-id", graph_id, "--fp64-anchor", "--tolerance", "1e-10"])
    changed = json.loads(output.read_text())
    assert changed["tolerance"] == changed["float64_controls"]["tolerance"] == 1e-10
    assert changed["search_strategy"] == profile["search_strategy"]
    assert changed["workload"] == probe["workload"] and changed["batch_sha256"] != probe["batch_sha256"]


@pytest.mark.parametrize("field", ["E", "Fa"])
def test_conditioning_cannot_widen_a_rounded_response(channel_mixing, field):
    model, batch = channel_mixing

    def round_output(data, result):
        return dict(result, **{field: result[field].float()})

    perturb_output(model, round_output)
    with pytest.raises(ValueError, match="requires FP64"):
        conditioning(model.eval(), batch)


def test_coordinate_response_isolated_and_reproducible():
    from enerzyme.diagnostics.harness import build

    batch = make_batch(random_molecules(25, [6]), torch.float32)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(241)
        model = build("schnet").float().train()
    initial = batch["Ra"].detach().clone()
    rng = torch.random.get_rng_state()
    report = conditioning(model, batch, direction_seed=3)
    assert 0 < report["input_relative_l2"] < 2e-7
    assert len(report["blocks"]) == len(model.schedule)
    assert report["outputs"]["Fa"]["amplification"] > 0
    assert "_training_loss" not in report["outputs"]
    assert (
        report["gradients"]["relative_l2"] > report["repeat_gradients"]["relative_l2"]
    )
    assert next(model.parameters()).dtype == torch.float32
    assert torch.equal(initial, batch["Ra"]) and torch.equal(
        rng, torch.random.get_rng_state()
    )
    assert all(p.grad is None for p in model.parameters())
    json.dumps(report, allow_nan=False)
