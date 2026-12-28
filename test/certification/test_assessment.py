"""One fixed new recipe, local failures, deployment controls and measured budgets."""

from copy import deepcopy
import json
from pathlib import Path
import sys
import weakref

import numpy as np
import pytest
import torch
import yaml

from enerzyme import assess, certify
from enerzyme.certification import load_model, molecular_graph
from enerzyme.cli import main
from enerzyme.diagnostics import compare_assessments
from enerzyme.diagnostics.assessment import _summary
from ..helpers import perturb_output


EXAMPLE = Path(__file__).resolve().parents[2] / "example/compiler/first_network.yaml"
WATER = {"Za": [8, 1, 1], "Ra": [[0., 0., 0.], [.7, .6, 0.], [-.8, .3, .1]]}


def design(taper=True):
    spec = yaml.safe_load(EXAMPLE.read_text())
    spec["blocks"]["exchange"]["ops"] = [
        ["filter", "linear", "rbf", "C"],
        ["weights", "mul", "filter", "window"],
        ["sender_state", "sender", "x"],
        ["pair", "mul", "weights" if taper else "filter", "sender_state"],
        ["incoming", "sum_receiver", "pair"],
        ["state", "add", "x", "incoming"],
    ]
    if not taper:
        del spec["blocks"]["exchange"]["ops"][1]
    spec["blocks"]["exchange"]["returns"] = ["state"]
    spec["schedule"] = ["exchange", "exchange"]
    return spec


@pytest.mark.parametrize(("field", "value", "call", "action"), [
    ("E", "-inf", 1, "identity"), ("Fa", "nan", 2, "repeat"), ("Fa", "inf", 3, "rotation"),
])
def test_nonfinite_predictions_identify_the_failing_pose(monkeypatch, field, value, call, action):
    from enerzyme.models.mp.recipe import precision_report

    align = precision_report._aligned
    seen = 0

    def inject(out, *args, **kwargs):
        nonlocal seen
        seen += 1
        if seen == call:
            out = dict(out)
            out[field] = out[field].contiguous().clone()
            out[field].view(-1)[-1] = float(value)
        return align(out, *args, **kwargs)

    monkeypatch.setattr(precision_report, "_aligned", inject)
    report = assess(EXAMPLE, dataset=WATER, init_seed=5, repeats=1, compare_fp64=True)
    assert report["status"] == "fail" and report["invalid"] == ["prediction"]
    data = report["sample"]
    w = data["prediction_failure"]
    assert (w["frame"], w["completed_frames"], w["action"], w["seed"]) == (0, 0, action, 419)
    assert (w["field"], w["index"], w["value"], w["count"]) == (field, 8 if field == "Fa" else 0, value, 1)
    assert w["shape"] == ([1, 3, 3] if field == "Fa" else [1])
    assert not data["checked_frames"] and len(w["graph_sha256"]) == 64
    assert "timing" not in data and "fp64_control" not in data and not data["symmetry_witnesses"]
    assert "Non-finite " + field in _summary(report) and action in _summary(report)
    with pytest.raises(ValueError, match="Incomplete target predictions"):
        compare_assessments(report, report)
    json.dumps(report, allow_nan=False)


def test_nonfinite_stress_is_a_target_failure(monkeypatch):
    from enerzyme.models.mp import stress

    evaluate = stress.energy_forces_stress

    def inject(*args, **kwargs):
        out = evaluate(*args, **kwargs)
        return dict(out, stress=torch.full_like(out["stress"], float("nan")))

    monkeypatch.setattr(stress, "energy_forces_stress", inject)
    report = assess(design(), init_seed=3, dataset=dict(WATER, cell=8 * np.eye(3)),
                    graph_radius=5.1, mode="md", stress=True)
    assert report["status"] == "fail" and report["invalid"] == ["prediction"]
    assert report["sample"]["prediction_failure"]["count"] == 9
    assert "Non-finite stress" in _summary(report)
    json.dumps(report, allow_nan=False)


def test_nonfinite_outside_controls_does_not_publish_partial_mae_or_cost(monkeypatch, tmp_path):
    from enerzyme.models.mp.recipe import precision_report

    model = load_model(EXAMPLE, init_seed=5, dtype=torch.float32).eval()
    frames = [dict(WATER, E=-7.), dict(Za=[1, 1], Ra=WATER["Ra"][:2], E=-1.), dict(WATER, E=-6.)]
    checkpoint = tmp_path / "test.pt"
    torch.save(dict(model=model.state_dict()), checkpoint)
    opts = dict(all_frames=True, control_indices=[0], repeats=1, limits={"symmetry_Fa": 0.},
                dtype=torch.float32, checkpoint=checkpoint)
    clean = assess(EXAMPLE, dataset=frames, **opts)
    assert clean["exceeded"] == ["symmetry_Fa"] and "energy_mae_per_atom" in clean["metrics"]
    align = precision_report._aligned

    def inject(out, positions, *args, **kwargs):
        if positions[0] == 2:
            out = dict(out, Fa=torch.full_like(out["Fa"], float("inf")))
        return align(out, positions, *args, **kwargs)

    monkeypatch.setattr(precision_report, "_aligned", inject)
    report = assess(EXAMPLE, dataset=iter(frames), **opts)
    assert report["status"] == "fail" and report["invalid"] == ["prediction"]
    assert report["exceeded"] == clean["exceeded"] and "Non-finite Fa on frame 1" in _summary(report)
    data = report["sample"]
    w = data["prediction_failure"]
    assert (w["frame"], w["completed_frames"], w["action"]) == (1, 1, "identity")
    assert data["label_errors"] == "incomplete" and "timing" not in data
    for key in ("graphs_sha256", "labels_sha256", "atoms", "frames", "directed_pairs"):
        assert data[key] == clean["sample"][key]
    assert not {"energy_mae_per_atom", "median_ms"}.intersection(report["metrics"])
    with pytest.raises(ValueError, match="finite"):
        assess(EXAMPLE, dataset=[*frames[:2], dict(WATER, E=float("nan"))], **opts)
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize("field", ["cross_Fa", "E"])
def test_nonfinite_batch_identifies_member_and_order(monkeypatch, field):
    model = load_model(EXAMPLE, init_seed=3)
    forward = type(model).forward

    def inject(self, fields, *args, **kwargs):
        out = forward(self, fields, *args, **kwargs)
        if len(fields["N"]) == 2 and fields["N"][0] == 2:
            # Reverse order only. A finite zero with a singular derivative on the partner.
            energy = out["E"]
            defect = fields["Ra"][0, 0].sqrt() if field == "cross_Fa" else float("nan")
            out["E"] = torch.stack([energy[0], energy[1] + defect])
        return out

    monkeypatch.setattr(type(model), "forward", inject)
    report = assess(model, dataset=[WATER, dict(Za=[1, 1], Ra=WATER["Ra"][:2])],
                    all_frames=True, check_batch=True)
    assert report["status"] == "fail" and report["invalid"] == ["prediction"]
    w = report["sample"]["prediction_failure"]
    assert (w["field"], w["frame"], w["partner"], w["slot"], w["action"]) == (field, 0, 1, 1, "batch")
    assert "with frame 1 in slot 0" in _summary(report)
    assert "batch_check" in report["missing"]
    json.dumps(report, allow_nan=False)


def test_nonfinite_reference_does_not_accuse_the_target(monkeypatch):
    from enerzyme.models.mp.recipe import precision_report

    align = precision_report._aligned

    def inject(out, *args, **kwargs):
        if kwargs.get("require_double"):
            out = dict(out, E=out["E"] * float("nan"))
        return align(out, *args, **kwargs)

    monkeypatch.setattr(precision_report, "_aligned", inject)
    with pytest.raises(ValueError, match="Non-finite E"):
        assess(EXAMPLE, dataset=WATER, init_seed=5, compare_fp64=True)


def test_nonfinite_prediction_cli_survives_json_output(monkeypatch, tmp_path, capsys):
    from enerzyme.models.mp.recipe import precision_report

    x = tmp_path / "water.npz"
    np.savez(x, z=WATER["Za"], R=[WATER["Ra"]])
    align = precision_report._aligned

    def inject(out, *args, **kwargs):
        return align(dict(out, E=out["E"] * float("nan")), *args, **kwargs)

    baseline = tmp_path / "baseline.json"
    baseline.write_text(json.dumps(assess(EXAMPLE, init_seed=3, dataset=x)))
    monkeypatch.setattr(precision_report, "_aligned", inject)
    for extra in ([], ["--baseline", str(baseline)]):
        monkeypatch.setattr(sys, "argv", ["enerzyme", "assess", str(EXAMPLE), "--init-seed", "3",
                                          "--dataset", str(x), "--json", "--require-pass", *extra])
        assert main() == 1
        data = json.loads(capsys.readouterr().out)
        assert data["sample"]["prediction_failure"]["value"] == "nan"
        assert "comparison" not in data and ("comparison_skipped" in data) == bool(extra)


def test_source_only_assessment_reads_eval_models_without_cloning(monkeypatch):
    from enerzyme.models.mp import calibration

    model = load_model(EXAMPLE, init_seed=23).eval()
    before = {k: (t.data_ptr(), t._version) for k, t in model.state_dict().items()}
    monkeypatch.setattr(calibration, "_copy_model", lambda _: pytest.fail("unnecessary clone"))
    report = assess(model)
    assert report["status"] == "pass"
    assert before == {k: (t.data_ptr(), t._version) for k, t in model.state_dict().items()}
    assert not any(m.training for m in model.modules())


def test_a_constant_output_cannot_supply_evidence_about_nonzero_force_transforms():
    model = load_model(design(), init_seed=2, dtype=torch.double)
    active = assess(model, dataset=WATER)
    assert active["sample"]["nonzero_force_controls"] == 1
    for values in active["sample"]["control_maxima"].values():
        assert values["Fa"]["reference_norm"] > 0. and values["Fa"]["atoms"] == 3
    with torch.no_grad():
        for param in model.parameters():
            param.zero_()
    report = assess(model, dataset=WATER, limits={"symmetry_Fa": 0.})
    assert report["status"] == "review" and report["review"] == ["zero_force_controls"]
    assert report["metrics"]["symmetry_Fa"] == 0 and not report["exceeded"]
    assert "All tested poses have zero force" in _summary(report)
    with pytest.raises(ValueError, match="Stale assessment verdict"):
        compare_assessments(report, dict(report, status="pass", review=[]))


def test_fp64_control_preserves_real_inversion_failures_and_selection():
    chiral = EXAMPLE.parents[2] / "enerzyme/config/recipes/chiral_moment.yaml"
    tetra = dict(Za=[8, 1, 6, 7], Ra=WATER["Ra"] + [[.2, .1, 1.4]])
    frames = [tetra, WATER, tetra]
    kw = dict(all_frames=True, control_indices=[1, 2], init_seed=105, dtype=torch.float32, energy_scale=3.)
    base = assess(chiral, dataset=iter(frames), **kw)
    assert "fp64_control" not in base["sample"]
    replay = assess(chiral, dataset=iter(frames), compare_fp64=True, **kw)
    assert base["metrics"] == replay["metrics"]
    item = replay["sample"]["fp64_control"]
    assert (item["frame"], item["action"], item["member"]) == (2, "inversion", 0)
    assert item["observed"] == pytest.approx(base["metrics"]["symmetry_Fa"])
    assert item["promoted"] > 1e-6
    assert item["promoted"] > (item["input_rounding"] + item["execution"]) * 100
    proper = assess(chiral, dataset=iter(frames), symmetry="SE(3)", compare_fp64=True, **kw)
    assert proper["sample"]["fp64_control"]["promoted"] < 1e-10
    assert proper["metrics"]["symmetry_Fa"] < item["observed"] / 100


def test_fp64_replay_keeps_the_member_that_exceeded_the_force_limit():
    def ensemble(data, out):
        x = data["Ra"]
        forces = x.new_zeros((*x.shape, 2))
        if torch.allclose(x, -x.new_tensor(WATER["Ra"])):
            forces[0, 0, 0] = 1.
            if x.dtype == torch.float32:
                # Both Euclidean norms round to 1, but only member 1 exceeds it.
                forces[0, 0, 1], forces[0, 1, 1] = 1., 2.**-27
        return dict(out, E=out["E"].reshape(1, 1).expand(1, 2), Fa=forces)

    model = load_model(EXAMPLE, init_seed=3, dtype=torch.float32)
    perturb_output(model, ensemble)
    report = assess(model, dataset=WATER, compare_fp64=True, limits={"symmetry_Fa": 1.})
    control = report["sample"]["fp64_control"]
    assert report["exceeded"] == ["symmetry_Fa"]
    assert control["member"] == 1 and control["observed"] == report["metrics"]["symmetry_Fa"]
    assert control["promoted"] == 0. and control["execution"] == 1.


def test_energy_limit_points_to_its_own_fp64_witness():
    def offset(data, out):
        x = data["Ra"]
        if x.dtype == torch.float32 and x.size(0) == 2:
            return dict(out, E=out["E"] + 1)
        return out

    model = load_model(EXAMPLE, init_seed=5, dtype=torch.float32)
    perturb_output(model, offset)
    pair = dict(Za=[1, 8], Ra=[[0., 0., 0.], [1., 0., 0.]])
    report = assess(model, dataset=[WATER, pair], all_frames=True, limits={"fp64_E": .5})
    text = _summary(report)
    line = next(s for s in text.splitlines() if s.startswith("Exceeded  fp64_E="))
    assert "on frame 1" in line and "component 0" in line
    assert "Original pose vs FP64  force gap" not in text


def test_fp64_force_component_belongs_to_the_worst_ensemble_member():
    def ensemble(data, out):
        force = out["Fa"]
        forces = torch.stack((force, force), dim=-1)
        if force.dtype == torch.float32:
            forces[..., 0] += .6   # L2 1.8, larger than the single 1.0 below
            forces[0, 0, 1] += 1.
        return dict(out, E=out["E"].reshape(1, 1).expand(1, 2), Fa=forces)

    model = load_model(EXAMPLE, init_seed=5, dtype=torch.float32)
    perturb_output(model, ensemble)
    report = assess(model, dataset=WATER, limits={"fp64_Fa": 1.5})
    assert report["exceeded"] == ["fp64_Fa"]
    site = report["sample"]["fp64_predictions"]["fp64_Fa"]
    assert site["value"] == pytest.approx(1.8, abs=1.e-5)
    assert site["member"] == 0 and 0 <= site["index"] < 9
    assert site["difference"] == pytest.approx(.6, abs=1.e-5)
    assert "member 0  component" in _summary(report)


def test_fp64_control_matches_cli_and_never_relaxes_budgets(monkeypatch, capsys, tmp_path):
    with pytest.raises(ValueError, match="dataset"):
        assess(EXAMPLE, compare_fp64=True)
    with pytest.raises(ValueError, match="FP32"):
        assess(EXAMPLE, dataset=WATER, dtype=torch.double, compare_fp64=True)
    x = tmp_path / "input.npz"
    np.savez(x, z=WATER["Za"], R=[WATER["Ra"]])
    args = dict(dataset=x, init_seed=5, dtype=torch.float32, limits={"symmetry_Fa": 0.})
    report = assess(EXAMPLE, compare_fp64=True, **args)
    assert report["exceeded"] == ["symmetry_Fa"]
    ctrl = report["sample"]["fp64_control"]
    assert ctrl["action"] == report["sample"]["symmetry_witnesses"]["symmetry_Fa"]["action"]
    assert ctrl["promoted"] < ctrl["observed"] / 100
    assert ctrl["input_rounding"] + ctrl["execution"] >= ctrl["observed"] - ctrl["promoted"] - 1e-14
    assert "input rounding" in _summary(report)
    monkeypatch.setattr(sys, "argv", ["enerzyme", "assess", str(EXAMPLE), "--json", "--init-seed", "5",
                                      "--dataset", str(x), "--dtype", "float32", "--compare-fp64",
                                      "--limit", "symmetry_Fa=0", "--require-pass"])
    assert main() == 1
    assert json.loads(capsys.readouterr().out)["sample"]["fp64_control"] == ctrl


def test_fp64_replay_uses_the_reported_action_after_a_skipped_permutation():
    pair = dict(Za=[1, 8], Ra=[[0., 0., 0.], [1., 0., 0.]])
    triple = dict(WATER, Za=[8, 1, 6])

    def perturb(data, out):
        z = data["Za"].tolist()
        force = torch.zeros_like(out["Fa"])
        if len(z) == 3 and z not in (triple["Za"], triple["Za"][::-1]):
            force[0, 0] = 1.  # intrinsic shuffle error
        elif z == triple["Za"] and data["idx_i"][0] == 2 and force.dtype == torch.float32:
            force[0, 0] = 1.  # same observed error but absent in the FP64 replay
        return dict(out, Fa=force)

    model = load_model(EXAMPLE, init_seed=5, dtype=torch.float32)
    perturb_output(model, perturb)
    data = assess(model, dataset=[pair, triple], all_frames=True, compare_fp64=True)["sample"]
    assert data["control_maxima"]["reverse_edges"]["Fa"]["value"] == 1.
    assert data["symmetry_witnesses"]["symmetry_Fa"] == {"frame": 1, "action": "shuffle_atoms"}
    assert data["fp64_control"]["action"] == "shuffle_atoms"
    assert data["fp64_control"]["promoted"] == 1.


def test_measured_rotation_limits_do_not_include_inversion_or_other_actions():
    chiral = EXAMPLE.parents[2] / "enerzyme/config/recipes/chiral_moment.yaml"
    frame = dict(Za=[8, 1, 6, 7], Ra=WATER["Ra"] + [[.2, .1, 1.4]])
    opts = dict(dataset=frame, init_seed=105, dtype=torch.double,
                limits={"rotation_Fa": 1.e-10, "inversion_Fa": 1.e-10})
    result = assess(chiral, **opts)
    rotation = result["sample"]["control_maxima"]["rotation"]["Fa"]
    assert result["exceeded"] == ["inversion_Fa"]
    assert result["metrics"]["rotation_Fa"] == rotation["value"]
    a, b = np.asarray(rotation["poses"])
    np.testing.assert_allclose(a, np.eye(3))
    assert np.linalg.det(b) == pytest.approx(1.)
    proper = assess(chiral, symmetry="SE(3)", **opts)
    assert proper["missing"] == ["inversion_Fa"] and proper["status"] == "review"

    frames = [dict(frame, Ra=(torch.tensor(frame["Ra"]) * s).tolist()) for s in (1.2, .5)]
    focused = assess(chiral, init_seed=105, dataset=frames, all_frames=True, dtype=torch.float32,
                     limits={"rotation_Fa": 1.e-10})
    assert focused["sample"]["symmetry_witnesses"]["symmetry_Fa"]["action"] == "inversion"
    location = focused["sample"]["control_maxima"]["rotation"]["Fa"]["frame"]
    line = next(s for s in _summary(focused).splitlines() if s.startswith("Exceeded  rotation_Fa="))
    assert f"on frame {location}" in line


def test_summary_groups_repeated_paths_without_hiding_distinct_problems():
    spec = design(False)
    for name in ("second", "third", "fourth"):
        spec["blocks"][name] = deepcopy(spec["blocks"]["exchange"])
    spec["schedule"] = list(spec["blocks"])
    last = spec["blocks"]["fourth"]["ops"]
    last[0][0] = "unprotected"
    last[2][2] = "unprotected"
    report = assess(spec)
    assert len(report["continuity"]["issues"]) == 4
    text = _summary(report)
    assert text.count("affine_bias") == 2 and "(3 checks)" in text and "unprotected" in text


def test_new_design_keeps_source_obligations_separate_from_contacts(tmp_path):
    case = design(False)
    original = deepcopy(case)
    assert certify(case, symmetry="E(3)", permutation=True, gradient_consistency=True).status == "certified"
    r = assess(case)
    assert case == original
    assert r["status"] == "review" and r["review"] == ["continuity"]
    assert r["continuity"]["issues"][0]["witness"]["reason"] == "affine_bias"
    assert r["continuity"]["proposed_edits"]
    assert r["continuity"]["edit_effect"] == dict(changes_function=True, requires_retraining=True, applied=False)
    assert "require retraining" in _summary(r) and "For a new fit" in _summary(r)
    assert r["metrics"] == {} and "sample" not in r
    crossing = tmp_path / "cross.npz"
    np.savez(crossing, R=[[[0, 0, 0], [d, 0, 0], [0, .8, 0]] for d in (4.99, 5.01)], z=[6, 1, 8])
    opts = dict(trajectory=crossing, limits={"contact_work": 1.e-7})
    risk = assess(case, **opts)
    assert risk["status"] == "fail" and risk["exceeded"] == ["contact_work"]
    assert risk["contacts"]["worst_work"]["step"] == 1
    assert risk["contacts"]["coverage"] == "complete"
    guarded = assess(design(), **opts)
    assert guarded["status"] == "pass" and guarded["metrics"]["contact_work"] < 1e-9
    assert json.loads(json.dumps(guarded, allow_nan=False)) == guarded
    assert guarded["model"]["config_sha256"] != risk["model"]["config_sha256"]

    assert compare_assessments(risk, guarded)["candidate_minus_baseline"]["contact_work"] < 0
    assert guarded["contacts"]["worst_dF"]["step"] == 1
    guarded["contacts"]["target"] = {"device": "cuda"}
    with pytest.raises(ValueError, match="target"):
        compare_assessments(risk, guarded)


def test_angle_messages_need_both_windows_even_with_exact_symmetry(tmp_path):
    spec = yaml.safe_load(EXAMPLE.with_name("angle_sum.yaml").read_text())
    path = tmp_path / "crossing.npz"
    np.savez(path, z=[6, 1, 8], R=[[[0., 0., 0.], [d, 0., 0.], [.8, 1.1, 0.]] for d in (4.99, 5.01)])
    opts = dict(dataset=path, all_frames=True, trajectory=path, init_seed=31, dtype=torch.double,
                limits={"contact_work": 1.e-7, "symmetry_Fa": 1.e-10})
    guarded = assess(spec, **opts)
    assert guarded["status"] == "pass" and guarded["metrics"]["contact_work"] < 1.e-10
    # The same physical crossing affects a pair in one design and multiple angular legs in the other.
    pair = assess(EXAMPLE, **opts)
    assert (pair["contacts"]["graph"], guarded["contacts"]["graph"]) == ("short", "shared")
    delta = compare_assessments(pair, guarded)["candidate_minus_baseline"]
    assert delta["contact_work"] == guarded["metrics"]["contact_work"] - pair["metrics"]["contact_work"]
    wider = deepcopy(guarded)
    wider["contacts"]["summary"][-1]["eps"] *= 2
    with pytest.raises(ValueError, match="probe window"):
        compare_assessments(pair, wider)

    for gate, location in (("message", "angles:wedge leg=source"), ("bond", "edges:local leg=row")):
        changed = deepcopy(spec)
        ops = changed["blocks"]["angular_update"]["ops"]
        product = next(op for op in ops if op[0] == gate)
        ops.remove(product)
        next(op for op in ops if op[2] == gate)[2] = product[2]
        report = assess(changed, **opts)
        assert report["model"]["tensors_sha256"] == guarded["model"]["tensors_sha256"]
        assert report["exceeded"] == ["contact_work"] and report["metrics"]["contact_work"] > 1.e-3
        assert location + " cutoff=5" in _summary(report)


def test_attention_denominator_changes_a_surviving_message_with_the_same_numerator(tmp_path):
    case = yaml.safe_load((EXAMPLE.parents[2] / "enerzyme/config/recipes/sparse_attention.yaml").read_text())
    ops = case["blocks"]["attention"]["ops"]
    start = next(i for i, op in enumerate(ops) if op[0] == "normalized")
    crossing = tmp_path / "cross.npz"
    np.savez(crossing, R=[[[0, 0, 0], [d, 0, 0], [0, .8, 0]] for d in (4.99, 5.01)], z=[6, 1, 8])

    def check(taper):
        # Both effective numerators equal window**2 * exp(logits).
        end = next(i for i, op in enumerate(ops) if op[0] == "v_src")
        ops[start:end] = [
            ["unit", "ones_like", "window"],
            ["normalized", "attention", "logits", "window" if taper else "unit",
             {"normalization": "softmax", "null_mass": 1., "eps": 0.}],
            ["mask", "mul", "window", "unit" if taper else "window"],
            ["weights", "mul", "mask", "normalized"],
        ]
        return assess(case, init_seed=2026, trajectory=crossing, limits={"contact_work": 1.e-7})

    raw, smooth = check(False), check(True)
    assert raw["model"]["tensors_sha256"] == smooth["model"]["tensors_sha256"]
    assert raw["status"] == "fail" and raw["exceeded"] == ["contact_work"]
    issue, = raw["continuity"]["issues"]
    assert issue["witness"]["role"] == "denominator" and issue["count"] == 2
    assert issue["action"] == "protect_normalization"
    assert "inside the denominator" in _summary(raw)
    assert not raw["continuity"]["proposed_edits"]
    assert raw["continuity"]["edit_effect"] is None
    assert smooth["status"] == "pass" and smooth["metrics"]["contact_work"] < 1.e-9


@pytest.mark.parametrize("post", [False, True])
def test_training_copies_cannot_drop_frozen_species_hooks(post):
    from enerzyme.diagnostics.benchmark import benchmark
    from enerzyme.models.mp.calibration import calibrate_layers

    model = load_model(design(), init_seed=5).train().requires_grad_(False)
    weight = model.pre_sequence[3].embedding.weight.requires_grad_()
    mask = torch.ones_like(weight)
    mask[[1, 8]] = 0

    def after(p):
        p.grad.mul_(mask)

    hook = weight.register_post_accumulate_grad_hook(after) if post else weight.register_hook(lambda g: mask * g)
    with hook:
        graph = molecular_graph(WATER)
        graph["Ra"].requires_grad_()
        out = model(graph)
        (out["E"].square().mean() + out["Fa"].square().mean()).backward()
        assert not weight.grad.any()
        with pytest.raises(ValueError, match="parameter gradient hooks"):
            assess(model, dataset=WATER, mode="train")
        with pytest.raises(ValueError, match="parameter gradient hooks"):
            benchmark(model, WATER, mode="train")
        with pytest.raises(ValueError, match="parameter gradient hooks"):
            calibrate_layers(model, molecular_graph(WATER))
    report = assess(model, dataset=WATER, mode="train")
    assert report["metrics"]["repeat_dL"] == 0 and not weight.grad.any()


@pytest.mark.parametrize("mode", ["train", "frozen"])
def test_observing_tied_layers_cannot_write_the_callers_model(mode):
    model = load_model(design(), init_seed=5).train()
    block = model.blocks[0]
    model.observer = torch.nn.BatchNorm1d(1).double()

    def record(*args):
        model.observer.num_batches_tracked.add_(1)

    with block.register_forward_pre_hook(record), pytest.raises(ValueError, match="module hooks"):
        assess(model, dataset=WATER, mode=mode)
    block.ref = weakref.ref(model.observer)
    with pytest.raises(ValueError, match="weak reference"):
        assess(model, dataset=WATER, mode=mode)
    assert model.observer.num_batches_tracked == 0


@pytest.mark.parametrize("op", [["dropout", "state", .2], ["feature_norm", "state", "batch"]])
def test_training_measurement_does_not_reactivate_frozen_layers(op):
    spec = design()
    spec["schema"] = 2
    block = spec["blocks"]["exchange"]
    block["ops"].append(["out", *op])
    block["returns"] = ["out"]
    model = load_model(spec, init_seed=5).train()
    frozen = model.blocks[0].fn.op_out.eval()
    with pytest.raises(ValueError, match="mixed train/eval modes"):
        assess(model, dataset=WATER, mode="train", repeats=1)
    assert model.training and not frozen.training


def test_timing_and_missing_evidence(tmp_path):
    np.savez(tmp_path / "no_change.npz", R=[WATER["Ra"]] * 2, z=WATER["Za"])
    model = load_model(EXAMPLE, init_seed=23).train()
    state = torch.get_rng_state()
    data = dict(WATER, E=2., Fa=np.zeros((3, 3)))
    report = assess(model, dataset=data, repeats=2, mode="train", trajectory=tmp_path / "no_change.npz",
                    limits={"contact_work": 1., "force_mae": 100., "incremental_peak_mib": 100.})
    assert report["status"] == "review" and not report["exceeded"]
    assert report["contacts"]["coverage"] == "no_events"
    assert report["sample"]["label_errors"] == "untrained"
    assert set(report["missing"]) == {"force_mae", "contact_coverage", "contact_work", "incremental_peak_mib"}
    assert report["sample"]["timing"]["mode"] == "train"
    assert report["metrics"]["median_ms"] > 0 and "force_mae" not in report["metrics"]
    assert model.training and all(p.grad is None for p in model.parameters())
    assert torch.equal(torch.get_rng_state(), state)
    assert "idx_i" not in data
    assert assess(EXAMPLE, max_neighbors=2)["status"] == "review"


def test_npz_preserves_electronic_state_and_atom_roles(tmp_path):
    from enerzyme.certification.frames import frames

    path = tmp_path / "state.npz"
    arrays = dict(R=[WATER["Ra"]] * 2, z=WATER["Za"], Q=[[0], [1]], S=1,
                  hoh_o_mask=[1, 0, 0], cluster_ids=[[0, 1, 1], [1, 0, 0]],
                  Q_init_a=[-.8, .4, .4], S_init_a=[[0., 1., 0.], [1., 0., 0.]])
    np.savez(path, **arrays)
    for i, data in frames(path, None, True, with_labels=True):
        graph = molecular_graph(data)
        expected = molecular_graph(dict(WATER, Q=i, S=1, Q_init_a=arrays["Q_init_a"],
                                        S_init_a=arrays["S_init_a"][i], hoh_o_mask=arrays["hoh_o_mask"],
                                        cluster_ids=arrays["cluster_ids"][i]))
        assert graph.keys() == expected.keys()
        for k in expected:
            torch.testing.assert_close(graph[k], expected[k])
    np.savez(path, **{k: arrays[k] for k in ("R", "z", "Q")})
    with pytest.raises(ValueError, match="fixed Q"):
        assess(EXAMPLE, trajectory=path, cutoff=5.)
    for name in ("S", "Q_init_a", "cluster_ids", "hoh_o_mask"):
        np.savez(path, **dict(arrays, **{name: np.zeros((2, 4))}))
        with pytest.raises(ValueError, match=name):
            next(frames(path, None, True, with_labels=True))


def test_npz_charge_controls_tensornet_verdict_and_pairing(tmp_path):
    model = load_model("tensornet", init_seed=7, dtype=torch.float32, block_backend="recipe").eval()
    del model._certification_source
    graph = molecular_graph(dict(WATER, Q=0.))
    for k, value in graph.items():
        if isinstance(value, torch.Tensor) and value.is_floating_point():
            graph[k] = value.float()
    graph["Ra"].requires_grad_()
    forces = model(graph)["Fa"].detach().numpy()
    path = tmp_path / "charged.npz"

    def check(charge):
        np.savez(path, R=[WATER["Ra"]], z=WATER["Za"], F=[forces], Q=[charge])
        return assess(model, dataset=path, limits={"force_mae": 1.e-7})

    neutral, ion = check(0), check(1)
    assert neutral["status"] == "pass" and ion["exceeded"] == ["force_mae"]
    direct = assess(model, dataset=dict(WATER, Q=1., Fa=forces), limits={"force_mae": 1.e-7})
    assert compare_assessments(direct, ion)["candidate_minus_baseline"]["force_mae"] == 0
    with pytest.raises(ValueError, match="graphs_sha256"):
        compare_assessments(neutral, ion)


def test_swap_cli_forwards_fixed_state_and_distinguishes_review(tmp_path, monkeypatch, capsys):
    from enerzyme.models.mp import calibration

    path = tmp_path / "exchange.npz"
    np.savez(path, R=[[[0., 0., 0.], [-d, 0., 0.], [2., 0., 0.]] for d in (1.95, 2.05)],
             z=[6, 1, 8], Q=[1., 1.], S=0., hoh_o_mask=[0, 0, 1])
    observed = []
    original = calibration._copy_model

    def copy(model):
        clone = original(model)

        def check(module, args):
            data, = args
            observed.append((data["Q"].item(), data["S"].item(), data["hoh_o_mask"].tolist()))

        clone.register_forward_pre_hook(check)
        return clone

    monkeypatch.setattr(calibration, "_copy_model", copy)
    args = ["enerzyme", "assess", str(EXAMPLE.with_name("exchange_windowed.yaml")),
            "--json", "--init-seed", "5", "--trajectory", str(path), "--cutoff", "5",
            "--max-neighbors", "1", "--limit", "swap_Fa=0", "--require-pass"]
    monkeypatch.setattr(sys, "argv", args)
    assert main() == 1
    report = json.loads(capsys.readouterr().out)
    assert report["exceeded"] == ["swap_Fa"] and report["swaps"]["probed"] == 1
    assert observed == [(1., 0., [False, False, True])] * 2
    monkeypatch.setattr(sys, "argv", [*args, "--max-probes", "0"])
    assert main() == 1
    review = json.loads(capsys.readouterr().out)
    assert review["status"] == "review" and "swap_coverage" in review["missing"]
    assert "swap_Fa" not in review["metrics"] and len(observed) == 2


def test_strict_checkpoint_observations_and_mae(tmp_path):
    model = load_model(EXAMPLE, init_seed=12, dtype=torch.double)
    ckpt = tmp_path / "data.pt"
    torch.save(dict(model=model.state_dict(), std=3., mean=-2.), ckpt)
    graph = molecular_graph(WATER)
    graph["Ra"].requires_grad_()
    raw = model(graph)
    e, f = float(raw["E"].detach()) * 3 - 2, raw["Fa"].detach().numpy() * 3
    file = tmp_path / "d.npz"
    np.savez(file, R=[WATER["Ra"]] * 2, z=WATER["Za"], E=[[e], [e + 3]], F=[f, f + 1])
    kw = dict(dataset=file, checkpoint=ckpt, energy_scale="std", energy_shift="mean", dtype=torch.double)
    r = assess(EXAMPLE, **kw, all_frames=True, limits={"force_mae": .51, "energy_mae_per_atom": .1})
    assert r["status"] == "fail" and r["exceeded"] == ["energy_mae_per_atom"]
    assert r["metrics"]["energy_mae_per_atom"] == pytest.approx(.5)
    assert r["metrics"]["force_mae"] == pytest.approx(.5)
    assert r["schema"] == 2
    assert r["sample"]["label_absolute_sums"] == pytest.approx(dict(E=1., Fa=9.))
    legacy = deepcopy(r)
    legacy["schema"] = 1
    del legacy["sample"]["label_absolute_sums"]
    assert not any(compare_assessments(legacy, r)["candidate_minus_baseline"].values())
    stale = deepcopy(r)
    stale["metrics"]["force_mae"] = 0.
    with pytest.raises(ValueError, match="Stale assessment metrics"):
        compare_assessments(r, stale)
    worst = r["sample"]["label_witnesses"]
    assert worst["Fa"]["frame"] == worst["E"]["frame"] == 1
    assert worst["Fa"]["error"] == pytest.approx(-1)
    assert worst["E"]["error"] == pytest.approx(-1)
    assert worst["Fa"]["axis"] in "xyz"
    assert " > 0.1  worst residual -1 on frame 1" in _summary(r)
    # The failed budget and MAE agree to five significant digits. The largest
    # residual is on a different frame than the symmetry control.
    value = r["metrics"]["force_mae"]
    limit = float(np.nextafter(value, 0.))
    tight = assess(EXAMPLE, **kw, all_frames=True, control_indices=[0], limits={"force_mae": limit})
    text = _summary(tight)
    assert text.count("force_mae=") == 1 and f"Exceeded  force_mae={value} > {limit}" in text
    assert f"worst residual -1 on frame 1  atom {worst['Fa']['atom']} {worst['Fa']['axis']}" in text
    assert "Symmetry  frame 0" in text
    s = assess(EXAMPLE, **kw, limits={"force_mae": 1e-10, "symmetry_Fa": 1e-9})
    assert s["status"] == "pass"
    assert s["sample"]["graphs_sha256"] != r["sample"]["graphs_sha256"]
    assert s["metrics"]["energy_mae_per_atom"] < 1e-10
    with pytest.raises(ValueError, match="std"):
        assess(EXAMPLE, energy_scale="std")


def test_large_total_offset_cannot_mask_an_energy_error(tmp_path):
    model = load_model(EXAMPLE, init_seed=7, dtype=torch.double)
    ckpt = tmp_path / "model.pt"
    torch.save(dict(model=model.state_dict()), ckpt)
    options = dict(checkpoint=ckpt, dtype=torch.double, mode="train", loss_weights={"E_per_atom": 1.})
    control = assess(EXAMPLE, dataset=dict(WATER, E=0.), **options)
    gap = control["metrics"]["energy_mae_per_atom"]
    shift = 2.**60
    assert gap > 0. and shift + 3 * gap == shift
    shifted = assess(EXAMPLE, dataset=dict(WATER, E=shift), energy_shift=shift,
                     limits={"energy_mae_per_atom": gap / 2}, **options)
    assert shifted["metrics"]["energy_mae_per_atom"] == gap
    assert shifted["sample"]["label_witnesses"] == control["sample"]["label_witnesses"]
    assert shifted["status"] == "fail" and shifted["exceeded"] == ["energy_mae_per_atom"]


def test_assess_help_lists_all_budgets_and_quick_start():
    import subprocess
    from enerzyme.diagnostics.assessment import METRICS

    # Help and offline comparisons should not import the training stack.
    help_text = subprocess.check_output(
        [sys.executable, "-BES", "-m", "enerzyme", "assess", "--help"], cwd=EXAMPLE.parents[2], text=True
    )
    assert "enerzyme assess schnet --block-backend recipe" in help_text
    assert "rotation_Fa" in help_text
    assert all(metric in help_text for metric in METRICS)


def test_preset_and_cli_status(monkeypatch, capsys, tmp_path):
    output = tmp_path / "out.json"

    def check(*extra):
        monkeypatch.setattr(sys, "argv", ["enerzyme", "assess", "schnet", "--block-backend", "recipe",
                                          "--json", "--require-pass", *extra])
        status = main()
        data = json.loads(capsys.readouterr().out)
        return status, data

    code, r = check("--output", str(output))
    assert code == 0 and r == json.loads(output.read_text()) and r["status"] == "pass"
    code, report = check("--baseline", str(output))
    assert code == 0 and report["comparison"]["changed_checks"] == {}
    assert check("--baseline", str(output), "--limit", "median_ms=3")[0] == 2
    code, r = check("--limit", "median_ms=3")
    assert code == 1 and r["missing"] == ["median_ms"]
    assert check("--output", str(output))[0] == 2 and json.loads(output.read_text())["status"] == "pass"
    assert check("--limit", "symmetry_E=1", "--limit", "symmetry_E=2")[0] == 2
    assert check("--ff", "FF42")[0] == 2
    with pytest.raises(ValueError, match="--ff requires a Modelhub"):
        assess(EXAMPLE, ff_id="FF42")
    with torch.inference_mode(), pytest.raises(ValueError, match="inference_mode"):
        assess(EXAMPLE, dataset=WATER)


def test_reject_transient_parameter_mutation(monkeypatch):
    import enerzyme.diagnostics.assessment as module

    original = module._probe

    def mutate(model, *args, **kwargs):
        with torch.no_grad():
            t = next(model.parameters())
            saved = t.clone()
            t.neg_()
            t.copy_(saved)
        return original(model, *args, **kwargs)

    monkeypatch.setattr(module, "_probe", mutate)
    with pytest.raises(ValueError, match="mutated"):
        assess(EXAMPLE, dataset=WATER)


@pytest.mark.parametrize("options", [
    dict(limits={"bad": 1}), dict(limits={"force_mae": True}), dict(limits={"median_ms": float("nan")}),
    dict(repeats=1), dict(cutoff=4), dict(mode="other"), dict(energy_scale=-2.), dict(energy_shift=float("inf")),
    dict(symmetry="unrecognized"), dict(indices=[1]), dict(max_neighbors=3, trajectory="a.npz"),
])
def test_incompatible_requests(options):
    with pytest.raises(ValueError):
        assess(EXAMPLE, **options)


def test_no_implicit_periodicity_or_label_broadcasting(tmp_path):
    periodic = tmp_path / "periodic.npz"
    np.savez(periodic, R=[WATER["Ra"]], z=WATER["Za"], cell=np.eye(3))
    with pytest.raises(ValueError, match="periodic"):
        assess(EXAMPLE, dataset=periodic)
    with pytest.raises(ValueError, match="shape"):
        assess(EXAMPLE, dataset=dict(WATER, Fa=0.))
    with pytest.raises(ValueError, match="finite"):
        assess(EXAMPLE, dataset=dict(WATER, E=np.nan))


def test_explicit_no_probe_budget_and_extxyz_labels(tmp_path):
    from ase import Atoms
    from ase.calculators.singlepoint import SinglePointCalculator
    from ase.io import write

    crossing = tmp_path / "contacts.npz"
    np.savez(crossing, R=[[[0, 0, 0], [d, 0, 0]] for d in (4.9, 5.1)], z=[6, 1])
    r = assess(EXAMPLE, trajectory=crossing, max_probes=0)
    assert r["status"] == "review" and r["contacts"]["events"] == 1
    assert r["missing"] == ["contact_coverage"] and "contact_work" not in r["metrics"]
    xyz = tmp_path / "labels.extxyz"
    atoms = Atoms("OHH", positions=WATER["Ra"])
    atoms.calc = SinglePointCalculator(atoms, energy=-2.5, forces=np.ones((3, 3)))
    write(xyz, atoms)
    report = assess(EXAMPLE, dataset=xyz)
    assert report["sample"]["labels"] == ["E", "Fa"]
    assert report["sample"]["label_errors"] == "untrained"


def test_prediction_branch_is_not_a_training_control():
    from enerzyme.diagnostics.benchmark import benchmark
    from enerzyme.models.mp.calibration import calibrate_layers
    from enerzyme.models.mp.precision import compile_precision

    model = load_model(EXAMPLE, init_seed=105, test_mode=True)
    report = assess(model, dataset=WATER)
    compare_assessments(report, report)
    with pytest.raises(ValueError, match="test.mode"):
        assess(EXAMPLE, dataset=WATER, mode="train", test_mode=True)
    with pytest.raises(ValueError, match="test.mode"):
        benchmark(model, WATER, mode="train")
    model.train()
    for calibrate in (calibrate_layers, compile_precision):
        with pytest.raises(ValueError, match="test.mode"):
            calibrate(model, molecular_graph(WATER))
    old = assess(EXAMPLE, dataset=WATER, mode="train")
    old["model"]["test_mode"] = True
    with pytest.raises(ValueError, match="test.mode"):
        compare_assessments(old, old)


def test_compare_prevents_cross_target_or_label_rankings():
    first = assess(EXAMPLE, dataset=dict(WATER, E=.1), repeats=1)
    new = assess(design(), dataset=dict(WATER, E=.1), repeats=1)
    delta = compare_assessments(first, json.loads(json.dumps(new)))
    assert delta["candidate_minus_baseline"]["median_ms"] == new["metrics"]["median_ms"] - first["metrics"]["median_ms"]
    for key in ("graphs_sha256", "labels_sha256", "dtype", "target"):
        other = deepcopy(new)
        other["sample"][key] = "different"
        with pytest.raises(ValueError, match=key):
            compare_assessments(first, other)
    new["sample"]["timing"]["mode"] = "train"
    with pytest.raises(ValueError, match="mode"):
        compare_assessments(first, new)


def test_calibration_payback_uses_matched_step_means_and_fallbacks():
    from enerzyme.diagnostics.assessment import _paired_cost

    weights = dict(options_sha256="source", tensors_sha256="weights", program_sha256="model")
    report = dict(model=weights, sample=dict(timing=dict(graphs=[dict(median_ms=t) for t in [20, 10, 10, 10]])))
    candidate = dict(model=weights, review=[], fusion_policy=dict(
        same_tensors=True, same_source=True, request_changes=[], expected_calls=400, calibration_seconds=1.,
        before_install=dict(options_sha256="source", dispatch_sha256=None)))
    rows = [dict(median_ms=t, fusion_warmup=dict(selected=[])) for t in (5, 10, 11, 10)]
    candidate["sample"] = dict(timing=dict(graphs=rows), policy_graph_matches={"fusion_calibration": 0})

    def payback():
        return _paired_cost(report, candidate)["calibration_payback"]

    assert "no selection" in payback()["reason"]
    assert "selection_mix" not in _paired_cost(report, candidate)
    rows[0]["fusion_warmup"]["selected"] = [{"rule": "recipe_contractions"}]
    cost = _paired_cost(report, candidate)
    assert cost["steps"] == 4 and cost["faster_steps"] == cost["selected_warmups"] == 1
    assert cost["baseline_mean_ms"] == 12.5 and cost["candidate_mean_ms"] == 9.
    mix = cost["selection_mix"]
    assert mix["selected_saving_ms"] == 15. and mix["fallback_saving_ms"] == -1. / 3
    assert mix["setup_ms_per_call"] == 2.5
    assert mix["equal_cost_fraction"] == pytest.approx((2.5 + 1. / 3) / (15. + 1. / 3))
    # A YAML file can already install the profile supplied again to assess.
    deployed = dict(weights, dispatch_sha256="active")
    before = dict(report, model=deployed)
    policy = dict(candidate["fusion_policy"], before_install=dict(options_sha256="source", dispatch_sha256="active"))
    after = dict(candidate, model=deployed, fusion_policy=policy)
    repeated = _paired_cost(before, after)
    assert repeated["selected_warmups"] == 1 and repeated["candidate_mean_ms"] == 9.
    assert "already" in repeated["calibration_payback"]["reason"] and "selection_mix" not in repeated
    after["model"] = dict(weights, dispatch_sha256="new")
    assert _paired_cost(before, after) == cost

    # A missing observation cannot be counted as an unselected call.
    probe = rows[-1].pop("fusion_warmup")
    gap = _paired_cost(report, candidate)
    assert "missing policy choices" in gap["calibration_payback"]["reason"]
    assert "selection_mix" not in gap and "selected_warmups" not in gap
    for bad in (None, {"selected": "x"}, {"selected": [{"rule": 1}]}):
        rows[-1]["fusion_warmup"] = bad
        assert "missing policy choices" in payback()["reason"]
    rows[-1]["fusion_warmup"] = probe
    assert payback() == dict(mean_saving_ms=3.5, break_even_calls=286, speedup_at_expected_calls=12.5 / 11.5)
    rows[-1]["median_ms"] = 40.
    assert payback()["reason"] == "no mean saving"
    assert _paired_cost(report, candidate)["selection_mix"]["equal_cost_fraction"] > .25
    candidate["review"].append("fusion_policy_overlap")
    assert "selection_mix" not in _paired_cost(report, candidate)
    assert "fresh frames" in payback()["reason"]
    candidate["review"].clear()
    policy = candidate["fusion_policy"]
    for previous in (False, None):
        policy["same_source"] = previous
        assert "calibration model options" in payback()["reason"]
    policy["same_source"] = True
    for changes in (["training_loss"], ["stress"], ["mode"], ["train_batch_size"], None):
        policy["request_changes"] = changes
        assert "calibration workload" in payback()["reason"]
    policy["request_changes"] = []
    report["model"] = dict(weights, options_sha256="other")
    assert "same model" in payback()["reason"]


@pytest.mark.parametrize("chosen, missed, boundary", [
    (4., 8., .25), (8., 4., .75), (4., 4., None), (7., 7., None), (8., 9., None), (7., 4., 1.), (8., 7., 0.),
])
def test_selection_fraction_can_help_or_hurt(chosen, missed, boundary):
    from enerzyme.diagnostics.assessment import _selection_mix

    a = [dict(median_ms=t) for t in (14., 12.)]
    b = [dict(median_ms=t - d, fusion_warmup=dict(selected=hit))
         for t, d, hit in ((14., chosen, ["x"]), (12., missed, []))]
    mix = _selection_mix(a, b, setup=7.)
    assert mix.get("equal_cost_fraction") == boundary


def test_timing_medians_cover_each_requested_batch_once():
    from statistics import median

    report = assess(EXAMPLE, dataset=[WATER] * 5, all_frames=True, control_indices=[4, 0, 1, 3],
                    mode="train", train_batch_size=2, repeats=2)
    timing = report["sample"]["timing"]
    assert timing["warmup"] == 3
    assert [t["frames"] for t in timing["graphs"]] == [[0, 1], [3, 4]]
    for t in timing["graphs"]:
        assert len(t["samples_ms"]) == 2 and median(t["samples_ms"]) == t["median_ms"]

    stale = deepcopy(report)
    rows = stale["sample"]["timing"]["graphs"]
    fast = min(rows, key=lambda r: r["median_ms"])
    rows[:] = [fast, fast]
    stale["metrics"]["median_ms"] = fast["median_ms"]
    with pytest.raises(ValueError, match="Timing frames"):
        compare_assessments(report, stale)
    rows[:] = deepcopy(timing["graphs"])
    rows[1]["samples_ms"].pop()
    with pytest.raises(ValueError, match="timing samples"):
        compare_assessments(report, stale)
    rows[1]["samples_ms"] = [rows[1]["median_ms"] * 2] * 2
    with pytest.raises(ValueError, match="stale median_ms"):
        compare_assessments(stale, stale)

    old = deepcopy(report)
    earlier = old["sample"]["timing"]
    del earlier["warmup"]
    for row in earlier["graphs"]:
        del row["samples_ms"]
    assert compare_assessments(old, report)["candidate_minus_baseline"]["median_ms"] == 0.
    earlier["graphs"][1]["frames"] = [2, 3]
    with pytest.raises(ValueError, match="Timing frames"):
        compare_assessments(old, old)


def test_timing_compares_ids_even_when_all_frames_are_measured():
    report = assess(EXAMPLE, dataset=[WATER] * 4, indices=[1, 3], repeats=1)
    stale = deepcopy(report)
    stale["sample"]["timing"]["graphs"][1]["frame"] = 2
    with pytest.raises(ValueError, match="same timed frames"):
        compare_assessments(report, stale)
    for value in (1., -1., float("nan"), False):
        stale = deepcopy(report)
        stale["sample"]["timing"]["graphs"][1]["incremental_peak_mib"] = value
        with pytest.raises(ValueError, match="memory observation"):
            compare_assessments(stale, stale)


def test_saved_comparisons_recheck_verdict_and_match_real_inputs():
    report = assess(EXAMPLE, dataset=dict(WATER, E=.1), dtype=torch.float32, reference_device="cpu", repeats=1,
                    limits={"symmetry_Fa": 1.})
    assert report["status"] == "pass" and report["metrics"]["symmetry_Fa"] > 0.
    legacy = deepcopy(report)
    legacy.pop("invalid")
    assert not any(compare_assessments(report, legacy)["candidate_minus_baseline"].values())
    for key in ("target", "graphs_sha256", "labels_sha256", "reference_target"):
        stale = deepcopy(report)
        del stale["sample"][key]
        with pytest.raises(ValueError, match=key):
            compare_assessments(stale, stale)
    for limits in ({"symmetry_Fa": 0.}, {"median_ms": 1.}):
        stale = dict(report, limits=limits)
        with pytest.raises(ValueError, match="verdict"):
            compare_assessments(stale, stale)
    stale = deepcopy(report)
    stale["contracts"]["Fa"]["status"] = "undetermined"
    with pytest.raises(ValueError, match="verdict"):
        compare_assessments(stale, stale)

    # A stale comparison table cannot turn an unchanged measurement into an improvement.
    for key in ("symmetry_Fa", "median_ms"):
        stale = deepcopy(report)
        stale["metrics"][key] = 0.
        with pytest.raises(ValueError, match="Stale assessment metrics"):
            compare_assessments(report, stale)
    stale = deepcopy(report)
    stale["sample"]["policy_reordered_graph_matches"] = {"holdout": 1}
    with pytest.raises(ValueError, match="Stale assessment verdict"):
        compare_assessments(report, stale)


def test_paired_fits_retain_budget_failures_and_block_incomplete_comparisons(tmp_path, capsys):
    from example.compiler.paired import main as compare_files, summarize

    def measured(seed, spec):
        file = tmp_path / f"{seed}.pt"
        torch.save({"model": load_model(spec, init_seed=seed).state_dict()}, file)
        report = assess(spec, dataset=dict(WATER, E=20.), checkpoint=file, limits={"energy_mae_per_atom": 0.})
        file.with_suffix(".json").write_text(json.dumps(report))
        return report

    pairs = [(i, measured(i, design(False)), measured(i + 2, design(True))) for i in (1, 2)]
    metric = "energy_mae_per_atom"
    expected = [b["metrics"][metric] - a["metrics"][metric] for _, a, b in pairs]
    args = []
    for i in (1, 2):
        args.extend(["--pair", str(i), str(tmp_path / f"{i}.json"), str(tmp_path / f"{i+2}.json")])
    assert compare_files([metric, *args]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["pairs"]["1"]["candidate"]["exceeded"] == [metric]
    assert result["pairs"]["1"]["unverified"] == ["seed", "train", "valid", "held_out_ids"]
    assert result["summary"][metric]["median_delta"] == pytest.approx(sum(expected) / 2)
    assert result["summary"][metric]["lower"] == sum(x < 0 for x in expected)
    assert compare_files([metric, "--require-provenance", *args]) == 1
    strict = json.loads(capsys.readouterr().out)
    assert not strict["summary"] and strict["pairs"] == result["pairs"]
    assert set(strict["incomplete"]) == {"1", "2"}
    assert "held_out_ids" in strict["incomplete"]["1"]
    assert compare_files(["force_mae", *args]) == 1
    assert not json.loads(capsys.readouterr().out)["summary"]
    duplicate = [pairs[0], (2, pairs[0][1], pairs[1][2])]
    assert "2.baseline" in summarize(duplicate, [metric])["incomplete"]
    pairs[1][2]["sample"]["target"] = {"device": "another"}
    assert not summarize(pairs, [metric])["summary"]


def test_modelhub_shared_instructions_match_training_loader():
    from enerzyme.utils.config_handler import YamlHandler

    path = Path(__file__).resolve().parents[2] / "enerzyme/config/recipe_painn.yaml"
    loaded = YamlHandler(str(path)).read_yaml()
    direct, training = [assess(cfg, init_seed=113)["model"] for cfg in (path, loaded)]
    # One YAML alias supplies the instructions of multiple independent blocks.
    assert direct["config_sha256"] != training["config_sha256"]
    for field in ("definition_sha256", "program_sha256", "options_sha256", "tensors_sha256"):
        assert direct[field] == training[field]


def test_modelhub_recipe_accepts_training_metadata_and_rejects_duplicate_operations(tmp_path):
    from textwrap import indent

    from enerzyme.diagnostics.harness import recipe_pipeline
    from enerzyme.models.mp.recipe.ir import load_model_document
    from enerzyme.models.presets.recipe import _standalone_params
    from enerzyme.utils.config_handler import YamlHandler

    params = _standalone_params(design())
    source = ("references: {1: 0.25}\nshared: &settings\n" + indent(yaml.safe_dump(params), "  ")
              + "Modelhub:\n  internal_FFs:\n    FF01:\n      architecture: recipe\n"
                "      build_params:\n        <<: *settings\n")
    path = tmp_path / "model.yaml"
    path.write_text(source)
    assert load_model_document(path)[1]["build_params"] == params
    assert recipe_pipeline(path) == (None, params)

    parsed = YamlHandler(str(path)).read_yaml()
    direct, training = [assess(cfg, init_seed=113)["model"] for cfg in (path, parsed)]
    assert direct["definition_sha256"] == training["definition_sha256"]
    assert direct["tensors_sha256"] == training["tensors_sha256"]
    # The training launcher merges both tables, with external entries last.
    path.write_text(source + "  external_FFs:\n    FF01: {architecture: recipe, build_params: {<<: *settings, optimize: false}}\n")
    assert recipe_pipeline(path) == (None, dict(params, optimize=False))
    path.write_text(source.replace("architecture: recipe", "architecture: Recipe"))
    assert recipe_pipeline(path) == (None, params)
    assert assess(path, init_seed=113)["model"]["tensors_sha256"] == direct["tensors_sha256"]
    path.write_text(source + "extra: {<<: {a: 1, a: 2}}\n")
    with pytest.raises(ValueError, match="duplicate key 'a'"):
        load_model_document(path)
    path.write_text(source.replace("ops:", "ops: []\n        ops:"))
    with pytest.raises(ValueError, match="duplicate key 'ops'"):
        load_model_document(path)


def test_inline_recipe_yaml_matches_training_scalar_types(tmp_path):
    from enerzyme.models.mp.recipe.ir import load_model_document
    from enerzyme.utils.config_handler import YamlHandler

    path = tmp_path / "inline.yaml"
    text = (EXAMPLE.parents[2] / "enerzyme/config/recipe_painn.yaml").read_text()
    path.write_text(text.replace("1.0e-8", "1e-8"))
    parsed = YamlHandler(path).read_yaml()
    assert load_model_document(path)[1] == parsed.Modelhub.internal_FFs.FF01
    for source in (path, parsed):
        with pytest.raises(ValueError, match="positive squared epsilon"):
            assess(source)

    # JSON serializers routinely omit the decimal point in small numbers.
    path = path.with_suffix(".json")
    document = yaml.safe_load(text)
    path.write_text(json.dumps(document))
    assert load_model_document(path)[1] == document["Modelhub"]["internal_FFs"]["FF01"]


def test_repeated_modelhub_id_cannot_hide_a_recipe(tmp_path):
    from enerzyme.models.mp.recipe.ir import load_model_document
    from enerzyme.utils.config_handler import YamlHandler

    path = tmp_path / "model.yaml"
    hub = "settings: &opts {architecture: schnet, suffix: 1e-6}\nModelhub:\n  internal_FFs:\n"
    named = "    FF01: {<<: *opts, active: true}\n"
    path.write_text(hub + named)
    assert load_model_document(path)[1] == YamlHandler(path).read_yaml().Modelhub.internal_FFs.FF01
    path.write_text(hub + "    FF01: {architecture: recipe, build_params: {}}\n" + named)
    with pytest.raises(ValueError, match="duplicate key 'FF01'"):
        assess(path)


def test_paired_modelhub_uses_selected_build_inputs(tmp_path):
    from enerzyme.models.presets.recipe import _standalone_params
    from example.compiler.paired import summarize

    def measured(seed, taper):
        path = tmp_path / "model.yaml"
        params = _standalone_params(design(taper))
        # An anchor outside FF01 supplies all its nested settings.
        source = dict(shared=params, Trainer=dict(seed=seed), Modelhub=dict(internal_FFs=dict(
            FF01=dict(architecture="recipe", build_params=params), FF02=dict(architecture="schnet"))))
        path.write_text(yaml.safe_dump(source, sort_keys=False))
        checkpoint = tmp_path / "fit.pt"
        torch.save(dict(model=load_model(path, init_seed=seed).state_dict(), seed=seed), checkpoint)
        return assess(path, checkpoint=checkpoint, dataset=dict(WATER, E=2.))

    a, b = measured(1, False), measured(1, True)
    c, d = measured(2, False), measured(2, True)
    assert a["model"]["config_sha256"] != c["model"]["config_sha256"]
    assert a["model"]["definition_sha256"] == c["model"]["definition_sha256"] != d["model"]["definition_sha256"]
    metric = ["energy_mae_per_atom"]
    assert summarize([(1, a, b), (2, c, d)], metric)["summary"]
    assert not summarize([(1, a, b), (2, d, c)], metric)["summary"]
    del c["model"]["definition_sha256"]
    assert not summarize([(1, a, b), (2, c, d)], metric)["summary"]


def test_paired_buffer_updates_are_not_new_parameter_fits(tmp_path):
    from example.compiler.paired import summarize

    spec = EXAMPLE.parents[2] / "enerzyme/config/recipes/moment_normalization.yaml"
    path = tmp_path / "model.pt"

    def measured(seed, weights, variance):
        state = load_model(spec, init_seed=weights).state_dict()
        next(t for name, t in state.items() if name.endswith(".running_var")).fill_(variance)
        torch.save(dict(model=state, seed=seed), path)
        return assess(spec, checkpoint=path, dataset=dict(WATER, Fa=np.zeros((3, 3))))

    metrics = ["force_mae"]
    first = ("a", measured(1, 7, 1.), measured(1, 7, 10.))
    single = summarize([first], metrics)
    row = single["pairs"]["a"]
    assert single["summary"] and row["same_parameters"] and not row["same_buffers"]
    # All four full digests differ, but the learned values are identical.
    reused = ("b", measured(2, 7, 1.1), measured(2, 7, 10.1))
    result = summarize([first, reused], metrics)
    assert not result["summary"] and "parameters" in result["incomplete"]["b.candidate"]
    refit = ("b", measured(2, 8, 1.), measured(2, 9, 10.))
    mixed = summarize([first, refit], metrics)
    assert not mixed["summary"] and "weights" in mixed["incomplete"]
    for r in first[1:]:
        del r["model"]["parameters_sha256"], r["model"]["buffers_sha256"]
    legacy = summarize([first], metrics)
    assert legacy["summary"] and "parameter_identity" in legacy["pairs"]["a"]["unverified"]


def test_paired_timings_do_not_require_artificial_labels(tmp_path):
    from example.compiler.paired import summarize

    def run(seed, train, valid):
        checkpoint = tmp_path / "model.pt"
        torch.save(dict(model=load_model(EXAMPLE, init_seed=seed).state_dict(), seed=seed,
                        train=train, valid=valid), checkpoint)
        return assess(EXAMPLE, dataset=WATER, checkpoint=checkpoint, mode="eval", repeats=2)

    a = run(0, [1, 1], (2,))
    b = run(0, torch.tensor([1, 1], dtype=torch.int16), torch.tensor([2]))
    assert a["model"]["fit"] == b["model"]["fit"]
    assert a["model"]["fit"]["train_valid_overlap"] == 0
    pair = ("control", a, b)
    timings = summarize([pair], ["median_ms"])
    assert timings["summary"] and timings["tensors_within_pairs"] == "shared"
    assert timings["pairs"]["control"]["same_tensors"]
    assert not summarize([pair], ["force_mae"])["summary"]
    leaked = run(1, [2, 2, 3], torch.tensor([2, 4], dtype=torch.int16))
    assert leaked["model"]["fit"]["train_valid_overlap"] == 1
    assert "fit_split_overlap" in leaked["review"]
    blocked = summarize([("bad", leaked, leaked)], ["median_ms"])
    assert "overlap" in blocked["incomplete"]["bad.candidate"] and not blocked["summary"]
    other = deepcopy(a)
    other["model"]["tensors_sha256"] = "different"
    other["model"]["fit"]["seed"] = 1
    split = deepcopy(other)
    split["model"]["tensors_sha256"] = "another"
    mixed = summarize([pair, ("second", other, split)], ["median_ms"])
    assert mixed["tensors_within_pairs"] == "mixed" and not mixed["summary"]
    reused = summarize([pair, ("second", split, b)], ["median_ms"])
    assert "second.candidate" in reused["incomplete"]


def test_checkpoint_indices_never_wrap_or_confuse_masks_with_frame_ids():
    from enerzyme.certification.inputs import _fit_record

    model = torch.nn.Module()
    fit = _fit_record(model, dict(train=torch.tensor([90, 94], dtype=torch.uint32), valid=[90]))
    assert fit["train_valid_overlap"] == 1
    assert not _fit_record(torch.nn.Module(), dict(train=[True], valid=torch.tensor([False])))
    with pytest.raises(ValueError, match="64-bit"):
        _fit_record(model, dict(train=torch.tensor([2**63 + 8], dtype=torch.uint64)))


def test_fit_seeds_and_explicit_frame_ids_guard_held_out_pairs(tmp_path):
    from example.compiler.paired import summarize

    # Local row numbers are unrelated to the recorded training frame IDs.
    payload = dict(z=WATER["Za"], R=[WATER["Ra"]] * 3, E=np.arange(3.))
    data = tmp_path / "source.npz"
    np.savez(data, **payload, index=[900, 5, 2])

    def measured(seed, taper, indices=(0,), *, train=(2, 1)):
        model = design(taper)
        checkpoint = tmp_path / "model.pt"
        torch.save(dict(model=load_model(model, init_seed=seed).state_dict(), seed=seed,
                        step=50 if taper else 75, train=torch.tensor(train), valid=torch.tensor([5]),
                        std=2. + seed), checkpoint)
        return assess(model, dataset=data, indices=iter(indices), checkpoint=checkpoint, energy_scale="std", mode="eval")

    metric = ["energy_mae_per_atom"]
    a, b = measured(0, False), measured(0, True, train=(1, 2))
    c, d = measured(1, False), measured(1, True)
    ab = ("first", a, b)
    assert a["sample"]["fit_id_matches"] == {"train": 0, "valid": 0}
    assert a["model"]["fit"]["train"] == b["model"]["fit"]["train"]
    correct = summarize([ab, ("next", c, d)], metric)
    assert correct["summary"] and not correct["pairs"]["first"]["unverified"]
    assert summarize([ab, ("next", c, d)], metric, require_provenance=True) == correct
    replayed = deepcopy(b)
    replayed["precision_policy"] = {"selected": "fp64"}
    result = summarize([("p", a, replayed)], metric)
    assert result["pairs"]["p"]["unverified"] == ["candidate.policy_graphs"]
    strict = summarize([ab, ("p", c, dict(d, precision_policy={"selected": "fp64"}))],
                       metric, require_provenance=True)
    assert not strict["summary"] and set(strict["incomplete"]) == {"p"}
    assert "candidate.policy_graphs" in strict["incomplete"]["p"]
    for name in ("calibration", "holdout"):
        replayed["sample"]["policy_graph_matches"] = {name: 1}
        control = summarize([("p", a, replayed)], metric)
        assert not control["summary"] and "precision" in control["incomplete"]["p.candidate"]
        assert control["pairs"]["p"]["candidate"]["policy_graph_matches"] == {name: 1}
    replayed["sample"].update(policy_graph_matches={"calibration": 0, "holdout": 0},
                              policy_reordered_graph_matches={"calibration": 0, "holdout": 1})
    reordered = summarize([("p", a, replayed)], metric)
    assert not reordered["summary"] and "precision" in reordered["incomplete"]["p.candidate"]
    fused = deepcopy(b)
    fused["sample"]["policy_input_graph_matches"] = {"fusion_calibration": 1}
    shared = summarize([("p", a, fused)], metric)
    assert not shared["summary"] and "fusion" in shared["incomplete"]["p.candidate"]
    del fused["sample"]["policy_input_graph_matches"]
    fused["fusion_inputs_unverified"] = True
    assert summarize([("p", a, fused)], metric)["pairs"]["p"]["unverified"] == ["candidate.fusion_graphs"]
    frozen = deepcopy(d)
    frozen["sample"]["trainable_parameters_sha256"] = "different"
    assert not summarize([ab, ("next", c, frozen)], metric)["summary"]
    crossed = summarize([("first", a, d), ("next", c, b)], metric)
    assert not crossed["summary"] and "seed" in crossed["incomplete"]["next"]
    for wrong in (measured(0, True, train=(1, 7)), measured(0, True, (1, 2))):
        assert not summarize([("a", a, wrong)], metric)["summary"]
    mixed = measured(0, False, (0, 1, 2))
    assert "checkpoint_frame_overlap" in mixed["review"]
    assert mixed["sample"]["fit_id_matches"] == {"train": 1, "valid": 1}
    duplicate = deepcopy(d)
    duplicate["model"]["fit"]["seed"] = 0
    assert "next.candidate" in summarize([ab, ("next", c, duplicate)], metric)["incomplete"]
    changed = deepcopy(c)
    changed["energy_scale"] = 1.
    assert "next.baseline" in summarize([ab, ("next", changed, d)], metric)["incomplete"]
    np.savez(data, **payload)
    legacy = measured(0, False, (2,))
    assert legacy["sample"]["fit_id_matches"] == {}
    unknown = summarize([("id", legacy, measured(0, True, (2,)))], metric)
    assert unknown["summary"] and unknown["pairs"]["id"]["unverified"] == ["held_out_ids"]
    np.savez(data, **payload, index=[10])
    with pytest.raises(ValueError, match="source index"):
        measured(0, False)


def test_trajectory_overlap_is_independent_of_label_selection(tmp_path):
    from example.compiler.paired import summarize

    source = tmp_path / "source.npz"
    xyz = [[[0., 0., 0.], [d, 0., 0.], [0., 1.8, 0.]] for d in (4.92, 4.93, 4.99, 5.01)]
    np.savez(source, R=xyz, z=[6, 1, 8], E=np.arange(4.), index=[100, 101, 102, 103])
    checkpoint = tmp_path / "model.pt"
    torch.save(dict(model=load_model(EXAMPLE, init_seed=5).state_dict(), seed=5,
                    train=torch.tensor([102, 103]), valid=torch.tensor([104])), checkpoint)

    def measure(indices, trajectory):
        return assess(EXAMPLE, checkpoint=checkpoint, dataset=source, indices=indices,
                      trajectory=trajectory, limits={"contact_work": 1.e-7})

    # Only training rows 2 and 3 straddle the cutoff. Restricting label
    # selection must neither hide these rows nor splice a new trajectory.
    r = measure([0, 1], source)
    assert r["sample"]["fit_id_matches"] == {"train": 0, "valid": 0}
    assert r["contacts"]["fit_id_matches"] == {"train": 2, "valid": 0}
    assert r["contacts"]["frames"] == 4 and r["contacts"]["worst_work"]["step"] == 3
    assert measure([0, 3], source)["contacts"] == r["contacts"]
    assert r["status"] == "review" and r["review"] == ["checkpoint_trajectory_overlap"]
    assert "Trajectory frame ID matches  train 2  valid 0" in _summary(r)
    assert summarize([("a", r, r)], ["energy_mae_per_atom"])["summary"]
    blocked = summarize([("a", r, r)], ["energy_mae_per_atom", "contact_work"])
    assert not blocked["summary"] and "Trajectory" in blocked["incomplete"]["a.candidate"]

    separate = tmp_path / "trajectory.npz"
    np.savez(separate, R=xyz[2:], z=[6, 1, 8], index=[900, 7])
    clean = measure([2, 3], separate)
    assert clean["contacts"]["fit_id_matches"] == {"train": 0, "valid": 0}
    assert clean["review"] == ["checkpoint_frame_overlap"]
    assert summarize([("a", clean, clean)], ["contact_work"])["summary"]
    policy = deepcopy(clean)
    policy["fusion_policy"] = {"expected_calls": 3}
    policy["sample"]["policy_graph_matches"] = {"fusion_calibration": 1}
    policy["review"].append("fusion_policy_overlap")
    isolated = summarize([("a", clean, policy)], ["contact_work"])
    assert isolated["summary"] and isolated["pairs"]["a"]["unverified"] == ["candidate.trajectory_policy_graphs"]
    assert not summarize([("a", clean, clean)], ["energy_mae_per_atom"])["summary"]
    np.savez(separate, R=xyz[2:], z=[6, 1, 8])
    unknown = measure([0, 1], separate)
    assert unknown["status"] == "pass" and unknown["contacts"]["fit_id_matches"] == {}
    result = summarize([("a", unknown, unknown)], ["contact_work"])
    assert result["summary"] and result["pairs"]["a"]["unverified"] == ["trajectory_ids"]
    strict = summarize([("a", unknown, unknown)], ["contact_work"], require_provenance=True)
    assert not strict["summary"] and "trajectory_ids" in strict["incomplete"]["a"]
    label = summarize([("a", unknown, unknown)], ["energy_mae_per_atom"], require_provenance=True)
    assert label["summary"] and not label["incomplete"]
    np.savez(separate, R=xyz[2:], z=[6, 1, 8], index=[104])
    with pytest.raises(ValueError, match="source index"):
        measure([0, 1], separate)


@pytest.mark.parametrize("swaps", [False, True])
def test_trajectory_only_pairs_preserve_order_and_fit_ids(tmp_path, swaps):
    from example.compiler.paired import summarize

    opts = dict(cutoff=5., max_neighbors=1) if swaps else {}
    field, metric = ("swaps", "swap_Fa") if swaps else ("contacts", "contact_work")
    xyz = [[[0., 0., 0.], [-d, 0., 0.], [2., 0., 0.]] for d in ((1.95, 2.05) if swaps else (4.99, 5.01))]
    checkpoint = tmp_path / "model.pt"
    torch.save(dict(model=load_model(EXAMPLE, init_seed=5).state_dict(), seed=5,
                    train=torch.tensor([10]), valid=torch.tensor([11])), checkpoint)

    def measure(frames, ids):
        trajectory = tmp_path / "probe.npz"
        np.savez(trajectory, R=frames, z=[6, 1, 8], index=ids)
        return assess(EXAMPLE, checkpoint=checkpoint, trajectory=trajectory, **opts)

    overlap = measure(xyz, [6, 11])
    assert overlap[field]["fit_id_matches"] == {"train": 0, "valid": 1}
    assert "checkpoint_trajectory_overlap" in overlap["review"]
    assert not summarize([("a", overlap, overlap)], [metric])["summary"]
    clean = measure(xyz, [2, 8])
    assert "source checks only" not in _summary(clean)
    assert "local_energy_forces" not in _summary(clean)
    result = summarize([("a", clean, clean)], [metric])
    assert result["summary"] and not result["pairs"]["a"]["unverified"]
    with pytest.raises(ValueError, match="same"):
        compare_assessments(clean, measure(xyz[::-1], [8, 2]))


def test_python_fits_differ_even_with_identical_parameter_counts_and_names():
    from example.compiler.paired import summarize

    def measured(seed, taper):
        model = load_model(design(taper), init_seed=seed)
        del model._certification_source  # a caller supplying an in-memory pipeline
        return assess(model, dataset=dict(WATER, E=20.))

    pairs = [(i, measured(i, False), measured(i + 2, True)) for i in (1, 2)]
    metric = ["energy_mae_per_atom"]
    a, b = pairs[0][1:]
    assert a["trainable_parameters"] == b["trainable_parameters"]
    assert a["model"]["architecture"] == b["model"]["architecture"]
    assert a["model"]["options_sha256"] != b["model"]["options_sha256"]
    assert summarize(pairs, metric)["summary"]
    crossed = [pairs[0], (2, pairs[1][2], pairs[1][1])]
    assert set(summarize(crossed, metric)["incomplete"]) == {"2.baseline", "2.candidate"}
    for _, left, right in pairs:
        for report in (left, right):
            del report["model"]["options_sha256"]
    assert not summarize(pairs, metric)["summary"]


def test_compare_reports_separates_weight_changes_from_table_changes():
    from enerzyme.certification.inputs import model_digest, tensor_digest

    net = load_model(EXAMPLE, init_seed=43)
    net.register_buffer("example_radii", torch.tensor([.2]))
    original = assess(net)
    meta = original["model"]
    assert meta["tensors_sha256"] == model_digest(net)
    assert meta["parameters_sha256"] == tensor_digest(net.named_parameters())
    assert meta["buffers_sha256"] == tensor_digest(net.named_buffers())
    net.example_radii.fill_(2.)
    changed = assess(net)
    assert changed["model"]["tensors_sha256"] != meta["tensors_sha256"]
    table = compare_assessments(original, changed)
    assert table["same_tensors"] == dict(parameters=True, buffers=False)
    assert "parameters=same  buffers=changed" in _summary(dict(changed, comparison=table))
    with torch.no_grad():
        next(net.parameters()).add_(1.)
    later = assess(net)
    assert compare_assessments(changed, later)["same_tensors"] == dict(parameters=False, buffers=True)
    del changed["model"]["buffers_sha256"]
    assert "same_tensors" not in compare_assessments(changed, later)


def test_report_digest_uses_logical_complex_and_negative_views():
    from enerzyme.certification.inputs import tensor_digest

    z = torch.tensor([1+2j, 3-4j])
    for view in (z.conj(), z.conj().imag, z.real._neg_view()):
        assert tensor_digest([("value", view)]) == tensor_digest([("value", view.clone())])


def test_private_cli_load_hashes_the_actual_model_once(monkeypatch, capsys):
    from enerzyme.certification import api, inputs

    hashes, digest = [], inputs.model_digest

    def count(model, **kwargs):
        hashes.append(digest(model, **kwargs))
        return hashes[-1]

    monkeypatch.setattr(inputs, "model_digest", count)
    monkeypatch.setattr(api, "model_digest", count)
    monkeypatch.setattr(sys, "argv", ["enerzyme", "certify", str(EXAMPLE), "--json"])
    assert main() == 0
    assert hashes == [json.loads(capsys.readouterr().out)["metadata"]["tensors_sha256"]]


def test_reference_device_compares_original_pose_and_checks_once_per_stream(monkeypatch):
    import enerzyme.certification.inputs as inputs

    calls, digest = [], inputs.model_digest

    def count(model):
        calls.append(id(model))
        return digest(model)

    monkeypatch.setattr(inputs, "model_digest", count)
    report = assess(EXAMPLE, dataset=[WATER] * 8, all_frames=True, reference_device="cpu",
                    limits=dict(device_E=0., device_Fa=0.))
    assert report["status"] == "pass"
    assert report["metrics"]["device_E"] == 0 and report["metrics"]["device_Fa"] == 0
    assert report["sample"]["device_witnesses"] == dict(device_E=0, device_Fa=0)
    assert report["sample"]["reference_target"] == report["sample"]["target"]
    assert report["sample"]["same_device"] is True
    assert len(calls) == 4
    for kwargs in (dict(reference_device="cpu"), dict(reference_device="meta", dataset=WATER)):
        with pytest.raises(ValueError):
            assess(EXAMPLE, **kwargs)


def test_reference_copy_scope_survives_device_aliases_and_old_reports():
    report = assess(EXAMPLE, dataset=WATER, device="cpu", reference_device="cpu:0", limits={"device_Fa": 0.})
    assert report["status"] == "pass" and report["sample"]["same_device"] is True
    assert "Reference cpu  same-device copy only" in _summary(report)
    old = deepcopy(report)
    del old["sample"]["same_device"]
    compare_assessments(report, old)

    # Simulate the metadata on a host with two identical cards. Its
    # device ordinals are intentionally absent from hardware descriptions.
    for data in (report["sample"], old["sample"]):
        data["target"] = {"device": "cuda"}
    report["sample"]["same_device"] = False
    assert "Reference cpu  different device" in _summary(report)
    compare_assessments(report, old)
    for data in (report["sample"], old["sample"]):
        data["reference_target"] = {"device": "cuda"}
    local = deepcopy(report)
    local["sample"]["same_device"] = True
    assert "device identity unknown" in _summary(old)
    for other in (local, old):
        with pytest.raises(ValueError, match="same_device"):
            compare_assessments(report, other)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_paired_device_observations():
    report = assess(EXAMPLE, dataset=WATER, device="cuda", reference_device="cpu", init_seed=11)
    assert report["sample"]["reference_target"]["device"] == "cpu"
    assert report["sample"]["target"]["device"] == "cuda"
    assert report["sample"]["same_device"] is False
    assert 0 <= report["metrics"]["device_Fa"] < 1.e-4
    local = assess(EXAMPLE, dataset=WATER, device="cuda", reference_device=f"cuda:{torch.cuda.current_device()}")
    assert local["sample"]["same_device"] is True


def test_source_comparison_names_changed_scope_and_requires_same_limits():
    a, b = assess(design(False)), assess(design())
    assert compare_assessments(a, b)["changed_checks"] == {"continuity": [a["continuity"]["status"], "guarded"]}
    for key, value in (("limits", {"median_ms": 4}), ("max_neighbors", 10), ("metrics", {"median_ms": np.nan})):
        with pytest.raises(ValueError):
            compare_assessments(a, dict(b, **{key: value}))


def test_certify_shows_only_options_for_the_chosen_method(capsys):
    import argparse
    from enerzyme.certification.cli import add_arguments

    parser = argparse.ArgumentParser()
    add_arguments(parser.add_subparsers())
    for method in ("static", "risk", "roundoff", "vjp", "sampled", "static"):
        with pytest.raises(SystemExit) as e:
            parser.parse_args(["certify", "--method", method, "--help"])
        assert e.value.code == 0
        text = capsys.readouterr().out
        assert "enerzyme assess" in text and "--method" in text
        assert ("--adjoint-transfer" in text) == (method in ("roundoff", "vjp"))
        assert "--adjoint-caps" not in text
        assert ("--permutation" in text) == (method in ("static", "sampled"))
        assert ("--symmetry" in text) == (method in ("static", "sampled"))
        assert ("--max-probability" in text) == (method == "risk")

    for check in (True, False, True):
        with pytest.raises(SystemExit) as e:
            parser.parse_args(["precision", *(["--check-budgets"] if check else []), "--help"])
        assert e.value.code == 0
        text = capsys.readouterr().out
        assert "--change-tolerance" in text and "--tolerance" in text
        assert ("--check-at" in text) == ("undetermined" in text) == check
        assert ("--holdout-frames" in text) == ("--try-fp64-inputs" in text) == (not check)


def test_near_cutoff_precision_can_change_the_graph_despite_safe_window():
    # The same two directed rows lie just inside in FP64 and exactly on
    # the strict cutoff in FP32. No conclusion about the force jump follows.
    data = dict(Ra=[[0., 0., 0.], [5. - 1.e-8, 0., 0.], [0., .8, 0.]], Za=[6, 1, 8])
    opts = dict(dataset=data, limits={"cutoff_flips": 0})
    low = assess(design(), dtype=torch.float32, **opts)
    high = assess(design(), dtype=torch.float64, **opts)
    assert low["status"] == "fail" and low["continuity"]["status"] == "guarded"
    assert low["exceeded"] == ["cutoff_flips"] and low["metrics"]["cutoff_flips"] == 2
    witness = low["sample"]["neighborhood"]["witness"]
    assert witness["action"] == "input_precision"
    assert witness["count"] == 2
    stale = deepcopy(low)
    stale["metrics"]["cutoff_flips"] = 1
    with pytest.raises(ValueError, match="Stale assessment metrics"):
        compare_assessments(low, stale)
    assert witness["before"] < 5. == witness["after"]
    assert high["status"] == "pass" and high["metrics"]["cutoff_flips"] == 0
    assert high["sample"]["neighborhood"]["witness"] is None


def test_pair_force_errors_without_a_common_strict_cutoff():
    from example.compiler.paired import summarize
    from example.compiler.verify import build
    from ..recipe_models.test_recipe_tucip import tiny

    data = dict(WATER, Fa=np.zeros((3, 3)))
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(105)
        local = build(design(), False)
        cloud = tiny(num_layers=1)
    before, after = [json.loads(json.dumps(assess(net, dataset=data))) for net in (local, cloud)]
    assert before["sample"]["neighborhood"]["cutoff"] == 5.
    assert after["sample"]["neighborhood"] is None
    for left, right in ((before, after), (after, before)):
        diff = compare_assessments(left, right)
        delta = diff["candidate_minus_baseline"]
        assert delta["force_mae"] == right["metrics"]["force_mae"] - left["metrics"]["force_mae"]
        assert "cutoff_flips" not in delta
        assert "unavailable" in _summary(dict(right, comparison=diff))
    pairs = [("water", before, after)]
    assert "force_mae" in summarize(pairs, ["force_mae"])["summary"]
    assert not summarize(pairs, ["cutoff_flips"])["summary"]

    # Explicitly requested evidence and label errors are never optional.
    guarded, missing = [assess(net, dataset=data, limits={"cutoff_flips": 0}) for net in (local, cloud)]
    assert missing["status"] == "review" and "cutoff_flips" in missing["missing"]
    assert "cutoff_flips" not in compare_assessments(missing, missing)["candidate_minus_baseline"]
    with pytest.raises(ValueError, match="cutoff_flips"):
        compare_assessments(guarded, missing)
    with pytest.raises(ValueError, match="Missing comparison evidence"):
        compare_assessments(assess(EXAMPLE, dataset=data, dtype=torch.double), after)
    old = deepcopy(after)
    del old["sample"]["neighborhood"]
    compare_assessments(old, after)
    with pytest.raises(ValueError, match="cutoff_flips"):
        compare_assessments(old, before)


def test_paired_cutoff_counts_require_intact_evidence_and_the_same_radius():
    graph = dict(Ra=[[0., 0., 0.], [5. - 1.e-8, 0., 0.], [0., .8, 0.]], Za=[6, 1, 8])

    def pair(limits=None):
        return [assess(dict(design(), cutoff=r), dataset=graph, dtype=torch.float32, limits=limits) for r in (5., 6.)]

    a, b = pair()
    diff = compare_assessments(a, b)
    assert "cutoff_flips" not in diff["candidate_minus_baseline"]
    assert diff["unpaired_cutoff_flips"] == dict(baseline=dict(cutoff=5., count=2), candidate=dict(cutoff=6., count=0))
    assert compare_assessments(a, a)["candidate_minus_baseline"]["cutoff_flips"] == 0
    with pytest.raises(ValueError, match="same measured cutoff"):
        compare_assessments(*pair({"cutoff_flips": 0}))
    stale = deepcopy(a)
    del stale["metrics"]["cutoff_flips"]
    with pytest.raises(ValueError, match="Stale assessment metrics"):
        compare_assessments(stale, b)
    with pytest.raises(ValueError, match="cutoff_flips"):
        compare_assessments(dict(stale, schema=1), b)
    del stale["sample"]["neighborhood"]
    with pytest.raises(ValueError, match="cutoff_flips"):
        compare_assessments(b, stale)
    stale["sample"]["neighborhood"] = None
    with pytest.raises(ValueError, match="cutoff_flips"):
        compare_assessments(stale, a)
    stale = deepcopy(a)
    stale["sample"]["neighborhood"]["cutoff"] = float("nan")
    with pytest.raises(ValueError, match="cutoff_flips"):
        compare_assessments(stale, b)


def test_first_conditional_force_probe_reuses_the_stream_and_skips_jacobians(monkeypatch):
    from enerzyme.models.mp.recipe import response

    def skipped(*_):
        raise AssertionError("Full coordinate Jacobians have no role in a force gap.")

    monkeypatch.setattr(response, "_jacobian_norm", skipped)
    model = load_model("equiformer", block_backend="recipe", init_seed=105)
    from enerzyme.models.mp.fusion import compile_layers

    source = certify(model, WATER, method="response")
    assert source.status == "diagnostic" and "product_envelope" not in source.evidence
    compile_layers(model)
    report = assess(model, dataset=iter([WATER] * 3), indices=[1, 2], energy_scale=3.)
    probe = report["sample"]["gradient_probe"]
    assert report["sample"]["frames"] == 2 and probe["frame"] == 1
    assert probe["kinds"] == ["detached_max"] and probe["held_poles"] == 0
    assert probe["omitted_Fa"] == 3 * source.checks["Fa"]["gap"]
    assert "gradient_consistency" in report["review"]
    issues = report["contracts"]["gradient_consistency"]["issues"]
    assert issues[0]["kind"] == "detached_max" and issues[0]["occurrences"] > 0

    assert "softmax_receiver" in _summary(report)


def test_sparse_input_graph_reuses_periodic_images_and_labels(tmp_path):
    from ase import Atoms
    from ase.io import write
    from enerzyme.data.neighbor_list import cutoff_neighbor_list

    # Two directions to multiple images, including images of the atom itself.
    cell = np.diag([4., 19., 21.])
    pbc = [True, False, False]
    xyz = tmp_path / "periodic.extxyz"
    write(xyz, Atoms("OHH", positions=WATER["Ra"], cell=cell, pbc=pbc))
    path = tmp_path / "frames.npz"
    np.savez(path, z=WATER["Za"], R=[WATER["Ra"]], cell=cell, E=[1.])
    for sample, flags in ((xyz, pbc), (path, True), (dict(WATER, cell=cell), True)):
        # Explicit and generated graphs must use the same PBC, including row order.
        i, j, offsets = cutoff_neighbor_list(WATER["Ra"], 5.1, cell, flags)
        assert (i == j).any() and np.count_nonzero(offsets)
        expected = assess(EXAMPLE, dataset=dict(WATER, idx_i=i, idx_j=j, offsets=offsets))
        r = assess(EXAMPLE, dataset=sample, graph_radius=5.1)
        assert r["graph_radius"] == 5.1 and r["sample"]["directed_pairs"] == len(i)
        assert r["sample"]["graphs_sha256"] == expected["sample"]["graphs_sha256"]
        assert r["sample"]["labels"] == (["E"] if sample == path else [])
        assert r["metrics"] == expected["metrics"]
        with pytest.raises(ValueError, match="graph radius"):
            compare_assessments(expected, r)


@pytest.mark.parametrize("periodic", [False, True])
def test_contact_input_resolution_is_separate_from_the_fp64_work_probe(tmp_path, periodic):
    crossing = tmp_path / "single.npz"
    lengths = (4.99, 5.01)
    if periodic:
        np.savez(crossing, R=np.zeros((2, 1, 3)), z=[6], cell=[np.diag([d, 12., 12.]) for d in lengths])
    else:
        np.savez(crossing, R=[[[0, 0, 0], [d, 0, 0], [0, .8, 0]] for d in lengths], z=[6, 1, 8])
    opts = dict(trajectory=crossing, limits={"contact_unresolved": 0}, init_seed=47)
    narrow = assess(design(), dtype=torch.float32, **opts)
    assert narrow["status"] == "fail" and narrow["exceeded"] == ["contact_unresolved"]
    assert narrow["metrics"]["contact_unresolved"] == 1
    assert narrow["metrics"]["contact_work"] < 1.e-8
    assert narrow["contacts"]["dtype"] == "torch.float64"
    coarse, fine = narrow["contacts"]["input_resolution"]["summary"]
    assert coarse == dict(eps=1.e-3, tested=1, rounded=1, resolved=1)
    assert fine["eps"] == 1.e-6 and fine["rounded"] == fine["resolved"] == 0
    example = fine["first_unresolved"]
    assert example["step"] == 1 and example["leaving"] and not example["rounded"]
    assert example["distances"] == [[5., 5.], [5., 5.]]
    assert abs(example["shift"][0]) == periodic
    assert json.loads(json.dumps(narrow, allow_nan=False)) == narrow
    wide = assess(design(), dtype=torch.float64, **opts)
    assert wide["status"] == "pass" and wide["metrics"]["contact_unresolved"] == 0
    with pytest.raises(ValueError, match="input precision"):
        compare_assessments(narrow, wide)
    skipped = assess(design(), max_probes=0, **opts)
    assert skipped["status"] == "review" and "contact_unresolved" in skipped["missing"]
    assert "input_resolution" not in skipped["contacts"]
    with pytest.raises(ValueError, match="fully probed"):
        compare_assessments(narrow, skipped)


def test_cutoff_comparison_uses_graph_arithmetic_after_input_rounding(tmp_path):
    path = tmp_path / "triangle.npz"
    # The y coordinates differ by two FP32 ulps after casting. The strict
    # radial predicate at (4, 3 - ulp, 0) still rounds to exactly five.
    np.savez(path, R=[[[0, 0, 0], [4., y, 0]] for y in (2.92, 3.08)], z=[1, 6])
    result = assess(design(), trajectory=path, dtype=torch.float32, device="cpu")
    row = result["contacts"]["input_resolution"]["summary"][-1]
    assert row["rounded"] == row["tested"] == 1 and row["resolved"] == 0
    assert row["first_unresolved"]["rounded"]
    assert row["first_unresolved"]["distances"][0] == [5., 5.]
    assert result["status"] == "pass"  # A resolution requirement is opt-in.


def test_contact_probes_require_the_correct_cell_convention(tmp_path):
    path = tmp_path / "partial.npz"
    np.savez(path, z=WATER["Za"], R=[WATER["Ra"]] * 2, cell=np.diag([4., 5., 6.]), pbc=[1, 1, 0])
    assert assess(EXAMPLE, dataset=path, graph_radius=5.)["sample"]["directed_pairs"] > 6
    with pytest.raises(ValueError, match="fully periodic"):
        assess(EXAMPLE, trajectory=path)


def test_radius_never_overwrites_or_truncates_input_graphs():
    for kwargs in (dict(graph_radius=4.99), dict(graph_radius=float("nan")),
                   dict(graph_radius=True), dict(graph_radius=6., max_neighbors=3)):
        with pytest.raises(ValueError, match="graph_radius"):
            assess(EXAMPLE, dataset=WATER, **kwargs)
    for kwargs in (dict(idx_i=[1], idx_j=[2]), dict(offsets=[]), dict(pbc=True),
                   dict(pbc=[0, 0, 2]), dict(cell=[[0., 0., 0.]])):
        with pytest.raises(ValueError):
            assess(EXAMPLE, dataset=dict(WATER, **kwargs), graph_radius=5.)


def test_timed_assessment_records_the_deployed_graph_only_on_a_warmup(monkeypatch):
    from enerzyme.diagnostics import assessment, harness
    from enerzyme.models.mp import fusion_cost as cost
    from enerzyme.models.mp.fusion import compile_layers
    from ..compiler.test_recipe_node_replay import measured

    net = load_model(EXAMPLE.with_name("indexed_channels.yaml"), dtype=torch.double, init_seed=43)
    net.eval().requires_grad_(False)
    compile_layers(net, policy=cost.FusionPolicy(algebra=True))
    with cost.trace_fusions() as events:
        with cost.trace_fusions(include_unmeasured=False) as active:
            harness.force_step(net, molecular_graph(WATER))
        harness.force_step(net, molecular_graph(WATER))
    assert not active
    trial, = [e for e in events if e["workload"].get("operations") == ["indexed_cg"]]
    profile = dict(format=cost.FORMAT, records=[measured(trial)], algebra=True)
    compile_layers(net, policy=cost.FusionPolicy(profile))
    calls = []
    original = harness.force_step

    def timed(*args, **kwargs):
        calls.append(cost._AUDIT.get() is not None)
        return original(*args, **kwargs)

    monkeypatch.setattr(harness, "force_step", timed)
    other = dict(Za=[1, 1], Ra=[[0., 0., 0.], [1., 0., 0.]])
    report = assess(net, dataset=[WATER, other], all_frames=True, repeats=2)
    assert calls == [False, False, True, False, False] * 2
    hit, miss = report["sample"]["timing"]["graphs"]
    chosen, = hit["fusion_warmup"]["selected"]
    assert chosen == dict(rule="recipe_contractions", operations=["indexed_cg"],
                          graph_id=trial["workload"]["graph_id"])
    assert not miss["fusion_warmup"]["selected"]
    assert "Policy selected on 1/2 final warmups  indexed_cg" in assessment._summary(report)
    assert "First-call cost" not in assessment._summary(report)
    chosen["startup_alternative"] = dict(graph_id="alternative")
    assert "First-call cost changes the ranking on 1/2 warmups" in assessment._summary(report)
    del chosen["startup_alternative"]
    evidence = miss["fusion_warmup"]
    assert sum(evidence["declined"].values()) == evidence["considered"]
    assert "unmeasured workload" in evidence["declined"]
    assert "unmeasured workload 1" in assessment._summary(report)
    evidence.update(considered=3, declined={"outside measured edge range": 2, "workspace budget": 1})
    summary = assessment._summary(report)
    assert "outside measured edge range 1" in summary and "workspace budget 1" in summary
    evidence.update(considered=0, declined={})
    assert "no candidates reached the policy 1" in assessment._summary(report)
    evidence.pop("declined")
    evidence.update(considered=3)
    assert "Fallback warmups" not in assessment._summary(report)
    del miss["fusion_warmup"]
    assert "Policy selected" not in assessment._summary(report)


def test_timed_stream_uses_the_observed_dispatch_on_one_private_model(monkeypatch):
    from importlib import import_module

    from enerzyme.diagnostics import assessment
    from enerzyme.models.mp import calibration

    timing = import_module("enerzyme.diagnostics.benchmark")
    original, measure, probe = calibration._copy_model, timing._measure, assessment._probe
    copies, measured, tested = [], [], []

    def clone(model):
        copies.append(model)
        return original(model)

    def timed(net, *args, **kwargs):
        measured.append(net)
        return measure(net, *args, **kwargs)

    def observed(net, *args, **kwargs):
        tested.append(net)
        return probe(net, *args, **kwargs)

    net = load_model(EXAMPLE, init_seed=43).train()
    monkeypatch.setattr(calibration, "_copy_model", clone)
    monkeypatch.setattr(timing, "_measure", timed)
    monkeypatch.setattr(assessment, "_probe", observed)
    opts = dict(dataset=[WATER] * 4, all_frames=True, repeats=1)
    frozen = assess(net, **opts)
    assert copies == [net] and len(set(measured)) == 1 and measured == tested and len(tested) == 4
    assert frozen["sample"]["frozen"] and not any(p.requires_grad for p in measured[0].parameters())
    assert net.training and all(p.requires_grad for p in net.parameters())
    regular = assess(net, mode="eval", **opts)
    assert not regular["sample"]["frozen"]
    with pytest.raises(ValueError, match="frozen"):
        compare_assessments(frozen, regular)


@pytest.mark.parametrize("with_data", [False, True])
def test_frozen_weights_do_not_make_a_smaller_architecture(with_data):
    model = load_model(design(), init_seed=9, dtype=torch.float32)
    opts = dict(dataset=WATER) if with_data else {}
    total = sum(p.numel() for p in model.parameters())
    original = assess(model, **opts)
    frozen = assess(model.requires_grad_(False), **opts)
    assert original["total_parameters"] == frozen["total_parameters"] == total
    assert original["trainable_parameters"] == total > frozen["trainable_parameters"] == 0
    change = compare_assessments(original, frozen)
    assert change["parameter_change"] == -total and change["total_parameter_change"] == 0
    assert change["same_tensors"]["parameters"]
    text = _summary(dict(frozen, comparison=change))
    assert "E/F training can use" not in text
    assert "total parameter change +0" in text and f"trainable parameter change {-total:+,}" in text
    assert ("source checks only" in text) != with_data
    legacy = dict(original)
    del legacy["total_parameters"]
    assert "total_parameter_change" not in compare_assessments(legacy, frozen)
    with pytest.raises(ValueError, match="assessment report"):
        compare_assessments(dict(original, total_parameters=0), frozen)


@pytest.mark.parametrize("mode", ["train", "eval"])
def test_same_program_needs_the_same_trainable_subset(mode):
    model = load_model(design(), init_seed=9, dtype=torch.float32)
    options = dict(dataset=WATER, mode=mode)

    def measure(name):
        model.requires_grad_(False)
        model.get_parameter(name).requires_grad_(True)
        return assess(model, **options)

    a = measure("blocks.0.radial.op_filter.bias")
    b = measure("post_sequence.0.head.0.bias")
    assert a["trainable_parameters"] == b["trainable_parameters"] == 8
    assert a["model"] == b["model"]
    with pytest.raises(ValueError, match="same trainable parameters"):
        compare_assessments(a, b)
    # The names do not need to agree between different layouts.
    other = assess("schnet", init_seed=9, dtype=torch.float32, **options)
    assert compare_assessments(a, other)["parameter_change"] > 0
    legacy = deepcopy(a)
    del legacy["sample"]["trainable_parameters_sha256"]
    assert compare_assessments(legacy, a)["parameter_change"] == 0


def test_physical_terms_use_the_full_input_list_at_a_local_contact(tmp_path):
    trajectory = tmp_path / "pair-crossings.npz"
    xyz = [[[0., 0., 0.], [1.09, 0., 0.], [r, .1, .12]] for r in (4.87, 5.13, 5.82, 6.17, 6.9, 7.1)]
    np.savez(trajectory, z=[6, 1, 8], R=xyz)
    path = EXAMPLE.parents[2] / "enerzyme/config/recipe_schnet.yaml"
    net = load_model(path, init_seed=105, dtype=torch.float64)
    full = assess(net, trajectory=trajectory)
    assert full["contacts"]["input_pairs"] == "all"
    assert full["continuity"]["status"] == "guarded"
    assert full["metrics"]["contact_work"] < 1.e-10
    for radius in (5., 7.):
        cut = assess(net, trajectory=trajectory, cutoff=radius, graph_radius=radius,
                     limits={"contact_work": 1.e-5})
        assert cut["status"] == "fail" and cut["metrics"]["contact_work"] > 1.e-3
        assert cut["contacts"]["input_pairs"] == radius
        issues = [row["witness"] for row in cut["continuity"]["issues"]]
        assert {i["operation"] for i in issues} == {"ElectrostaticEnergyLayer", "GrimmeD3EnergyLayer"}
        assert all(i["reason"] == "truncated_pair_term" and i["cutoff"] == radius for i in issues)
    local = assess(net, trajectory=trajectory, graph_radius=7., cutoff=5.)
    assert local["status"] == "review" and local["metrics"]["contact_work"] < 1.e-10
    np.savez(trajectory, z=[6, 1, 8], R=xyz, cell=np.eye(3) * 20.)
    with pytest.raises(ValueError, match="pair terms"):
        assess(net, trajectory=trajectory)


def test_unknown_pair_coverage_cannot_pass_on_a_partial_molecule():
    net = load_model("schnet", block_backend="recipe", init_seed=105)
    data = dict(WATER, idx_i=[0, 1, 0, 2], idx_j=[1, 0, 2, 0])
    missing = assess(net, dataset=data)
    assert missing["status"] == "review" and "input_pair_coverage" in missing["missing"]
    assert missing["sample"]["first_noncomplete_graph"] == 0
    assert not assess(net, dataset=molecular_graph(WATER))["missing"]
    data.update(idx_i=[0, 1, 0, 2, 1, 1], idx_j=[1, 0, 2, 0, 2, 2])
    assert "input_pair_coverage" in assess(net, dataset=data)["missing"]


def test_cell_dependent_readouts_cannot_be_checked_on_image_offsets_alone():
    net = load_model(EXAMPLE.parents[2] / "enerzyme/config/recipe_penne.yaml", init_seed=105)
    with pytest.raises(ValueError, match="PBC flags"):
        assess(net, dataset=dict(WATER, cell=np.eye(3) * 50), graph_radius=12.)


def test_shuffle_adds_a_distinct_permutation_and_identifies_changed_probes():
    # A term coupling only the first and last atom survives reversal.
    # Any other nontrivial permutation on three atoms changes the pair.
    def endpoints(data, out):
        r = data["Ra"]
        e = (r[0] - r[-1]).square().sum()
        return dict(out, E=out["E"] + e, Fa=out["Fa"] - torch.autograd.grad(e, r)[0])

    model = load_model(EXAMPLE.with_name("angle_sum.yaml"), init_seed=31, dtype=torch.double)
    perturb_output(model, endpoints)
    graph = dict(Za=[1, 6, 8], Ra=[[0., 0., 0.], [1., 0., 0.], [0., 2., 0.]])
    # Find all three cases without fixing PyTorch's sequence across versions.
    cases = {}
    for i in range(64):
        order = torch.randperm(3, generator=torch.Generator().manual_seed(419 + i)).tolist()
        cases.setdefault({(0, 1, 2): 1, (2, 1, 0): -1}.get(tuple(order), 0), i)
    assert cases.keys() == {0, 1, -1}
    for shift, i in cases.items():
        controls = certify(model, graph, method="sampled", pairs=1, permutation=True, seed=419+i).evidence["controls"]
        assert controls.get("shuffle_shift", 0) == shift
        report = assess(model, dataset=[graph] * (i+1), indices=[i],
                        limits={"reverse_atoms_Fa": 1.e-8, "shuffle_atoms_Fa": 1.e-8})
        assert report["exceeded"] == ["shuffle_atoms_Fa"]
        assert report["metrics"]["shuffle_atoms_Fa"] == pytest.approx(controls["errors"]["shuffle_atoms"]["Fa"])
        sample = report["sample"]
        assert sample["control_maxima"]["shuffle_atoms"]["Fa"].get("shuffle_shift", 0) == shift
        legacy = deepcopy(report)
        legacy["sample"].pop("cyclic_shuffles", None)
        if shift:
            with pytest.raises(ValueError, match="cyclic_shuffles"):
                compare_assessments(legacy, report)
        else:
            assert not any(compare_assessments(legacy, report)["candidate_minus_baseline"].values())


def test_label_stream_keeps_unprobed_errors_and_separates_each_control(tmp_path):
    file = tmp_path / "weights.pt"
    torch.save({"model": load_model(EXAMPLE, init_seed=42).state_dict()}, file)
    frames = [dict(WATER, E=e, Fa=np.full((3, 3), e)) for e in (0., 100., 1., 2.)]
    opts = dict(checkpoint=file, all_frames=True, reference_device="cpu", repeats=1)
    full = assess(EXAMPLE, dataset=iter(frames), **opts)
    listed = assess(EXAMPLE, dataset=iter(frames), control_indices=[3, 0, 1, 2], **opts)
    assert listed["sample"]["control_indices"] == [0, 1, 2, 3]
    compare_assessments(full, listed)
    compare_assessments(listed, full)
    sample = assess(EXAMPLE, dataset=iter(frames), control_indices=[3, 2], **opts)
    assert sample["sample"]["frames"] == 4 and sample["sample"]["checked_frames"] == 2
    assert sample["sample"]["control_indices"] == [2, 3]
    for k in ("energy_mae_per_atom", "force_mae"):
        assert sample["metrics"][k] == full["metrics"][k]
    assert sample["sample"]["label_witnesses"]["Fa"]["frame"] == 1
    assert [t["frame"] for t in sample["sample"]["timing"]["graphs"]] == [2, 3]
    assert sample["sample"]["device_witnesses"] == dict(device_E=2, device_Fa=2)
    controls = sample["sample"]["control_maxima"]
    assert set(controls) == {"rotation", "inversion", "translation", "repeat",
                             "reverse_atoms", "shuffle_atoms", "reverse_edges"}
    for field in ("E", "Fa"):
        assert all(v[field]["frame"] in (2, 3) for v in controls.values())
        assert sample["metrics"]["repeat_" + field] == controls["repeat"][field]["value"]
        assert sample["metrics"]["symmetry_" + field] == max(
            v[field]["value"] for key, v in controls.items() if key != "repeat")
    with pytest.raises(ValueError, match="control_indices"):
        compare_assessments(full, sample)
    for bad in ([3, 3], [4], [], [-1], [True]):
        with pytest.raises(ValueError, match="control_indices"):
            assess(EXAMPLE, dataset=frames, all_frames=True, control_indices=bad)


def test_periodic_assessment_measures_tensor_labels_and_rotates_the_cell(tmp_path, monkeypatch, capsys):
    from enerzyme.models.mp.stress import energy_forces_stress
    from enerzyme.data.neighbor_list import cutoff_neighbor_list

    model = load_model(EXAMPLE, init_seed=6, dtype=torch.double)
    weights = tmp_path / "stress.pt"
    torch.save({"model": model.state_dict()}, weights)
    cell = np.array([[6.25, .4, -.3], [.0, 6., .25], [.0, -.2, 7.5]])
    x = np.array(WATER["Ra"])
    x[2] += cell[0]
    i, j, images = cutoff_neighbor_list(x, 5.1, cell, True)
    graph = molecular_graph(dict(WATER, Ra=x, idx_i=i, idx_j=j, offsets=images))
    sample = dict(graph, cell=torch.tensor(cell))
    full = energy_forces_stress(model, sample)
    scale = 2.5
    y = full["stress"].detach().numpy() * scale
    assert np.max(np.abs(y)) > 1e-7
    file = tmp_path / "periodic.npz"
    labels = np.stack([y, y.copy()])
    labels[1, 0, 1] += .9
    np.savez(file, cell=cell, z=WATER["Za"], R=[x, x], stress=labels)
    opts = dict(dataset=file, checkpoint=weights, dtype=torch.double, graph_radius=5.1, stress=True,
                energy_scale=scale, energy_shift=7., all_frames=True, control_indices=[0])
    r = assess(EXAMPLE, **opts, reference_device="cpu", repeats=1,
               limits={"stress_mae": .04, "reimage_stress": 1e-10})
    assert r["sample"]["reimage_frames"] == 1 and r["metrics"]["reimage_stress"] < 1e-10
    assert r["status"] == "fail" and r["exceeded"] == ["stress_mae"]
    assert r["sample"]["label_witnesses"]["stress"] == dict(frame=1, component="xy", error=pytest.approx(-.9))
    assert "worst residual -0.9 on frame 1  component xy" in _summary(r)
    assert r["metrics"]["stress_mae"] == pytest.approx(.05)
    assert r["metrics"]["device_stress"] == r["metrics"]["repeat_stress"] == 0.
    assert r["metrics"]["symmetry_stress"] < 1e-10 and r["metrics"]["median_ms"] > 0.
    assert r["contracts"]["stress"]["status"] == "certified"
    assert "stress" in r["sample"]["control_maxima"]["rotation"]
    static = certify(model, observables=["stress"])
    assert static.checks["stress"]["status"] == "certified"
    with pytest.raises(ValueError, match="observables"):
        certify(model, graph, method="sampled", observables=["stress"])
    monkeypatch.setattr(sys, "argv", ["enerzyme", "assess", str(EXAMPLE), "--json", "--dataset", str(file),
                                      "--stress", "--dtype", "float32", "--limit", "fp64_stress=0",
                                      "--limit", "reimage_stress=1", "--graph-radius", "5.1"])
    assert main() == 0
    data = json.loads(capsys.readouterr().out)
    assert "symmetry_stress" in data["metrics"] and "stress_mae" not in data["metrics"]
    assert data["metrics"]["reimage_stress"] < 1 and data["sample"]["fp64_control"]["action"] != "reimage"
    assert "fp64_control" in data["sample"]
    contact = data["sample"]["fp64_predictions"]["fp64_stress"]
    assert contact["value"] == data["metrics"]["fp64_stress"] > 0
    assert contact["index"] in range(9)
    line = next(line for line in _summary(data).splitlines() if line.startswith("Exceeded  fp64_stress="))
    assert f"on frame {contact['frame']}" in line and f"component {contact['index']} changed" in line


def test_stress_requires_periodic_images_for_an_atom_readout():
    from enerzyme.data.neighbor_list import cutoff_neighbor_list

    cell = np.eye(3) * 3.9
    i, j, offsets = cutoff_neighbor_list(WATER["Ra"], 5.1, cell, True)
    full = dict(WATER, cell=cell, idx_i=i, idx_j=j, offsets=offsets)
    opts = dict(stress=True, init_seed=1, dtype=torch.double, limits={"symmetry_stress": 1e-10})
    assert assess(EXAMPLE, dataset=full, **opts)["status"] == "pass"
    for bad in (dict(molecular_graph(WATER), cell=cell), dict(full, offsets=np.rint(offsets / 3.9))):
        # An ordinary molecular list and integer lattice shifts both pass
        # the symmetry test. Check coverage even outside the timed subset.
        report = assess(EXAMPLE, dataset=[full, bad], all_frames=True, control_indices=[0], **opts)
        assert report["status"] == "review" and "input_pair_coverage" in report["missing"]
        assert report["sample"]["short_pair_issue"]["frame"] == 1


@pytest.mark.parametrize("fault, wrapped", [("normal", True), ("omit", True), ("omit", False), ("detach", True)])
def test_opt_in_reimage_controls_distinguish_offsets_and_their_derivative(fault, wrapped, monkeypatch):
    from enerzyme.models.layers.geometry import DistanceLayer

    # A complete triclinic list. Atom 2 is across the second lattice plane.
    graph = molecular_graph(dict(Za=WATER["Za"], Ra=[[1., .25, 1.], [1.75, .875, 1.125], [.25, -.25, .875]]))
    cell = graph["Ra"].new_tensor([[12., 0., 0.], [1.25, 13., 0.], [.5, -.75, 14.]])
    shift = torch.zeros_like(graph["Ra"])
    if wrapped:
        shift[2] = cell[1]
    graph.update(cell=cell[None], Ra=graph["Ra"] + shift,
                 offsets=shift[graph["idx_i"]] - shift[graph["idx_j"]])
    original = DistanceLayer.get_output

    def geometry(self, Ra, idx_i, idx_j, offsets=None):
        # Emulate a faulty runtime kernel behind the same declared contract.
        if offsets is not None:
            offsets = None if fault == "omit" else offsets.detach()
        return original(self, Ra, idx_i, idx_j, offsets)

    if fault != "normal":
        monkeypatch.setattr(DistanceLayer, "get_output", geometry)
    args = dict(dataset=graph, stress=True, init_seed=105, dtype=torch.double)
    rigid = {f"symmetry_{k}": 1e-10 for k in ("E", "Fa", "stress")}
    old = assess(EXAMPLE, **args, limits=rigid)
    assert old["status"] == "pass" and "reimage" not in old["sample"]["control_maxima"]
    limits = {f"reimage_{k}": 1e-10 for k in ("E", "Fa", "stress")}
    report = assess(EXAMPLE, **args, limits={**rigid, **limits})
    assert all(report["metrics"][key] == value for key, value in old["metrics"].items())
    witness = report["sample"]["control_maxima"]["reimage"]["stress"]
    assert witness["incident_rows"] == 4
    if fault == "normal":
        assert witness["directed_flips"] == 0
    if wrapped:
        assert witness["atom"] == 2 and witness["shift"] == (-cell[1]).tolist()
    failed = {"normal": [], "omit": list(limits), "detach": ["reimage_stress"]}[fault]
    assert report["exceeded"] == failed and report["status"] == ("fail" if failed else "pass")


def test_reimage_chooses_the_same_witness_under_neighbor_reordering():
    from enerzyme.certification.controls import _reimage

    cell = torch.eye(3, dtype=torch.double) * 6
    graph = dict(molecular_graph(WATER), cell=cell)
    keys = ("idx_i", "idx_j", "offsets")
    graph["idx_i"] = torch.tensor([1, 0, 0, 0, 0])
    graph["idx_j"] = torch.tensor([0, 2, 1, 1, 0])
    graph["offsets"] = cell[[1, 0, 0, 1, 2]]
    order = torch.tensor([2, 1, 3, 4, 0])
    shuffled = dict(graph, **{k: graph[k][order] for k in keys})
    left, a = _reimage(graph, torch.float32)
    right, b = _reimage(shuffled, torch.float32)
    assert a == b and a["atom"] == 1 and a["shift"] == cell[1].tolist()
    for k in keys:
        assert torch.equal(left[k][order], right[k])


def test_reimage_requires_relative_motion_and_preserves_self_images():
    from enerzyme.certification.controls import _reimage

    cell = torch.eye(3, dtype=torch.double) * 12
    single = dict(molecular_graph(dict(Za=[8], Ra=[[0., 0., 0.]])), cell=cell)
    report = assess(EXAMPLE, dataset=single, stress=True, limits={"reimage_E": 1.})
    assert "reimage_E" in report["missing"] and report["sample"]["reimage_frames"] == 0
    pair = dict(molecular_graph(dict(Za=[8, 1], Ra=[[0., 0., 0.], [6., 6., 6.]], idx_i=[], idx_j=[])), cell=cell)
    moved, witness = _reimage(pair, torch.double)
    assert witness["incident_rows"] == 0 and not moved["Ra"].equal(pair["Ra"])
    assert moved["offsets"].shape == (0, 3)
    for k in ("idx_i", "idx_j"):
        pair[k] = torch.tensor([0, 0])
    pair["offsets"] = torch.stack([cell[0], -cell[0]])
    assert _reimage(pair, torch.double)[0]["offsets"].equal(pair["offsets"])


def test_periodic_assessment_preserves_full_cells_and_checks_explicit_images():
    graph = molecular_graph(WATER)
    with pytest.raises(ValueError, match="cell"):
        assess(EXAMPLE, dataset=graph, stress=True)
    with pytest.raises(ValueError, match="fully periodic"):
        assess(EXAMPLE, dataset=dict(graph, cell=np.eye(3), pbc=[1, 0, 1]), stress=True)
    with pytest.raises(ValueError, match="cell"):
        assess(EXAMPLE, dataset=dict(WATER, cell=np.eye(3)), stress=True)
    a = dict(graph, cell=np.eye(3) * 12)
    b = dict(a, cell=np.eye(3) * 13)
    ref = assess(EXAMPLE, dataset=a, stress=True, dtype=torch.double)
    test = assess(EXAMPLE, dataset=b, stress=True, dtype=torch.double)
    with pytest.raises(ValueError, match="graphs_sha256"):
        compare_assessments(ref, test)
    assert test["metrics"]["symmetry_stress"] < 1e-10
    with pytest.raises(ValueError, match="stress label"):
        assess(EXAMPLE, dataset=dict(a, stress=np.zeros(6)), stress=True)


@pytest.mark.parametrize("box", [{}, {"cell": np.eye(3) * 12., "pbc": [True, True, False]}])
def test_md_cutoff_replays_actual_ase_inputs_without_stress(monkeypatch, box):
    from types import SimpleNamespace
    from enerzyme.diagnostics import harness
    from enerzyme.diagnostics.calibration import _dataset_batches
    from enerzyme.models.mp.fusion import compile_layers
    from enerzyme.models.mp.fusion_cost import FORMAT, FusionPolicy, trace_fusions
    from enerzyme.models.mp.nn.md_kernels import md_inference_kernels

    graph = dict(WATER, **box)
    args = SimpleNamespace(mode="md", dataset=[graph], train_batch_size=1, graph_radius=5., stress=False, device="cpu")
    net = load_model(EXAMPLE.with_name("indexed_channels.yaml"), dtype=torch.float32, init_seed=241)
    net.eval().requires_grad_(False)
    (_, batch), = _dataset_batches(args, net, [0], torch.float32, None, None)
    compile_layers(net, policy=FusionPolicy(algebra=True))
    with md_inference_kernels(), trace_fusions() as events:
        harness.force_step(net, batch)
    event, = [e for e in events if e["workload"].get("operations") == ["indexed_cg"]]
    row = dict(event, verified=True, plain_ms=[2] * 3, candidate_ms=[1] * 3, first_ms=1)
    compile_layers(net, policy=FusionPolicy(dict(format=FORMAT, records=[row], mode="md", algebra=True)))

    original = harness.force_step
    calls = []

    def timed(model, data):
        for k in ("Ra", "idx_i", "idx_j", "offsets", "cell", "pbc"):
            torch.testing.assert_close(data[k], batch[k], rtol=0, atol=0)
        calls.append(1)
        return original(model, data)

    monkeypatch.setattr(harness, "force_step", timed)
    report = assess(net, dataset=[graph], graph_radius=5., mode="md", repeats=1, compare_fp64=True,
                    reference_device="cpu")
    assert calls and "fp64_control" in report["sample"]
    timing, = report["sample"]["timing"]["graphs"]
    hit, = timing["fusion_warmup"]["selected"]
    assert hit["operations"] == ["indexed_cg"] and not timing["disabled"]["fusion_warmup"]["selected"]
    assert not any("stress" in k for k in report["metrics"])


def test_md_radius_dictionary_rechecks_geometry_and_labels():
    model = load_model(EXAMPLE, init_seed=1542, dtype=torch.float32)
    frame = dict(WATER, E=1., Fa=np.zeros((3, 3)), cell=np.eye(3) * 12)

    def probe(**changes):
        return assess(model, dataset={**frame, **changes}, mode="md", graph_radius=5.)

    ref = probe()
    compare_assessments(ref, json.loads(json.dumps(probe(), allow_nan=False)))
    for change in (dict(cell=frame["cell"] * 2), dict(pbc=[1, 1, 0]), dict(Q=1.)):
        with pytest.raises(ValueError, match="graphs_sha256"):
            compare_assessments(ref, probe(**change))
    with pytest.raises(ValueError, match="labels_sha256"):
        compare_assessments(ref, probe(E=3.))
    for bad in (dict(pbc=[1, 0, 2]), dict(cell=np.zeros((3, 3))), dict(cell=[[1, 2, 3]])):
        with pytest.raises(ValueError):
            probe(**bad)


@pytest.mark.parametrize("periodic", [[], [1], [1, 2]])
def test_md_radius_reimage_uses_only_periodic_lattice_rows(periodic):
    cell = np.array([[7., 0., 0.], [0., 3., 0.], [0., .5, 4.]])
    flags = [int(i in periodic) for i in range(3)]
    if periodic:
        cell[0] = 0.
    frame = dict(WATER, cell=cell, pbc=flags)
    report = assess(EXAMPLE, dataset=frame, graph_radius=5.1, mode="md",
                    dtype=torch.double, init_seed=47, limits=dict(reimage_Fa=1e-10))
    if not periodic:
        assert report["sample"]["reimage_frames"] == 0 and "reimage_Fa" in report["missing"]
        return
    assert report["sample"]["reimage_frames"] == 1 and report["metrics"]["reimage_Fa"] < 1e-10
    shift = report["sample"]["control_maxima"]["reimage"]["Fa"]["shift"]
    assert shift[0] == 0 and (2 in periodic or not shift[2])
    assert any(shift) and "stress" not in report["metrics"]


def test_md_radius_keeps_the_box_for_a_model_that_reads_it():
    net = load_model(EXAMPLE.parents[2] / "enerzyme/config/recipe_penne.yaml", init_seed=105)
    report = assess(net, dataset=dict(WATER, cell=np.eye(3) * 50), mode="md", graph_radius=12.)
    assert "sample" in report and "prediction_failure" not in report["sample"]


def test_md_kernel_comparison_is_same_device_and_budgeted(monkeypatch):
    from enerzyme.diagnostics import assessment
    from enerzyme.models.mp.nn.md_kernels import md_kernel_settings

    original = assessment._pose
    settings = md_kernel_settings()

    def changed(model, args, q, **kwargs):
        energy, force = original(model, args, q, **kwargs)
        if md_kernel_settings()["enabled"] is False:
            force = force.clone()
            force[0, 1, 0] += .125
        return energy, force

    monkeypatch.setattr(assessment, "_pose", changed)
    report = assess(design(), dataset=[WATER, WATER], all_frames=True, control_indices=[1],
                    mode="md", energy_scale=2., reference_device="cpu", repeats=2, limits={"kernel_Fa": .1})
    assert md_kernel_settings() == settings
    assert report["exceeded"] == ["kernel_Fa"] and report["status"] == "fail"
    assert report["metrics"]["kernel_Fa"] == pytest.approx(.25)
    assert report["metrics"]["device_Fa"] == report["metrics"]["kernel_E"] == 0.
    sample = report["sample"]
    assert sample["kernel_witnesses"]["kernel_Fa"] == 1
    assert max(sample["pose_gaps"]["kernel_Fa"]) == pytest.approx(.25)
    assert sample["pose_gaps"]["device_Fa"] == [0., 0.]
    for name in ("device_Fa", "kernel_Fa"):
        stale = deepcopy(report)
        stale["metrics"][name] = .3
        with pytest.raises(ValueError, match="Stale assessment metrics"):
            compare_assessments(report, stale)
    row, = sample["timing"]["graphs"]
    assert row["frame"] == 1 and row["disabled"]["median_ms"] > 0
    assert sample["timing"]["median_speedup"] == row["disabled"]["median_ms"] / row["median_ms"]
    assert sample["kernel_dispatch"] == "untraced"
    stale = deepcopy(report)
    stale["sample"]["timing"]["median_speedup"] *= 2
    with pytest.raises(ValueError, match="median_speedup"):
        compare_assessments(report, stale)
    stale = deepcopy(report)
    stale["sample"]["timing"]["graphs"][0]["disabled"]["samples_ms"] = []
    with pytest.raises(ValueError, match="timing samples"):
        compare_assessments(report, stale)
    for ratio, interpretation in ((.8, "enabled slower"), (1., "tie"), (1.2, "enabled faster")):
        sample["timing"]["median_speedup"] = ratio
        text = assessment._summary(report)
        assert "Kernel dispatch was not traced" in text
        assert "on frame 1" in next(line for line in text.splitlines() if line.startswith("Exceeded  kernel_Fa="))
        assert "disabled/enabled" in text and interpretation in text
    with pytest.raises(ValueError, match="dataset"):
        assess(design(), mode="md")


def test_device_and_md_budgets_cover_both_target_identity_calls(monkeypatch):
    from enerzyme.certification import controls

    original, calls = controls._pose, []

    def transient(*args, **kwargs):
        e, f = original(*args, **kwargs)
        calls.append(1)
        if len(calls) == 2:
            f = f.clone()
            f[0, 1, 0] += .125
        return e, f

    monkeypatch.setattr(controls, "_pose", transient)
    opts = dict(dataset=WATER, mode="md", reference_device="cpu", dtype=torch.double, energy_scale=2.,
                limits=dict(device_Fa=1.e-4, kernel_Fa=1.e-4))
    report = assess(EXAMPLE, **opts)
    assert report["status"] == "fail" and report["exceeded"] == ["device_Fa", "kernel_Fa"]
    assert report["metrics"]["device_Fa"] == report["metrics"]["kernel_Fa"] == pytest.approx(.25)
    assert report["metrics"]["symmetry_Fa"] < 1.e-10
    assert report["sample"]["target_pose_calls"] == 2
    for count in (True, 0, 3, None):
        malformed = deepcopy(report)
        malformed["sample"]["target_pose_calls"] = count
        with pytest.raises(ValueError, match="target_pose_calls"):
            compare_assessments(malformed, malformed)
    old = deepcopy(report)
    old["sample"].pop("target_pose_calls")
    with pytest.raises(ValueError, match="target_pose_calls"):
        compare_assessments(old, report)
    exact = assess(EXAMPLE, **opts)
    old = deepcopy(exact)
    old["sample"].pop("target_pose_calls")
    assert not any(compare_assessments(exact, old)["candidate_minus_baseline"].values())


def test_md_kernel_stress_uses_the_same_periodic_inputs():
    report = assess(design(), dataset=dict(WATER, cell=8 * np.eye(3)), graph_radius=5.1, mode="md", stress=True)
    assert report["metrics"]["kernel_stress"] == 0.
    assert report["sample"]["kernel_witnesses"]["kernel_stress"] == 0
    assert report["sample"]["kernel_dispatch"] == "untraced" and "timing" not in report["sample"]
    assert "Kernel dispatch was not traced" in _summary(report)


@pytest.mark.parametrize("periodic", [False, True])
def test_training_gradients_are_checked_separately_from_force_outputs(monkeypatch, periodic):
    from importlib import import_module
    benchmark = import_module("enerzyme.diagnostics.benchmark")

    graph = dict(WATER, cell=8 * np.eye(3)) if periodic else WATER
    source = load_model(EXAMPLE, init_seed=23, dtype=torch.float64).train()
    opts = dict(dataset=[graph, graph], mode="train", reference_device="cpu", control_indices=[1],
                all_frames=True, stress=periodic, graph_radius=5.1 if periodic else None)
    before = torch.get_rng_state()
    baseline = assess(source, **opts)
    assert baseline["metrics"]["repeat_dL"] == baseline["metrics"]["device_dL"] == 0.
    assert ("sum(stress^2)" in _summary(baseline)) == periodic
    original = benchmark._training_gradients

    def perturbed(*args, **kwargs):
        for index, grads in enumerate(original(*args, **kwargs)):
            if index == 2:
                next(iter(grads.values())).view(-1)[2] += 1.
            yield grads

    monkeypatch.setattr(benchmark, "_training_gradients", perturbed)
    report = assess(source, **opts, repeats=3, limits={"device_dL": 0.})
    assert report["exceeded"] == ["device_dL"]
    assert report["metrics"]["device_Fa"] == 0.
    assert report["metrics"]["device_dL"] == report["metrics"]["repeat_dL"] > 0
    assert report["sample"]["training_gradients"]["repetitions"] == 3
    control = report["sample"]["training_gradients"]["device_dL"]
    assert control["frame"] == 1 and control["worst"]["index"] == 2 and control["relative_l2"] > 0
    assert control["repetition"] == 2
    assert [s["outside"] for s in control["samples"]] == [0, 0, 1]
    assert control["worst"]["name"] in _summary(report)
    assert source.training and all(p.grad is None for p in source.parameters())
    assert torch.equal(torch.get_rng_state(), before)


def test_training_order_control_preserves_periodic_images_and_loss():
    graph = dict(WATER, Ra=[[0., 0., 0.], [7.3, .6, 0.], [-.8, .3, .1]],
                 cell=8 * np.eye(3), Fa=np.full((3, 3), .2))
    model = load_model(EXAMPLE, init_seed=23, dtype=torch.float64)
    options = dict(mode="train", dataset=graph, stress=True, graph_radius=5.1,
                   loss_weights={"Fa": 3.}, reference_device="cpu")
    ordinary = assess(model, **options)
    assert "reverse_edges_dL" not in ordinary["metrics"]
    assert "device_repeat_dL" not in ordinary["metrics"]
    limits = dict(reverse_edges_dL=1.e-10, device_repeat_dL=0., device_dL=0.)
    report = assess(model, **options, limits=limits)
    assert report["status"] == "pass"
    result = report["sample"]["training_gradients"]
    for key, count in (("reverse_edges_dL", 2), ("device_repeat_dL", 1), ("device_dL", 2)):
        samples = result[key]["samples"]
        assert len(samples) == count
        assert max(s["error"] for s in samples) == report["metrics"][key] <= limits[key]
        assert all(s["outside"] == s["sign_changes_outside"] == 0 for s in samples)
    assert "Components over limit per comparison" in _summary(report)


def test_reference_drift_is_separate_from_a_target_failure(monkeypatch):
    from importlib import import_module

    benchmark = import_module("enerzyme.diagnostics.benchmark")
    run = benchmark._training_gradients
    seen = []

    def drift(model, graph, **options):
        seen.append(model)
        for index, values in enumerate(run(model, graph, **options)):
            if len(seen) == 1 and index == 1:
                next(iter(values.values())).flatten()[0] += 1.
            yield values

    monkeypatch.setattr(benchmark, "_training_gradients", drift)
    source = load_model(EXAMPLE, init_seed=23, dtype=torch.float64)
    result = assess(source, dataset=WATER, mode="train", reference_device="cpu",
                    limits=dict(device_repeat_dL=0., device_dL=0.))
    assert result["exceeded"] == ["device_repeat_dL"]
    assert "unstable_reference_gradient" in result["review"] and "device_dL" in result["missing"]
    assert "device_dL" not in result["metrics"] and result["metrics"]["repeat_dL"] == 0.
    gradients = result["sample"]["training_gradients"]
    assert gradients["device_repeat_dL"]["samples"][0]["outside"] == 1
    assert gradients["device_dL"]["worst"]["error"] == 0.


def test_no_distinct_order_is_missing_evidence_for_a_permutation_limit():
    net = load_model(EXAMPLE, init_seed=23, dtype=torch.double)
    pair = dict(Za=[1, 8], Ra=[[0., 0., 0.], [1., 0., 0.]])
    reverse = dict(WATER, idx_i=[0, 1, 0], idx_j=[2, 2, 2])
    for graph, action in ((pair, "shuffle_atoms"), (reverse, "reverse_edges")):
        key = action + "_Fa"
        limits = {key: 1.e-8}
        missing = assess(net, dataset=graph, limits=limits)
        assert missing["status"] == "review" and key in missing["missing"] and key not in missing["metrics"]
        assert action not in missing["sample"]["control_maxima"]
        assert f"{action} skipped on 1/1" in _summary(missing)
        mixed = assess(net, dataset=[graph, WATER], all_frames=True, limits=limits)
        assert key in mixed["metrics"] and mixed["sample"]["control_maxima"][action]["Fa"]["frame"] == 1
        old = deepcopy(mixed)
        assert old["sample"].pop("skipped_permutations")[action] == 1
        with pytest.raises(ValueError, match="skipped_permutations"):
            compare_assessments(old, mixed)


def test_edge_reordering_uses_image_offsets_at_the_actual_input_precision():
    from enerzyme.certification.controls import _reverse_edges

    graph = dict(idx_i=torch.tensor([0, 0]), idx_j=torch.tensor([1, 1]),
                 offsets=torch.tensor([[1., 0., 0.], [1. + 1.e-9, 0., 0.]], dtype=torch.double))
    assert _reverse_edges(graph, torch.float32) is None
    assert _reverse_edges(graph, torch.double)["offsets"].equal(graph["offsets"].flip(0))


def test_unavailable_training_step_cannot_erase_a_different_gradient_violation():
    net = load_model(EXAMPLE, init_seed=23, dtype=torch.float32)
    graph = molecular_graph(WATER)
    graph["Ra"] = graph["Ra"].float().requires_grad_()
    graph["offsets"] = graph["offsets"].float()
    perfect = dict(WATER, Fa=net.train()(graph)["Fa"].detach().double().tolist())
    net.eval()
    ordinary = dict(WATER, Fa=np.zeros((3, 3)))
    apart = dict(ordinary, Ra=[[0., 0., 0.], [8., 0., 0.], [0., 9., 0.]])
    options = dict(mode="train", all_frames=True, loss_weights={"Fa": 1}, limits={"fp64_dL": 0})
    isolated = assess(net, dataset=[apart], repeats=1, **options)
    assert isolated["status"] == "review" and "fp64_dL" in isolated["missing"]
    assert "disconnected" in _summary(isolated) and "timing" not in isolated["sample"]

    expected = assess(net, dataset=[ordinary], **options)
    assert expected["exceeded"] == ["fp64_dL"]
    for gap in (perfect, apart):
        for i, frames in enumerate(([ordinary, gap], [gap, ordinary])):
            r = assess(net, dataset=frames, **options)
            assert r["status"] == "fail" and r["exceeded"] == expected["exceeded"]
            assert r["metrics"]["fp64_dL"] == expected["metrics"]["fp64_dL"]
            assert "training_gradients" in r["missing"]
            rows = r["sample"]["training_gradients"]
            assert rows["frame"] == 1-i and rows["fp64_dL"]["frame"] == i
            assert "Training gradient fp64_dL" in _summary(r) and "unavailable" in _summary(r)
            with pytest.raises(ValueError, match="Incomplete gradient"):
                compare_assessments(r, r)


def test_no_training_reordering_evidence_when_rows_are_identical():
    source = load_model(EXAMPLE, init_seed=23, dtype=torch.float64)
    sample = dict(WATER, idx_i=[0], idx_j=[2])
    report = assess(source, dataset=sample, mode="train", limits=dict(reverse_edges_dL=1e-4))
    assert "reverse_edges_dL" in report["missing"]
    assert report["status"] == "review" and "reverse_edges_dL" not in report["metrics"]


def test_training_objective_is_explicit_even_with_matching_labels(tmp_path):
    path = EXAMPLE.with_name("angle_sum.yaml")
    model = load_model(path, init_seed=105, dtype=torch.double)
    checkpoint = tmp_path / "model.pt"
    torch.save(model.state_dict(), checkpoint)
    graph = molecular_graph(WATER)
    graph["Ra"].requires_grad_()
    out = model(graph)
    frame = dict(WATER, E=out["E"].item(), Fa=out["Fa"].detach())
    opts = dict(checkpoint=checkpoint, dataset=frame, mode="train", dtype=torch.double)
    default = assess(path, **opts)
    assert default["metrics"]["energy_mae_per_atom"] == default["metrics"]["force_mae"] == 0.
    assert default["sample"]["training_objective"] == "zero_target"
    assert default["sample"]["loss_signals"]["Fa"]["active"]
    assert "zero targets" in _summary(default) and "--loss" in _summary(default)

    supervised = assess(path, **opts, loss_weights={"E": 1., "Fa": 1.})
    assert supervised["sample"]["training_objective"] == "supervised"
    assert "training_gradients" in supervised["missing"] and "against labels" in _summary(supervised)
    for report in (default, supervised):
        old = deepcopy(report)
        del old["sample"]["training_objective"]
        compare_assessments(old, report)
        assert _summary(old) == _summary(report)
    with pytest.raises(ValueError, match="training_loss"):
        compare_assessments(default, supervised)
    supervised["sample"]["training_objective"] = "zero_target"
    with pytest.raises(ValueError, match="training_objective"):
        compare_assessments(default, supervised)


@pytest.mark.parametrize("periodic", [False, True])
def test_label_gradients_and_timing_use_the_same_physical_targets(monkeypatch, periodic):
    from enerzyme.models.mp import calibration
    from enerzyme.models.mp.stress import energy_forces_stress

    shift = float(2**36)
    frame = dict(WATER, E=shift + .5, Fa=np.arange(9).reshape(3, 3))
    weights = {"Fa": 1., "E": .05}
    graph = molecular_graph(WATER)
    model = load_model(EXAMPLE, init_seed=13, dtype=torch.double).train()
    if periodic:
        frame.update(cell=16. * np.eye(3), stress=np.eye(3))
        graph["cell"] = torch.as_tensor(frame["cell"])
        weights["stress"] = .2
        out = energy_forces_stress(model, graph)
    else:
        out = model(dict(graph, Ra=graph["Ra"].requires_grad_()))
    loss = .05 * (out["E"] - .25).square().mean()
    loss += (out["Fa"] - torch.as_tensor(frame["Fa"]).double()/2).square().mean()
    if periodic:
        loss += .2 * (out["stress"] - torch.eye(3, dtype=torch.double)/2).square().mean()
    loss.backward()
    expected = {k: p.grad for k, p in model.named_parameters() if p.grad is not None}
    model.zero_grad(set_to_none=True)
    step = calibration._force_step
    snapshots = []

    def record(net, *args, **kwargs):
        value = step(net, *args, **kwargs)
        snapshots.append({k: p.grad for k, p in net.named_parameters() if p.grad is not None})
        return value

    monkeypatch.setattr(calibration, "_force_step", record)
    r = assess(model, dataset=frame, stress=periodic, graph_radius=5.1 if periodic else None,
               mode="train", reference_device="cpu", energy_scale=2., energy_shift=shift,
               loss_weights=weights, repeats=2)
    assert len(snapshots) == 1 + 2 + 3 + 2  # reference, controls, warmup, timing
    for grads in snapshots:
        torch.testing.assert_close(grads, expected)
    assert r["sample"]["training_loss"] == dict(mean_square=weights, scale=2., shift=shift)
    assert r["metrics"]["device_dL"] == 0 and r["metrics"]["median_ms"] > 0
    assert all(p.grad is None for p in model.parameters())
    different = deepcopy(r)
    different["sample"]["training_loss"]["mean_square"]["Fa"] = 3.
    with pytest.raises(ValueError, match="training_loss"):
        compare_assessments(r, different)


@pytest.mark.parametrize("energy", ["E", "E_per_atom"])
def test_assess_training_uses_the_selected_collated_batch_for_loss_and_timing(monkeypatch, energy):
    from enerzyme.diagnostics.harness import make_batch
    from enerzyme.models.mp import calibration

    model = load_model(EXAMPLE, init_seed=54, dtype=torch.double).train()
    shift = 2.**35
    a = dict(WATER, E=shift + 1., Fa=np.arange(9).reshape(3, 3))
    b = dict(Za=[6, 1], Ra=[[.2, .15, .1], [1.35, -.56, .12]], E=[shift - 3.], Fa=np.ones((2, 3)))
    # One energy per molecule. Average the force error over all five
    # atoms, not the two separate molecule means.
    inputs = make_batch([dict(Ra=np.array(g["Ra"]), Za=np.array(g["Za"]), N=len(g["Za"])) for g in (a, b)])
    out = model(inputs)
    residual = out["E"] - torch.tensor([.5, -1.5])
    if energy == "E_per_atom":
        residual = residual / torch.tensor([3, 2])
    loss = .2 * residual.square().mean()
    loss = loss + (out["Fa"] - torch.from_numpy(np.concatenate([a["Fa"], b["Fa"]])) / 2.).square().mean()
    loss.backward()
    expected = {k: p.grad for k, p in model.named_parameters() if p.grad is not None}
    model.zero_grad(set_to_none=True)
    call, snapshots = calibration._force_step, []

    def record(net, *args, **kwargs):
        value = call(net, *args, **kwargs)
        snapshots.append({k: p.grad for k, p in net.named_parameters() if p.grad is not None})
        return value

    monkeypatch.setattr(calibration, "_force_step", record)
    report = assess(model, dataset=[b, a, a, b], all_frames=True, control_indices=[3, 1],
                    mode="train", train_batch_size=2, check_batch=True, reference_device="cpu",
                    loss_weights={energy: .2, "Fa": 1}, energy_scale=2., energy_shift=shift, repeats=1)
    sample = report["sample"]
    assert sample["loss_signals"][energy]["active"]
    other = deepcopy(report)
    other["sample"]["training_loss"]["shift"] += 1
    with pytest.raises(ValueError, match="training_loss"):
        compare_assessments(other, report)
    if energy == "E_per_atom":
        other = deepcopy(report)
        other["sample"]["training_loss"]["mean_square"] = {"E": .2, "Fa": 1.}
        with pytest.raises(ValueError, match="training_loss"):
            compare_assessments(other, report)
    assert len(snapshots) == 1 + 2 + 3 + 1
    for actual in snapshots:
        torch.testing.assert_close(actual, expected)
    assert sample["frames"] == 4 and sample["checked_frames"] == sample["train_batch_size"] == 2
    assert sample["batch_check"]["pairs"] == 1
    timing, = sample["timing"]["graphs"]
    assert timing["frames"] == sample["training_gradients"]["device_dL"]["frames"] == [1, 3]
    assert "frames [1, 3]" in _summary(report) and report["metrics"]["device_dL"] == 0.
    assert model.training and all(p.grad is None for p in model.parameters())
    other = deepcopy(report)
    del other["sample"]["train_batch_size"]
    with pytest.raises(ValueError, match="train_batch_size"):
        compare_assessments(other, report)


def test_training_batches_require_complete_controls_and_preserve_their_ids(tmp_path, monkeypatch, capsys):
    opts = dict(mode="train", dataset=[WATER] * 5, all_frames=True)
    for invalid in (True, 0, 2.5):
        with pytest.raises(ValueError, match="train_batch_size"):
            assess(EXAMPLE, train_batch_size=invalid, **opts)
    with pytest.raises(ValueError, match="whole number"):
        assess(EXAMPLE, train_batch_size=2, **opts)
    with pytest.raises(ValueError, match="train mode"):
        assess(EXAMPLE, train_batch_size=2, dataset=WATER)
    with pytest.raises(ValueError, match="without stress"):
        assess(EXAMPLE, train_batch_size=2, stress=True, **opts)
    with pytest.raises(ValueError, match="optional inputs"):
        assess(EXAMPLE, mode="train", train_batch_size=2, dataset=[WATER, dict(WATER, Q=1.)], all_frames=True)
    path = tmp_path / "train.json"
    path.write_text(json.dumps([WATER] * 5))
    monkeypatch.setattr(sys, "argv", ["enerzyme", "assess", str(EXAMPLE), "--dataset", str(path), "--all-frames",
                                     "--control-frames", "0", "1", "2", "4", "--train-batch-size", "2", "--mode",
                                     "train", "--json", "--dtype", "float32", "--compare-fp64", "--repeats", "1"])
    assert main() == 0
    sample = json.loads(capsys.readouterr().out)["sample"]
    assert [v["frames"] for v in sample["timing"]["graphs"]] == [[0, 1], [2, 4]]
    assert sample["training_gradients"]["fp64_dL"]["frames"] in ([0, 1], [2, 4])


@pytest.mark.parametrize("weights", [None, {"E": 0.1, "Fa": 1.0}])
def test_energy_bias_cannot_hide_a_missing_force_loss_path(weights):
    net = load_model(EXAMPLE.with_name("angle_sum.yaml"), init_seed=31, dtype=torch.float32)
    net.requires_grad_(False)
    net.post_sequence[0].head[1].bias.requires_grad_(True)
    sample = dict(WATER, E=8., Fa=np.ones((3, 3)))
    opts = dict(mode="train", dataset=sample, loss_weights=weights, compare_fp64=True)
    report = assess(net, **opts)
    signals = report["sample"]["loss_signals"]
    assert report["status"] == "review" and "Fa_loss_signal" in report["missing"]
    assert report["sample"]["nonzero_force_controls"] and "fp64_dL" in report["metrics"]
    assert signals["E"]["active"] and not signals["Fa"]["active"]
    assert "Fa loss gradient on frame 0" in _summary(report)
    with pytest.raises(ValueError, match="Incomplete gradient coverage"):
        compare_assessments(report, report)
    timing = deepcopy(report)
    timing["metrics"] = {"median_ms": 1.}
    with pytest.raises(ValueError, match="loss signals"):
        compare_assessments(timing, timing)
    net.requires_grad_(True)
    trained = assess(net, **opts)
    assert trained["sample"]["loss_signals"]["Fa"]["active"]
    assert "Fa_loss_signal" not in trained["missing"]
    assert all(p.grad is None for p in net.parameters())


def test_single_device_loss_checks_repeats_without_timing_or_a_second_device():
    record = assess(EXAMPLE, dataset=dict(WATER, Fa=np.zeros((3, 3))),
                    mode="train", loss_weights={"Fa": 1.}, limits={"repeat_dL": 0})
    assert "device_dL" not in record["metrics"] and record["metrics"]["repeat_dL"] == 0
    assert "timing" not in record["sample"] and record["sample"]["training_gradients"]["repetitions"] == 2
    text = _summary(record)
    assert not record["invalid"] and "Training gradient repeat_dL" in text
    assert "all compared components agree" in text and "Components over limit per comparison" in text
    with pytest.raises(ValueError, match="dataset"):
        assess(EXAMPLE, mode="train")


def test_scalar_cusp_tracks_live_packed_inputs_and_reused_blocks():
    spec = design()
    spec["schema"] = 2
    ops = spec["blocks"]["exchange"]["ops"]
    ops[-1:] = [
        ["packed", "irreps_pack", "x", "x"],
        ["length", "irreps_norm", "packed", {"component_shift": 0.01, "offset": 1.}],
        ["delta", "linear", "length", "C"],
        ["hidden", "add", "x", "delta"],
        ["state", "add", "hidden", "incoming"],
    ]
    # The first pass sees element embeddings only. One exchange later
    # the same source line sees geometry-dependent values.
    report = assess(spec, init_seed=43)
    site, = report["branch_risks"]["scalar_cusps"]
    assert site["value"] == "1.exchange.length" and site["source"] == "1.exchange.packed"
    assert site["input_slices"] == [[0, 16]] and site["threshold"] == -0.01
    assert site["operation"] == "irreps_norm"
    assert "1.exchange.packed near -0.01" in _summary(report)
    assert any("shifted input crosses zero" in item for item in report["assumptions"])
    assert report["contracts"]["gradient_consistency"]["status"] == "certified"
    ops[-4][-1]["smoothing"] = 1.e-5
    assert "branch_risks" not in assess(spec, init_seed=43)


@pytest.mark.parametrize("reference", [None, "cpu"])
def test_nonfinite_force_loss_is_a_witness_even_when_forces_are_finite(reference, monkeypatch, tmp_path, capsys):
    spec = yaml.safe_load((EXAMPLE.parents[2] / "enerzyme/config/recipes/moment_normalization.yaml").read_text())
    # The fourth atom has no neighbors. The unsmoothed length has a
    # singular derivative when the entire vector copy is zero.
    graph = dict(Za=[8, 1, 1, 6], Ra=[*WATER["Ra"], [9., 1., 2.]])
    options = dict(dataset=graph, mode="train", reference_device=reference, repeats=1, init_seed=43)
    ordinary = assess(spec, **options)
    assert not ordinary["invalid"] and "median_ms" in ordinary["metrics"]
    assert "training_gradients" in ordinary["missing"]  # batch statistics changed
    assert "branch_risks" not in ordinary
    for op in spec["blocks"]["moments"]["ops"]:
        if op[1] in ("irreps_norm", "irreps_shifted_layer_norm"):
            op[-1] = {}
    report = assess(spec, **options)
    assert report["status"] == "fail" and report["invalid"] == ["training_gradients"]
    site, = report["branch_risks"]["scalar_cusps"]
    assert site["threshold"] == 0 and site["input_slices"] == [[0, 8]]  # exclude vector copies
    assert not report["exceeded"] and "timing" not in report["sample"]
    if reference is None:
        from enerzyme.models.mp.fusion import compile_layers
        from enerzyme.models.mp.fusion_cost import FusionPolicy

        model = load_model(spec, init_seed=43, dtype=torch.float32)
        compile_layers(model, policy=FusionPolicy(algebra=True, max_variants=4))
        plan = model.layer_plan
        adaptive = assess(model, dataset=graph, mode="train", repeats=1)
        assert model.layer_plan is plan
        assert adaptive["status"] == "fail" and adaptive["invalid"] == ["training_gradients"]
        assert adaptive["branch_risks"] == report["branch_risks"]
        assert adaptive["branch_risk_scope"] == "source only"
        assert "selected path" in _summary(adaptive)
        assert all(check["status"] == "undetermined" for check in adaptive["contracts"].values())
    assert "repeat_dL" not in report["metrics"] and report["metrics"]["repeat_Fa"] == 0
    witness = report["sample"]["training_gradients"]["failure"]
    assert witness["kind"] == "gradient" and witness["value"] == "nan"
    assert witness["name"] in _summary(report)
    json.dumps(report, allow_nan=False)
    with pytest.raises(ValueError, match="Incomplete gradient coverage"):
        compare_assessments(report, report)

    if reference is None:
        # A failed backward has no timing to pair. Keep its diagnostic and exit code.
        source, data, baseline, output = (tmp_path / f for f in ("model.yaml", "atoms.json", "base.json", "out.json"))
        source.write_text(yaml.safe_dump(spec))
        data.write_text(json.dumps(graph))
        baseline.write_text(json.dumps(assess(EXAMPLE, **options)))
        monkeypatch.setattr(sys, "argv", ["enerzyme", "assess", str(source), "--dataset", str(data),
                                          "--mode", "train", "--repeats", "1", "--init-seed", "43",
                                          "--baseline", str(baseline), "--output", str(output), "--require-pass", "--json"])
        assert main() == 1
        saved = json.loads(output.read_text())
        assert saved == json.loads(capsys.readouterr().out)
        assert saved["status"] == "fail" and saved["sample"]["training_gradients"]["failure"] == witness
        assert "comparison" not in saved and "train" in saved["comparison_skipped"].lower()

        # The smooth model changes batch statistics. Preserve its individual
        # timing without comparing it to a step with complete gradient checks.
        from enerzyme.diagnostics import assessment

        with pytest.raises(ValueError, match="Incomplete gradient"):
            compare_assessments(json.loads(baseline.read_text()), ordinary)
        monkeypatch.setattr(assessment, "assess", lambda *a, **kw: deepcopy(ordinary))
        output.unlink()
        assert main() == 1
        saved = json.loads(output.read_text())
        assert saved == json.loads(capsys.readouterr().out)
        assert saved["status"] == "review" and saved["metrics"] == ordinary["metrics"]
        assert "comparison" not in saved and "Incomplete gradient" in saved["comparison_skipped"]
        baseline.write_text(json.dumps(ordinary))
        output.unlink()
        assert main() == 2 and not output.exists()  # A bad baseline is still a request error.


@pytest.mark.parametrize("periodic", [False, True])
def test_fp64_training_control_uses_rounded_graph_and_supervised_loss(monkeypatch, periodic):
    from enerzyme.models.mp import calibration

    frame = dict(WATER, Fa=np.eye(3), E=float(2**36) + .5)
    if periodic:
        frame.update(cell=np.eye(3) * 16, stress=np.eye(3))
    opts = dict(mode="train", reference_device="cpu", all_frames=True, control_indices=[1], dataset=[frame, frame],
                energy_shift=2**36, energy_scale=3., stress=periodic, graph_radius=5.2 if periodic else None,
                loss_weights={"E": .2, "Fa": 1.})
    source = load_model(EXAMPLE, dtype=torch.float, init_seed=30)
    seen = []
    orig = calibration._force_step

    def log(model, data, *args, targets, **kwargs):
        x = data["Ra"]
        seen.append(x.dtype)
        assert torch.equal(x, torch.tensor(frame["Ra"], dtype=torch.float32).to(x))
        assert targets[0][2].item() == torch.tensor(.5 / 3., dtype=x.dtype).item()
        return orig(model, data, *args, targets=targets, **kwargs)

    monkeypatch.setattr(calibration, "_force_step", log)
    result = assess(source, limits={"fp64_dL": 0.}, **opts)
    assert seen.count(torch.double) == 3 and seen.count(torch.float) == 3
    metrics = result["metrics"]
    assert result["exceeded"] == ["fp64_dL"]
    assert metrics["repeat_dL"] == metrics["device_dL"] == metrics["fp64_repeat_dL"] == 0.
    row = result["sample"]["training_gradients"]["fp64_dL"]
    assert row["frame"] == 1 and 0 < row["worst"]["error"] == metrics["fp64_dL"]
    split = row["split"]
    assert abs(split["loss_signal"] + split["model_response"]) == pytest.approx(metrics["fp64_dL"])
    assert list(split["loss_signal_by_output"]) == ["E", "Fa"]
    assert sum(split["loss_signal_by_output"].values()) == pytest.approx(split["loss_signal"])
    assert "Loss signal by output" in _summary(result)
    assert "Signed error" in _summary(result)
    text = _summary(result)
    assert row["worst"]["name"] in text and text.count("Training gradient ") == 1
    for key in ("repeat_dL", "device_dL", "fp64_repeat_dL"):
        assert f"{key}=0" in text
    assert all(p.grad is None for p in source.parameters())


@pytest.mark.parametrize("slope", [True, False])
def test_supervised_gradient_split_changes_only_the_seed(slope, monkeypatch):
    from importlib import import_module

    benchmark = import_module("enerzyme.diagnostics.benchmark")

    class Scalar(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.tensor([2.], dtype=torch.float32))

        def forward(self, data):
            e = self.w
            if e.dtype == torch.float32:
                # Same prediction with twice the derivative, or the original
                # derivative with a different prediction.
                e = 2 * e - 2 if slope else e + 1
            return {"E": e, "Fa": data["Ra"] * 0.}

    def check(bound):
        rows, gaps = benchmark._compare_training_gradients(
            Scalar().eval(), None, dict(Ra=torch.zeros(1, 3)), 2,
            [("E", 1., torch.tensor([1.5], dtype=torch.float64))],
            high=Scalar().double().eval(), limits={"fp64_dL": bound},
        )
        assert not gaps
        return rows["fp64_dL"]

    row = check(0.)
    assert row["split"] == dict(fp64_with_target_seed=1. if slope else 3.,
                                loss_signal=0. if slope else 1., model_response=.5 if slope else 0.)

    def unsupported(*args):
        raise (RuntimeError if slope else AssertionError)("No separate backward available")

    monkeypatch.setattr(benchmark, "_gradient_split", unsupported)
    assert "split_unavailable" not in check(1.)
    fallback = check(0.)
    assert fallback["worst"] == row["worst"] and "No separate backward" in fallback["split_unavailable"]


@pytest.mark.parametrize("block_partial", [False, True])
def test_signal_by_output_detects_opposing_energy_and_force_errors(block_partial):
    from enerzyme.diagnostics.benchmark import _compare_training_gradients

    class Mixed(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.tensor([2.], dtype=torch.float32))

        def forward(self, data):
            e = f = self.w
            if self.w.dtype == torch.float32:
                e, f = e + 3, f - 1
            elif block_partial:
                def hook(g):
                    if torch.allclose(g, g.new_tensor([14.])):
                        raise RuntimeError("unsupported partial seed")
                self.w.register_hook(hook)
            return {"E": e, "Fa": f.expand_as(data["Ra"])}

    # Deliberately provide forces first. The high gradient is 4+4 and
    # replacing E, then Fa gives 10+4, then 10+2. All Jacobians agree.
    terms = [("Fa", 1., torch.zeros(1, 3)), ("E_per_atom", 1., torch.zeros(1))]
    rows, gaps = _compare_training_gradients(
        Mixed().eval(), None, dict(Ra=torch.zeros(1, 3), N=[1]), 2, terms,
        high=Mixed().double().eval(), limits={"fp64_dL": 0.},
    )
    assert not gaps
    split = rows["fp64_dL"]["split"]
    assert split["loss_signal"] == pytest.approx(4/9)
    assert split["model_response"] == pytest.approx(0, abs=1.e-7)
    if block_partial:
        assert "loss_signal_by_output" not in split
        assert "unsupported partial seed" in split["by_output_unavailable"]
    else:
        assert list(split["loss_signal_by_output"]) == ["E", "Fa"]
        assert split["loss_signal_by_output"] == pytest.approx({"E": 6/9, "Fa": -2/9})


def test_supervised_split_preserves_backward_hooks_and_singleton_energy_shapes():
    from enerzyme.diagnostics.benchmark import _compare_training_gradients

    class Scalar(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.tensor([2.], dtype=torch.float32))
            self.registered = False

        def forward(self, data):
            if not self.registered:
                def scale(p):
                    p.grad.mul_(2)
                self.w.register_post_accumulate_grad_hook(scale)
                self.registered = True
            e = self.w[0] if self.w.dtype == torch.double else 2 * self.w - 2
            return {"E": e, "Fa": data["Ra"].detach()}

    target = torch.tensor([1.5], dtype=torch.double)
    rows, gaps = _compare_training_gradients(
        Scalar().eval(), None, dict(Ra=torch.zeros(1, 3), N=[1]), 2,
        [("E", .25, target), ("E_per_atom", .75, target)],
        high=Scalar().double().eval(), limits={"fp64_dL": 0.},
    )
    assert not gaps
    # Both energies and both upstreams match. Only the derivative differs.
    assert rows["fp64_dL"]["split"] == dict(fp64_with_target_seed=2., loss_signal=0., model_response=2/3)


@pytest.mark.parametrize("drift", ["target", "reference", "replay"])
def test_supervised_split_requires_repeatable_predictions_even_at_equal_gradients(drift):
    from enerzyme.diagnostics.benchmark import _compare_training_gradients

    calls = 0

    class Scalar(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.tensor([2.], dtype=torch.float32))

        def forward(self, data):
            nonlocal calls
            wide = self.w.dtype == torch.double
            calls += int(wide)
            e = self.w if wide else self.w + 1
            # Changing sign preserves d(E^2)/dw while reversing the upstream.
            if (wide and calls == (2 if drift == "reference" else 4) and drift != "target"
                    or not wide and drift == "target" and not hasattr(self, "seen")):
                e = -e
            self.seen = True
            return {"E": e, "Fa": data["Ra"] * 0.}

    rows, gaps = _compare_training_gradients(
        Scalar().eval(), None, dict(Ra=torch.zeros(1, 3)), 2, [("E", 1., torch.zeros(1))],
        high=Scalar().double().eval(), limits={"fp64_dL": 0.},
    )
    assert not gaps and rows["repeat_dL"]["worst"]["error"] == rows["fp64_repeat_dL"]["worst"]["error"] == 0.
    row = rows["fp64_dL"]
    assert row["worst"]["error"] == .4 and "split" not in row and "predictions" in row["split_unavailable"]


def test_original_pose_budget_uses_both_recorded_calls_and_rounded_inputs(monkeypatch):
    from enerzyme.certification import controls
    from enerzyme.diagnostics import assessment

    # The selected graph is frame 1. Its second call alone has a transient
    # force error. No other action or reference should inherit that error.
    candidate, control = controls._pose, assessment._pose
    low, high = [], []

    def transient(*args, **kwargs):
        e, f = candidate(*args, **kwargs)
        low.append(args[1]["Ra"].detach().clone())
        if len(low) == 2:
            f = f.clone()
            f[0, 1, 2] += 1.
        return e, f

    def observe(*args, **kwargs):
        if kwargs.get("require_double"):
            high.append(args[1]["Ra"].detach().clone())
        return control(*args, **kwargs)

    monkeypatch.setattr(controls, "_pose", transient)
    monkeypatch.setattr(assessment, "_pose", observe)
    report = assess(EXAMPLE, init_seed=9, dataset=[WATER, WATER], control_indices=[1], all_frames=True,
                    dtype=torch.float, energy_scale=2., limits={"fp64_Fa": .01, "fp64_E": 1., "fp64_repeat_Fa": 0.})
    assert report["exceeded"] == ["fp64_Fa"]
    assert torch.equal(high[0], low[0].double()) and torch.equal(high[1], low[1].double())
    assert not torch.equal(high[0], torch.tensor(WATER["Ra"], dtype=torch.double))
    site = report["sample"]["fp64_predictions"]["fp64_Fa"]
    assert (site["frame"], site["repetition"], site["index"]) == (1, 1, 5)
    assert site["shape"] == [1, 3, 3]
    assert site["value"] == report["metrics"]["fp64_Fa"] == pytest.approx(2., abs=1e-5)
    assert site["difference"] == pytest.approx(2., abs=1e-5)
    assert report["metrics"]["fp64_repeat_Fa"] == 0.
    assert compare_assessments(report, report)["candidate_minus_baseline"]["fp64_Fa"] == 0.


@pytest.mark.parametrize("charge", [0., .1])
def test_fp64_replay_reuses_only_identical_inputs_and_keeps_both_controls(monkeypatch, charge):
    from enerzyme.certification import controls
    from enerzyme.diagnostics import assessment

    candidate, high = controls._pose, assessment._pose
    seen = []

    def translation(net, graph, *args, **kwargs):
        e, f = candidate(net, graph, *args, **kwargs)
        # Force the same witness with exactly representable coordinates.
        return e, f + (1. if graph["Ra"][0, 0] == .25 else 0.)

    def observe(net, graph, *args, **kwargs):
        seen.append((float(graph["Ra"][0, 0].detach()), graph["Q"].item()))
        return high(net, graph, *args, **kwargs)

    monkeypatch.setattr(controls, "_pose", translation)
    monkeypatch.setattr(assessment, "_pose", observe)
    graph = dict(Za=[8, 1, 1], Ra=[[0., 0., 0.], [1., 0., 0.], [0., .5, 0.]], Q=charge)
    report = assess(EXAMPLE, dataset=graph, dtype=torch.float32, compare_fp64=True)
    assert report["sample"]["fp64_control"]["action"] == "translation"
    rounded = float(torch.tensor(charge, dtype=torch.float32))
    assert seen[:2] == [(0., rounded)] * 2
    # Even a difference in an auxiliary field needs distinct executions.
    extra = [(0., charge), (.25, charge)] if charge != rounded else []
    assert sorted(seen[2:]) == sorted([(.25, rounded), *extra])


def test_drifting_promoted_force_leaves_only_its_own_field_open(monkeypatch):
    from enerzyme.diagnostics import assessment

    original = assessment._pose
    calls = 0

    def drift(*args, **kwargs):
        nonlocal calls
        e, f = original(*args, **kwargs)
        if kwargs.get("require_double"):
            calls += 1
            if calls == 2:
                f = f + 1.
        return e, f

    monkeypatch.setattr(assessment, "_pose", drift)
    result = assess(EXAMPLE, init_seed=9, dataset=WATER, dtype=torch.float,
                    limits={"fp64_E": 1., "fp64_Fa": 1.e-3})
    assert result["status"] == "review" and not result["exceeded"]
    assert result["missing"] == ["fp64_Fa"] and "unstable_fp64_Fa" in result["review"]
    assert "fp64_Fa" not in result["metrics"] and "fp64_E" in result["metrics"]
    assert result["sample"]["fp64_predictions"]["fp64_repeat_Fa"]["value"] == pytest.approx(3.)


@pytest.mark.parametrize("drift_size, limits", [
    (.001, {"fp64_dL": 1.e-10}),
    (1.e-9, {"fp64_dL": .1, "fp64_repeat_dL": 1.e-10}),
])
def test_fp64_control_drift_does_not_convict_the_target(monkeypatch, drift_size, limits):
    from importlib import import_module

    benchmark = import_module("enerzyme.diagnostics.benchmark")
    original = benchmark._training_gradients

    def drift(*args, **kwargs):
        for i, grads in enumerate(original(*args, **kwargs)):
            if kwargs.get("require_double") and i == 2:
                first = next(iter(grads.values()))
                first.add_(drift_size * (1 + first.abs()))
            yield grads

    monkeypatch.setattr(benchmark, "_training_gradients", drift)
    result = assess(EXAMPLE, dtype=torch.float, init_seed=1, dataset=WATER, mode="train",
                    compare_fp64=True, limits=limits)
    if "fp64_repeat_dL" in limits:
        assert result["exceeded"] == ["fp64_repeat_dL"]
    else:
        assert result["status"] == "review" and not result["exceeded"]
    assert "unstable_fp64_gradient" in result["review"] and "fp64_dL" in result["missing"]
    assert result["metrics"]["fp64_repeat_dL"] == pytest.approx(drift_size)
    evidence = result["sample"]["training_gradients"]
    assert evidence["fp64_repeat_dL"]["repetition"] == 2 and "fp64_dL" in evidence


def test_norm_ratio_overflow_does_not_hide_component_witness(monkeypatch):
    from importlib import import_module

    def gradients(model, graph, **kwargs):
        size = 1.e-300 if kwargs.get("require_double") else 1.e30
        for _ in range(kwargs["repeats"]):
            yield {"weight": torch.tensor([size, -size], dtype=torch.double)}

    monkeypatch.setattr(import_module("enerzyme.diagnostics.benchmark"), "_training_gradients", gradients)
    report = assess(EXAMPLE, init_seed=105, dtype=torch.float32, dataset=WATER, mode="train",
                    compare_fp64=True, limits={"fp64_dL": 1.e-4})
    assert report["status"] == "fail" and report["exceeded"] == ["fp64_dL"]
    assert report["metrics"]["fp64_dL"] == 1.e30
    assert "relative L2 outside FP64 range" in _summary(report)
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize("lost", ["device", "fp64"])
def test_unavailable_reference_preserves_independent_controls_and_closes_rng_scopes(monkeypatch, lost):
    from importlib import import_module

    benchmark = import_module("enerzyme.diagnostics.benchmark")
    original = benchmark._training_gradients
    calls, pending = [], set()

    def gradients(model, graph, **kwargs):
        assert not pending  # A lazy backward still owns the process RNG state.
        phase = ("device", "fp64", "target", "reversed")[len(calls)]
        calls.append(phase)
        pending.add(phase)
        try:
            for grads in original(model, graph, **kwargs):
                if phase == lost:
                    for value in grads.values():
                        value.zero_()
                elif phase == "reversed":
                    next(iter(grads.values())).add_(1.)
                yield grads
        finally:
            pending.remove(phase)

    monkeypatch.setattr(benchmark, "_training_gradients", gradients)
    result = assess(EXAMPLE, init_seed=105, dtype=torch.float32, dataset=WATER, mode="train",
                    reference_device="cpu", compare_fp64=True,
                    limits={"reverse_edges_dL": 1.e-4, "device_repeat_dL": 1.e-3})
    assert not pending and calls == ["device", "fp64", "target", "reversed"]
    assert result["status"] == "fail" and result["exceeded"] == ["reverse_edges_dL"]
    assert "training_gradients" in result["missing"]
    assert lost + "_dL" not in result["metrics"]
    assert lost + "_repeat_dL" not in result["metrics"]
    other = "device" if lost == "fp64" else "fp64"
    assert {other + "_dL", other + "_repeat_dL", "repeat_dL"} <= result["metrics"].keys()
    assert "zero training gradient" in result["sample"]["training_gradients"]["reason"]
    with pytest.raises(ValueError, match="Incomplete gradient"):
        compare_assessments(result, result)


def test_bad_training_reference_alone_keeps_the_decision_open(monkeypatch):
    from importlib import import_module
    benchmark = import_module("enerzyme.diagnostics.benchmark")
    original = benchmark._training_gradients
    calls = []

    def faulty(*args, repeats, **kwargs):
        calls.append(repeats)
        if repeats == 1:
            raise benchmark.NonfiniteTraining("gradient", "reference_weight", 3, float("inf"), 0)
        yield from original(*args, repeats=repeats, **kwargs)

    monkeypatch.setattr(benchmark, "_training_gradients", faulty)
    report = assess(EXAMPLE, dataset=WATER, mode="train", reference_device="cpu")
    assert report["status"] == "review" and not report["invalid"] and calls == [1, 2]
    assert "reference_weight[3]" in report["sample"]["training_gradients"]["reason"]
    assert "device_dL" not in report["metrics"]


def test_supervised_probe_rejects_ambiguous_loss_and_requires_labels(tmp_path, monkeypatch, capsys):
    opts = dict(dataset=WATER, mode="train", reference_device="cpu")
    for weights in ({}, {"E": -1}, {"stress": 1}, {"Fa": float("inf")}):
        with pytest.raises(ValueError, match="loss weights"):
            assess(EXAMPLE, loss_weights=weights, **opts)
    with pytest.raises(ValueError, match="Missing labels"):
        assess(EXAMPLE, loss_weights={"E": 1}, **opts)
    with pytest.raises(ValueError, match="train mode"):
        assess(EXAMPLE, loss_weights={"Fa": 1}, dataset=WATER)
    x = tmp_path / "labels.json"
    x.write_text(json.dumps(dict(WATER, E=2**36 + .75)))
    monkeypatch.setattr(sys, "argv", ["enerzyme", "assess", str(EXAMPLE), "--json", "--dataset", str(x),
                                     "--mode", "train", "--reference-device", "cpu", "--energy-shift", str(2**36),
                                     "--loss", "E=.05"])
    assert main() == 0
    result = json.loads(capsys.readouterr().out)
    assert result["sample"]["training_loss"]["mean_square"] == {"E": .05}
    assert result["sample"]["training_objective"] == "supervised"
    assert result["metrics"]["device_dL"] == 0.


def test_independent_training_masks_leave_comparison_open(monkeypatch):
    from enerzyme.models.mp import calibration

    orig = calibration._force_step

    def stochastic(model, *args, **kwargs):
        if model.training:
            torch.rand(1)
        return orig(model, *args, **kwargs)

    monkeypatch.setattr(calibration, "_force_step", stochastic)
    state = torch.get_rng_state()
    report = assess(design(), dataset=WATER, mode="train", reference_device="cpu")
    assert "training_gradients" in report["missing"] and report["status"] == "review"
    assert "device_dL" not in report["metrics"]
    assert "random" in report["sample"]["training_gradients"]["reason"]
    assert torch.equal(torch.get_rng_state(), state)


def test_batch_observations_check_only_control_frames_in_both_orders(tmp_path, monkeypatch, capsys):
    # Different sizes, nonzero metadata, local cluster IDs and explicit
    # directed edges ensure packing keeps the original graph.
    a = dict(WATER, Q=1., S=0., cluster_ids=[0, 1, 1], idx_i=[0, 1], idx_j=[1, 0],
             offsets=[[.1, .2, .3], [-.1, -.2, -.3]])
    b = dict(Za=[6, 7], Ra=[[.2, .15, .1], [1.35, -.56, .12]], Q=-1., S=1., cluster_ids=[0, 0])
    path = tmp_path / "pairs.json"
    path.write_text(json.dumps([a, WATER, b, a]))
    monkeypatch.setattr(sys, "argv", ["enerzyme", "assess", str(EXAMPLE), "--dataset", str(path), "--all-frames",
                                     "--control-frames", "0", "2", "3", "--check-batch", "--json",
                                     "--dtype", "float64"])
    assert main() == 0
    r = json.loads(capsys.readouterr().out)
    assert r["sample"]["batch_check"]["pairs"] == 2
    assert r["metrics"]["batch_E"] < 1e-10 and r["metrics"]["batch_Fa"] < 1e-10
    assert not any("batch" in k for k in r["sample"]["control_maxima"])
    assert r["sample"]["frames"] == 4


def test_batch_limit_finds_a_defect_in_the_second_slot(monkeypatch):
    model = load_model(EXAMPLE, init_seed=31, dtype=torch.double)
    forward = type(model).forward

    def perturbed(self, fields, *args, **kwargs):
        out = forward(self, fields, *args, **kwargs)
        if fields["N"] == [2, 3]:
            out["E"] = out["E"].clone()
            out["E"][1] += .125
            out["Fa"] = out["Fa"].clone()
            out["Fa"][-1, 0] += .25
        return out

    monkeypatch.setattr(type(model), "forward", perturbed)
    pair = dict(Za=[6, 7], Ra=[[.2, .15, .1], [1.35, -.56, .12]])
    r = assess(model, dataset=[WATER, pair], all_frames=True, energy_scale=2., energy_shift=1e9,
               limits={"batch_E": .1, "batch_Fa": .2})
    assert r["status"] == "fail" and set(r["exceeded"]) == {"batch_E", "batch_Fa"}
    for name, value in (("E", .25), ("Fa", .5)):
        worst = r["sample"]["batch_check"][name]
        assert (worst["frame"], worst["partner"], worst["slot"]) == (0, 1, 1)
        assert worst["value"] == pytest.approx(value)
        if name == "Fa":
            assert worst["reference_norm"] > 0.
        assert r["metrics"]["batch_" + name] == pytest.approx(value)
        assert r["metrics"]["symmetry_" + name] < 1e-10


    # A mismatched optional input on an earlier pair does not excuse
    # the batch coupling on a later, comparable pair.
    partial = assess(model, dataset=[dict(WATER, Q=1.), WATER, pair], all_frames=True,
                     energy_scale=2., energy_shift=1e9, limits={"batch_E": .1, "batch_Fa": .2})
    assert partial["exceeded"] == r["exceeded"] and "batch_check" in partial["missing"]
    assert partial["sample"]["batch_check"]["pairs"] == 1
    assert partial["sample"]["batch_check"]["Fa"]["frame"] == 1


def test_batch_check_requires_a_valid_partner():
    for dataset in ([WATER], [WATER, dict(WATER, Q=1.)]):
        r = assess(EXAMPLE, dataset=dataset, all_frames=True, check_batch=True)
        assert "batch_check" in r["missing"] and r["status"] == "review"
        assert "reason" in r["sample"]["batch_check"] and "batch_E" not in r["metrics"]
    with pytest.raises(ValueError, match="without stress"):
        assess(EXAMPLE, dataset=WATER, check_batch=True, stress=True)


def test_batch_cross_derivative_detects_exchange_cancelled_by_total_energy(monkeypatch):
    model = load_model(EXAMPLE, init_seed=23, dtype=torch.double)
    forward = type(model).forward

    def exchanged(self, fields, *args, **kwargs):
        out = forward(self, fields, *args, **kwargs)
        if len(fields["N"]) == 2:
            # Zero at these coordinates. The two terms also cancel
            # identically in the energy sum used by the force head.
            x = fields["Ra"]
            transfer = x[0, 0] - x[fields["N"][0], 0]
            out["E"] = out["E"] + torch.stack([transfer, -transfer]).reshape_as(out["E"])
        return out

    monkeypatch.setattr(type(model), "forward", exchanged)
    pair = dict(Za=[6, 7], Ra=[[0., .15, .1], [1.35, -.56, .12]])
    r = assess(model, dataset=[WATER, pair], all_frames=True, energy_scale=3.,
               limits={"batch_E": 1e-10, "batch_Fa": 1e-10, "batch_cross_Fa": 0.})
    assert r["status"] == "fail" and r["exceeded"] == ["batch_cross_Fa"]
    assert r["metrics"]["batch_cross_Fa"] == 3.
    assert r["sample"]["batch_check"]["cross_Fa"]["partner"] == 1

    line = next(s for s in _summary(r).splitlines() if s.startswith("Exceeded  batch_cross_Fa="))
    assert "on frame 0 (slot 0) with frame 1" in line


@pytest.mark.parametrize("broken", ["shape", "disconnected"])
@pytest.mark.parametrize("leak", [False, True])
def test_partial_batch_check_keeps_measured_failures(monkeypatch, tmp_path, broken, leak):
    from example.compiler.paired import summarize

    checkpoint = tmp_path / "net.pt"
    torch.save({"model": load_model(EXAMPLE, init_seed=17).state_dict()}, checkpoint)
    model = load_model(EXAMPLE, checkpoint=checkpoint, dtype=torch.double)
    forward = type(model).forward

    def partial(self, fields, *args, **kwargs):
        out = forward(self, fields, *args, **kwargs)
        if len(fields["N"]) == 2:
            energy = out["E"]
            if fields["N"][0] == 2:
                out["E"] = energy[:1] if broken == "shape" else energy.detach()
            elif leak:
                # Zero here. Only the second energy reads coordinates of its partner.
                out["E"] = torch.stack([energy[0].detach(), energy[1] + fields["Ra"][0, 0]])
        return out

    monkeypatch.setattr(type(model), "forward", partial)
    pair = dict(Za=[6, 7], Ra=[[0., .15, .1], [1.35, -.56, .12]])
    for frames in ([pair, WATER], [WATER, pair]):
        r = assess(model, dataset=frames, all_frames=True, limits={"batch_cross_Fa": 0.})
        assert r["sample"]["batch_check"]["pairs"] == int(broken != "shape")
        assert r["missing"] and r["status"] == ("fail" if leak else "review")
        if leak:
            assert r["exceeded"] == ["batch_cross_Fa"] and r["metrics"]["batch_cross_Fa"] == 1.
            assert r["sample"]["batch_check"]["cross_Fa"]["slot"] == 1
        with pytest.raises(ValueError, match="Incomplete gradient or batch"):
            compare_assessments(r, r)
        result = summarize([("pair", r, r)], ["batch_E"])
        assert "pair" in result["incomplete"] and not result["summary"]


def test_unconnected_batch_gradient_stays_unknown(monkeypatch):
    model = load_model(EXAMPLE, init_seed=17, dtype=torch.double)
    forward = type(model).forward

    def disconnected(self, fields, *args, **kwargs):
        out = forward(self, fields, *args, **kwargs)
        return dict(out, E=out["E"].detach())

    monkeypatch.setattr(type(model), "forward", disconnected)
    r = assess(model, dataset=[WATER, WATER], all_frames=True, check_batch=True)
    assert r["status"] == "review" and "batch_cross_Fa" in r["missing"]
    assert "batch_cross_Fa" not in r["metrics"] and "disconnected" in r["sample"]["batch_check"]
    with pytest.raises(ValueError, match="Incomplete gradient or batch"):
        compare_assessments(r, r)


@pytest.mark.parametrize("gap", [0., .2])
def test_fp64_prediction_drift_is_local_to_one_frame(monkeypatch, gap):
    from enerzyme.diagnostics import assessment

    original = assessment._pose
    count = 0

    def drift(model, graph, q, **kwargs):
        nonlocal count
        e, f = original(model, graph, q, **kwargs)
        if kwargs.get("require_double"):
            if graph["Q"].item():
                count += 1
                f = f + count  # the larger apparent error has a moving reference
            else:
                f = f + gap
        return e, f

    monkeypatch.setattr(assessment, "_pose", drift)
    good, bad = dict(WATER, Q=0), dict(WATER, Q=1)
    for i, frames in enumerate(([good, bad], [bad, good])):
        count = 0
        r = assess(EXAMPLE, dtype=torch.float, dataset=frames, all_frames=True,
                   limits={"fp64_Fa": .01, "fp64_E": 1.})
        assert r["status"] == ("fail" if gap else "review")
        assert r["exceeded"] == (["fp64_Fa"] if gap else [])
        assert "unstable_fp64_Fa" in r["review"] and "fp64_E" in r["metrics"]
        assert r["sample"]["fp64_predictions"]["fp64_Fa"]["frame"] == 1 - i
        assert r["sample"]["partial_references"]["fp64_Fa"]["frame"] == i
        assert "fp64_Fa with stable references only" in assessment._summary(r)
        if gap:
            assert r["metrics"]["fp64_Fa"] == pytest.approx(3 * gap, abs=1.e-4)
            line = next(s for s in assessment._summary(r).splitlines() if s.startswith("Exceeded  fp64_Fa="))
            assert f"on frame {i}" in line
        else:
            assert "fp64_Fa" in r["missing"] and "fp64_Fa" not in r["metrics"]
        with pytest.raises(ValueError, match="Incomplete reference"):
            compare_assessments(r, r)


@pytest.mark.parametrize("device", [False, True])
@pytest.mark.parametrize("gap", [0., .2])
def test_gradient_drift_is_local_to_one_step(monkeypatch, device, gap):
    from importlib import import_module

    benchmark = import_module("enerzyme.diagnostics.benchmark")
    original = benchmark._training_gradients
    key = "device_dL" if device else "fp64_dL"
    limits = {key: .01}
    if device:
        limits["device_repeat_dL"] = .4  # exceed only the tighter direct budget
    reference = None

    def gradients(model, graph, **kwargs):
        nonlocal reference
        if reference is None:
            reference = model
        noisy = bool(graph["Q"][0])
        for j, grads in enumerate(original(model, graph, **kwargs)):
            first = next(iter(grads.values()))
            if model is reference:
                first.fill_(1.5 if noisy and j else 1.)
            else:
                first.fill_(3. if noisy else 1. + gap)
            yield grads

    monkeypatch.setattr(benchmark, "_training_gradients", gradients)
    good, bad = dict(WATER, Q=0), dict(WATER, Q=1)
    for i, frames in enumerate(([good, bad], [bad, good])):
        reference = None
        batch = [f for f in frames for _ in range(2)]
        r = assess(EXAMPLE, dtype=torch.float, dataset=batch, all_frames=True, mode="train", train_batch_size=2,
                   reference_device="cpu" if device else None, limits=limits)
        assert r["status"] == ("fail" if gap else "review")
        assert r["exceeded"] == ([key] if gap else [])
        assert ("unstable_reference_gradient" if device else "unstable_fp64_gradient") in r["review"]
        indices = ([0, 1], [2, 3])
        assert r["sample"]["training_gradients"][key]["frames"] == indices[1 - i]
        assert r["sample"]["partial_references"][key]["frames"] == indices[i]
        if gap:
            assert r["metrics"][key] == pytest.approx(gap / 2)
        else:
            assert key in r["missing"] and key not in r["metrics"]
        with pytest.raises(ValueError, match="Incomplete reference"):
            compare_assessments(r, r)
