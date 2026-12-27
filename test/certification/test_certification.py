"""Public offline checks, model provenance and CLI semantics."""

import json
import sys
from pathlib import Path

import pytest
import torch

from enerzyme import certify
from enerzyme.certification import CertificationReport, load_model, molecular_graph
from enerzyme.certification.report import budget

CONFIG = Path(__file__).resolve().parents[2] / "enerzyme" / "config"


def molecule():
    return dict(Za=[8, 1, 1], Ra=[[.17, .23, .1], [.92, .57, .03], [-.15, 1.07, .27]])


def test_default_static_check_and_standalone_recipe():
    state = torch.get_rng_state()
    for src in ("schnet", CONFIG / "recipes" / "vector.yaml"):
        r = certify(src, symmetry="E(3)", permutation=True)
        assert isinstance(r, CertificationReport)
        assert r.status == "certified" and r.method == "static"
        assert json.loads(r.to_json())["schema_version"] == 1
        assert r.checks["Fa"]["actions"]["permutation"] == "certified"
        assert "source" in r.summary() and r.assumptions
    assert torch.equal(state, torch.get_rng_state())


@pytest.mark.parametrize("command", ["assess", "certify"])
def test_cli_reports_each_blocking_action_without_upgrading_a_local_violation(command, tmp_path, monkeypatch, capsys):
    from enerzyme.certification import read_reports
    from enerzyme.cli import main
    from enerzyme.diagnostics.assessment import _summary

    source = CONFIG / "recipe_dpa4.yaml"
    path = tmp_path / "report.jsonl"
    args = ["enerzyme", command, str(source), "--symmetry", "E(3)"]
    monkeypatch.setattr(sys, "argv", args)
    assert main() == 0
    text = capsys.readouterr().out
    assert text.count("inversion violated at blocks.first.ops[6] (focus_so2_linear)") == 1
    assert text.index("inversion violated") < text.index("rotation unknown")
    assert "Local rule" in text and "[6 occurrences]" in text and " Path:" not in text

    monkeypatch.setattr(sys, "argv", [*args, "--require-pass", "--json", "--output", str(path)])
    assert main() == 1
    record = json.loads(path.read_text())
    assert json.loads(capsys.readouterr().out) == record
    if command == "assess":
        assert record["status"] == "review" and record["review"] == ["E", "Fa"]
        assert text.strip() == _summary(record)
        checks = record["contracts"]
    else:
        saved, = read_reports(path)
        assert saved.status == "undetermined" and text.strip() == saved.summary()
        checks = record["checks"]
    issue, = [i for i in checks["Fa"]["issues"] if i["status"] == "violated"]
    assert issue["occurrences"] == 6 and issue["trace"] and " Path:" in checks["Fa"]["reason"]


def test_standalone_export_matches_assessment_and_calibration(tmp_path, monkeypatch, capsys):
    from enerzyme.certification.inputs import model_digest
    from enerzyme.diagnostics.harness import recipe_pipeline
    from enerzyme.models.mp.recipe.__main__ import main

    src = CONFIG / "recipes" / "vector.yaml"
    monkeypatch.setattr(sys, "argv", ["recipe", str(src), "--modelhub"])
    main()
    exported = tmp_path / "pipeline.yaml"
    exported.write_text(capsys.readouterr().out)
    _, standalone = recipe_pipeline(src)
    _, pipeline = recipe_pipeline(exported)
    assert pipeline == dict(standalone, optimize=True, fuse_edges=True, use_cartesian=False)
    assert model_digest(load_model(src, init_seed=42)) == model_digest(load_model(exported, init_seed=42))


@pytest.mark.parametrize("backend", ["native", "recipe"])
def test_direct_module_retains_its_preset_on_a_shared_core(backend):
    from enerzyme.models.ff import build_model

    model = build_model("efa", build_params={"block_backend": backend}, verbose=0)
    report = certify(model)
    assert report.metadata["architecture"] == "efa"
    assert report.metadata["core"] == type(model).__name__
    assert report.metadata["block_backend"] == backend
    assert f"Block backend  {backend}" in report.summary()
    assert "weights" not in report.metadata


def test_assumptions_cannot_turn_into_an_unconditional_result():
    m = load_model("equiformer_v2", init_seed=105)
    assert certify(m).status == "undetermined"
    r = certify(m, assume_spherical_activation=True)
    assert r.status == "conditional" and r.checks["Fa"]["sites"]
    assert json.loads(r.to_json())["evidence"]["spherical_assumptions"]
    assert certify("allscaip").status == "undetermined"


def test_derivative_and_rewrite_verdicts_require_their_own_contracts():
    model = load_model(CONFIG / "recipe_painn.yaml", init_seed=91)
    r = certify(model, verify_rewrites=True, gradient_consistency=True)
    assert r.status == r.checks["rewrites"]["status"] == r.checks["gradient_consistency"]["status"] == "certified"
    assert json.loads(r.to_json())["evidence"]["rewrites"]["scope"] == "recipe_ir"
    # There is no static recipe rewrite to verify on an ordinary native preset.
    r = certify("schnet", verify_rewrites=True)
    assert r.status == r.checks["rewrites"]["status"] == "undetermined"
    assert r.checks["E"]["status"] == "certified"


def test_modelhub_checkpoint_ema_and_unrounded_fp64(tmp_path):
    from torch_ema import ExponentialMovingAverage

    cfg = tmp_path / "config.yaml"
    cfg.write_text("Modelhub:\n  internal_FFs:\n    potential:\n      architecture: schnet\n")
    m = load_model(cfg, ff_id="potential", init_seed=9, dtype=torch.double)
    with torch.no_grad():
        next(m.parameters()).flatten()[0] = 1.+2.**-40
    avg = ExponentialMovingAverage(m.parameters(), decay=.9)
    with torch.no_grad():
        next(m.parameters()).flatten()[0] = .5+2.**-39
    ckpt = tmp_path / "model.pth"
    torch.save(dict(model_state_dict=m.state_dict(), ema_state_dict=avg.state_dict()), ckpt)
    stored = load_model(cfg, ff_id="potential", checkpoint=ckpt, weights="stored")
    deployed = load_model(cfg, ff_id="potential", checkpoint=ckpt)
    assert next(stored.parameters()).flatten()[0].item() == .5+2.**-39
    assert next(deployed.parameters()).flatten()[0].item() == 1.+2.**-40
    assert certify(deployed).metadata["weights"] == "EMA"
    assert certify(stored).metadata["weights"] == "stored"
    torch.save(dict(wrong=torch.ones(3)), ckpt)
    with pytest.raises((RuntimeError, ValueError)):
        load_model(cfg, ff_id="potential", checkpoint=ckpt)


def test_checkpoint_cannot_resize_species_tables_or_broadcast_ema(tmp_path):
    from torch_ema import ExponentialMovingAverage

    m = load_model("schnet", init_seed=9)
    path = tmp_path / "invalid.pt"
    state = m.state_dict()
    name = next(k for k in state if k.endswith("embedding.weight"))
    table = state[name]
    for value in (table[:-1], torch.cat([table, table[:1]])):
        torch.save({**state, name: value}, path)
        with pytest.raises(ValueError, match="shape.*embedding"):
            load_model("schnet", checkpoint=path)
    avg = ExponentialMovingAverage(m.parameters(), decay=.9).state_dict()
    avg["shadow_params"][0] = torch.tensor(1.)
    torch.save(dict(model_state_dict=state, ema_state_dict=avg), path)
    with pytest.raises(ValueError, match="shape for EMA"):
        load_model("schnet", checkpoint=path)
    assert certify("schnet", checkpoint=path, weights="stored").status == "certified"
    avg["shadow_params"] = []
    torch.save(dict(model_state_dict=state, ema_state_dict=avg), path)
    with pytest.raises(ValueError, match="EMA shadow"):
        load_model("schnet", checkpoint=path)


def test_conflicting_aliases_and_nonfinite_state_are_rejected(tmp_path):
    m = load_model("spookynet", init_seed=9, dtype=torch.double)
    path = tmp_path / "invalid.pt"
    seen = set()
    for name, value in m.state_dict(keep_vars=True).items():
        if id(value) in seen and value.is_floating_point():
            break
        seen.add(id(value))
    else:
        pytest.fail("Expected a tied tensor")
    state = m.state_dict()
    torch.save({**state, name: value.detach() + 1}, path)
    with pytest.raises(ValueError, match="shared tensor"):
        load_model("spookynet", checkpoint=path)
    with torch.no_grad():
        next(m.parameters()).fill_(1e77)
    torch.save(m.state_dict(), path)
    with pytest.raises(ValueError, match="Non-finite.*float32"):
        load_model("spookynet", checkpoint=path, dtype=torch.float32)
    with torch.no_grad():
        next(m.parameters()).fill_(torch.nan)
    with pytest.raises(ValueError, match="Non-finite"):
        certify(m)
    torch.save(m.state_dict(), path)
    with pytest.raises(ValueError, match="Non-finite"):
        load_model("spookynet", checkpoint=path)


def test_inputs_are_single_fixed_graphs_with_explicit_offsets():
    graph = molecular_graph(molecule())
    assert graph["Ra"][0, 0].item() == .17 and graph["offsets"].shape == (6, 3)
    assert graph["Za"].dtype == torch.long
    for bad in (dict(idx_j=[2]), dict(offsets=[[0, 0, 0]]), dict(N=[1, 2]),
                dict(batch_seg=[0, 0, 1]), dict(Q=[0., 1.]), dict(idx_i=[2], idx_j=[3]),
                dict(Za=[1.2, 2., 3.]), dict(cell=[[1]]), dict(Ra=[[float("nan")]*3]*3)):
        with pytest.raises(ValueError):
            molecular_graph(dict(molecule(), **bad))
    again = molecular_graph(graph)
    again["Ra"].zero_()
    assert graph["Ra"].any()


def test_samples_are_reproducible_and_never_grant_certificates():
    original = molecular_graph(molecule())
    m = load_model("schnet", init_seed=29)
    seed = torch.get_rng_state()
    ref = load_model("schnet", init_seed=29, dtype=torch.double)
    with torch.no_grad():
        a, b = [certify(m, original, method="sampled", pairs=4, tolerance=dict(Fa=2.), confidence=.9999,
                        reference=ref, change_tolerance=dict(E=.5)) for _ in range(2)]
    assert a.status == "sampled" and a.evidence == b.evidence
    assert not original["Ra"].requires_grad and torch.equal(seed, torch.get_rng_state())
    assert "no worst-case" in a.summary() and json.loads(a.to_json())["metadata"]["units"] == "model"
    assert a.checks["rotation_Fa"]["exceedances"] == 0
    assert a.checks["rotation_Fa"]["exceedance_probability_upper"] > .5
    assert "0.9999 simultaneous confidence" in a.summary()
    assert str(a.checks["rotation_Fa"]["exceedance_probability_upper"]) in a.summary()
    assert a.checks["change_E"]["threshold"] == .5
    with torch.no_grad():
        next(m.parameters()).add_(1.)
    c = certify(m, original, method="sampled", pairs=1)
    assert c.metadata["tensors_sha256"] != a.metadata["tensors_sha256"]


def test_incompatible_requests_fail_before_analysis():
    for options in (dict(method="invalid"), dict(method="risk", symmetry="O(3)"), dict(method="sampled"),
                    dict(method="roundoff", tolerance={"Fa": 1}), dict(tolerance={"E": float("inf")}),
                    dict(observables=("Fa", "Fa")), dict(observables=["unbound"])):
        with pytest.raises(ValueError):
            certify("schnet", molecule(), **options)
    m = load_model("schnet", init_seed=1).train()
    with pytest.raises(ValueError, match="eval"):
        certify(m, molecule(), method="sampled")
    with pytest.raises(ValueError, match="checkpoint"):
        load_model("schnet", init_seed=1, checkpoint="other")


def test_method_options_agree_with_public_backends():
    from inspect import Parameter, signature
    from enerzyme.certification import api, orbit

    for method, options in api.METHOD_OPTIONS.items():
        fn = orbit.rigorous if method == "rigorous" else getattr(api, "_" + method)
        actual = {k for k, p in signature(fn).parameters.items() if p.kind == Parameter.KEYWORD_ONLY}
        assert actual - {"group"} == set(options)


@pytest.mark.parametrize("opts,match", [
    (dict(group="O(3)"), "symmetry"),
    (dict(method="sampled", assume_spherical_activation=True), "assume_spherical_activation"),
    (dict(method="rigorous", pairs=8), "pairs"),
    (dict(method="roundoff", adjoint_transfer="no"), "boolean"),
    (dict(method="vjp", adjoint_caps=True), "Unexpected options"),
    (dict(method="risk", seed=2**32), "32-bit"),
    (dict(verify_rewrites=1), "boolean"),
    (dict(bound_spherical_products=1), "boolean"),
    (dict(spherical_radius=-1), "nonnegative"),
    (dict(spherical_radius=float("nan")), "nonnegative"),
    (dict(frame_min_length=0), "positive"),
    (dict(frame_min_length=True), "positive"),
    (dict(observables=None), "Select"),
])
def test_decline_options_before_opening_a_checkpoint(tmp_path, opts, match):
    with pytest.raises(ValueError, match=match):
        certify("schnet", checkpoint=tmp_path / "not-read.pth", **opts)


def test_budget_uses_only_proved_endpoints():
    assert budget(2., None)["status"] == "bounded"
    assert budget(2., 2.)["status"] == "certified"
    assert budget(2., 1., [.5, 1.5])["status"] == "undetermined"
    assert budget(2., .5, [.5, 1.])["status"] == "undetermined"
    assert budget(2., .5, [.6, 1.])["status"] == "violated"
    with pytest.raises(ArithmeticError):
        budget(.4, .5, [.6, 1.])


@pytest.mark.parametrize("preset", ["equiformer_v2", "equiformer_v3", "efa"])
def test_named_projection_uses_live_grids_and_every_weight(preset):
    from enerzyme.certification.binding import reference_model
    from enerzyme.models.mp.recipe import compile_rotation_bounds

    m = load_model(preset, init_seed=100, dtype=torch.float64, test_mode=True)
    params = list(m.state_dict())
    data = molecular_graph(molecule())
    with torch.no_grad():
        if preset == "equiformer_v2":
            m.blocks[0].module.ga.SO3_grid[2][2].to_grid_mat[0, 0] += .01
        elif preset == "equiformer_v3":
            m.blocks[0].module.ffn.so3_grid.from_grid_mat[0, 0] -= .01
        next(m.parameters()).mul_(.83)
    seed = torch.get_rng_state()
    target, binding = reference_model(m, data)
    assert target.test_mode is True
    assert binding["preset"] == preset and max(binding["identity_control"].values()) < 1e-10
    assert len(compile_rotation_bounds(target).blocks) >= 3
    assert torch.equal(seed, torch.get_rng_state()) and list(m.state_dict()) == params


def test_rigorous_input_contract_covers_test_switches_and_precomputed_envelopes():
    pytest.importorskip("flint")
    from enerzyme.certification._orbit.inputs import _layers
    from enerzyme.certification.binding import reference_model

    for preset in ("efa", "equiformer_v2", "equiformer_v3"):
        model = load_model(preset, init_seed=105, test_mode=True)
        graph = molecular_graph(molecule())
        target, _ = reference_model(model, graph)
        _layers(target, coordinates=preset == "efa")
        force = target.post_sequence[-1]
        force.test_exclude = True
        rejected = certify(target, graph, method="rigorous")
        assert rejected.status == "unsupported" and "active" in rejected.evidence["reason"]
        force.test_exclude = False
        if preset == "efa":
            target.pre_sequence[1].cuton = 0.5
            rejected = certify(target, graph, method="rigorous")
            assert rejected.status == "unsupported" and "cosine" in rejected.evidence["reason"]
        elif preset == "equiformer_v2":
            force._coordinate_vjp = lambda e, x: x
            assert certify(target, graph, method="rigorous").status == "unsupported"
            assert certify(target, gradient_consistency=True).checks["gradient_consistency"]["status"] != "certified"
        else:
            force._output_fields = set()
            rejected = certify(target, graph, method="rigorous")
            assert rejected.status == "unsupported" and "fields" in rejected.evidence["reason"]


def test_named_grid_sensitivity_is_diagnostic():
    r = certify("equiformer_v3", dict(molecule(), Q=0, S=0), init_seed=105, method="sensitivity", rotations=1)
    assert r.status == "linearization"
    assert r.checks["Fa"]["residual"] < 1e-10
    assert "linearization" in r.summary() and json.loads(r.to_json())["evidence"]["rotations"][0]["sites"]


def test_rigorous_witness_must_be_finite_real_and_nondegenerate():
    m = load_model("schnet", init_seed=105)
    for dtype in (torch.complex128, torch.bool):
        seeds = torch.eye(3).repeat(2, 1, 1).to(dtype)
        with pytest.raises(ValueError, match="witness"):
            certify(m, molecule(), method="rigorous", witness=seeds)
    pytest.importorskip("flint")
    with pytest.raises(ValueError, match="Degenerate"):
        certify(m, molecule(), method="rigorous", witness=torch.zeros(2, 3, 3))


def test_rigorous_controls_and_precision_restoration():
    ctx = pytest.importorskip("flint").ctx
    from enerzyme.certification._witness import rotations
    from enerzyme.models.mp.recipe.ir import load_model_document
    from enerzyme.models.pipeline import build_model

    entry = load_model_document(CONFIG / "recipe_equiformer_v3.yaml")[1]
    p = dict(entry["build_params"], dim_embedding=8)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(105)
        m = build_model("recipe", entry["layers"], p, verbose=0).double().eval()
    seed, bits = torch.get_rng_state(), ctx.prec
    witness = torch.stack(list(rotations(2)))
    r = certify(m, molecule(), method="rigorous", witness=witness, bits=192, max_response=True,
                tolerance={"E": 5., "Fa": 0.})
    assert ctx.prec == bits and torch.equal(seed, torch.get_rng_state())
    assert r.checks["E"]["status"] == "certified"
    assert r.status == r.checks["Fa"]["status"] == "violated"
    assert 0 < r.checks["Fa"]["lower"] <= r.checks["Fa"]["upper"]
    assert r.evidence["maximum_response"]["heads"] > 0
    assert "violated" in r.summary() and json.loads(r.to_json())["evidence"]["witness"]
    assert certify("schnet", molecule(), init_seed=3, method="rigorous").status == "unsupported"
    fixed = certify(m, dict(molecule(), Q=[1], S=2), method="rigorous", bits=192)
    assert fixed.checks["Fa"]["upper"] == r.checks["Fa"]["upper"]
    assert "unused" in fixed.assumptions[-1]
    assert certify(m, dict(molecule(), Q_init_a=[0, 1, 0]), method="rigorous").status == "unsupported"
    with pytest.raises(ValueError, match="160"):
        certify(m, molecule(), method="rigorous", bits=32)
    assert ctx.prec == bits


def test_roundoff_is_a_separate_fixed_pose():
    pytest.importorskip("flint")

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.p = torch.nn.Parameter(torch.tensor(.83))

        def forward(self, data):
            x = data["Ra"]
            e = (self.p*x.square()).sum().reshape(1)
            return dict(E=e, Fa=-torch.autograd.grad(e.sum(), x)[0])

    r = certify(Model().eval(), molecule(), method="roundoff", elementary_units=4, split_vjp=True)
    assert r.status == "conditional"
    assert r.checks["Fa"]["conditional"]["frobenius"] >= r.checks["Fa"]["observed"]["frobenius"]
    assert "CPU pose" in r.summary() and json.loads(r.to_json())["evidence"]["saved_forward"]


def test_cli_static_sampling_and_requirements(tmp_path, monkeypatch, capsys):
    from enerzyme.cli import main

    def run(*args):
        monkeypatch.setattr(sys, "argv", ["enerzyme", "certify", *args])
        return main()

    assert run("schnet", "--json", "--require-pass") == 0
    assert json.loads(capsys.readouterr().out)["status"] == "certified"
    assert run(str(CONFIG / "recipe_painn.yaml"), "--gradient-consistency", "--verify-rewrites", "--require-pass") == 0
    assert "rewrites  certified" in capsys.readouterr().out
    assert run("equiformer_v2", "--assume-spherical-activation", "--require-pass") == 1
    assert "conditional" in capsys.readouterr().out
    xyz = tmp_path / "water.extxyz"
    xyz.write_text('3\nwater\nO 0 0 0\nH 1 0 .2\nH .3 .6 -.4\n'*2)
    doc = tmp_path / "report.jsonl"
    sampled = ["schnet", "--method", "sampled", "--dataset", str(xyz), "--pairs", "1"]
    assert run(*sampled, "--init-seed", "4", "--symmetry", "E(3)", "--permutation") == 0
    assert "reverse_edges" in capsys.readouterr().out
    assert run(*sampled, "--init-seed", "4", "--all-frames", "--output", str(doc)) == 0
    reports = [json.loads(s) for s in doc.read_text().splitlines()]
    assert [r["metadata"]["frame"] for r in reports] == [0, 1]
    for args in [sampled, [*sampled, "--init-seed", "5", "--require-pass"], ["schnet", "--pairs", "3"],
                 [*sampled, "--init-seed", "4", "--frames", "2"]]:
        with pytest.raises(SystemExit, match="2"):
            run(*args)


def test_cli_graph_records_and_pbc(tmp_path):
    from enerzyme.certification.cli import frames

    path = tmp_path / "data.jsonl"
    path.write_text(json.dumps(molecule())+"\n\n"+json.dumps(molecule()))
    assert list(frames(path, [1], False)) == [(1, molecule())]
    periodic = tmp_path / "pbc.xyz"
    periodic.write_text('1\nLattice="3 0 0 0 3 0 0 0 3" pbc="T T T"\nH 0 0 0\n')
    with pytest.raises(ValueError, match="offsets"):
        list(frames(periodic, None, False))


def test_charge_and_spin_with_an_fp64_radial_scalar_and_fp32_projections():
    from enerzyme.models.mp.recipe.precision_report import _format

    model = load_model("spookynet", init_seed=105)
    assert {p.dtype for p in model.parameters()} == {torch.float32}
    data = dict(molecule(), Q=1, S=1)
    assert certify(model, data, method="sampled", pairs=1).status == "sampled"
    model.pre_sequence[2].double()
    assert _format(model)[1] == torch.float32
    assert certify(model, data, method="sampled", pairs=1).status == "sampled"


def test_external_fragment_labels_are_fixed_inputs(tmp_path):
    from enerzyme.certification.cli import frames
    from .test_model_symmetry import _model

    path = tmp_path / "water.extxyz"
    path.write_text('3\nProperties=species:S:1:pos:R:3:cluster_ids:I:1\n'
                    'O 0 0 0 7\nH .93 .2 0 13\nH -.14 .98 .06 13\n')
    _, data = next(frames(path, None, False))
    graph = molecular_graph(data)
    assert graph["cluster_ids"].tolist() == [7, 13, 13]
    model = _model("visnet_lsrm", "recipe", fragment_mode="precomputed").eval()
    report = certify(model, graph, method="sampled", pairs=1, symmetry="E(3)", permutation=True)
    assert report.status == "sampled"
    controls = report.evidence["controls"]["errors"]
    assert controls.keys() == {"repeat", "translation", "inversion", "reverse_atoms", "shuffle_atoms", "reverse_edges"}
    assert max(err["Fa"] for err in controls.values()) < 1e-9
    assert report.evidence["probability"]["simultaneous_claims"] == 2
    for invalid in ([0, 0], [0, -1, 1], [0., 1., 2.]):
        with pytest.raises(ValueError, match="cluster_ids"):
            molecular_graph(dict(data, cluster_ids=invalid))


def test_permutation_controls_can_expose_a_failure_at_zero_rotation_error():
    class Ordered(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.ones(1, dtype=torch.double))

        def forward(self, data):
            # Invariant to rotations and translations, sensitive to order.
            e = self.scale * (data["Ra"][0] - data["Ra"][1]).square().sum()
            return {"E": e, "Fa": -torch.autograd.grad(e.sum(), data["Ra"])[0]}

    ordered = Ordered().eval()
    defaults = dict(method="sampled", pairs=3, seed=50, tolerance=dict(Fa=.01))
    r = certify(ordered, molecule(), permutation=True, symmetry="E(3)", **defaults)
    a = certify(ordered, molecule(), **defaults)
    assert r.checks == a.checks and r.evidence["probability"] == a.evidence["probability"]
    assert r.checks["rotation_Fa"]["max"] < 1e-12
    assert r.evidence["controls"]["errors"]["reverse_atoms"]["Fa"] > .1
    assert r.evidence["controls"]["errors"]["reverse_edges"]["Fa"] == 0


def test_atomic_priors_empty_edges_and_spin_convention(tmp_path):
    from enerzyme.certification.cli import frames

    path = tmp_path / "oxygen.extxyz"
    path.write_text('1\nProperties=species:S:1:pos:R:3:Q_init_a:R:1:S_init_a:R:1 spin=3 charge=-1\n'
                    'O 0 0 0 -1 2\n')
    _, data = next(frames(path, None, False))
    graph = molecular_graph(dict(data, idx_i=[], idx_j=[], offsets=[], N=1))
    assert graph["Q"].item() == -1 and graph["S"].item() == 2 and graph["offsets"].shape == (0, 3)
    for key in ("Q_init_a", "S_init_a"):
        torch.testing.assert_close(graph[key], graph[key[0]])
        with pytest.raises(ValueError, match=key):
            molecular_graph(dict(data, **{key: [1., 0.]}))


@pytest.mark.parametrize("name", ["equiformer", "equiformer_v2", "equiformer_v3", "tece", "spinconv", "penne"])
def test_response_on_conditional_source(name):
    from enerzyme.diagnostics.harness import random_molecules

    data, = random_molecules(42, [5], density=.14)
    source = load_model(name, init_seed=105)
    before = torch.get_rng_state()
    result = certify(source, data, method="response")
    assert result.status == "diagnostic", result.summary()
    assert result.checks["Fa"]["sites"] >= 1 and "omitted response" in result.summary()
    assert json.loads(result.to_json())["evidence"]["source_gradient"] == "conditional"
    assert torch.equal(before, torch.get_rng_state()) and next(source.parameters()).dtype == torch.float32
    if name == "spinconv":
        assert result.checks["Fa"]["held_poles"] > 0


def test_response_requires_a_known_cut_and_checks_slope_options():
    assert certify("schnet", molecule(), init_seed=1, method="response").status == "unsupported"
    model = load_model("penne", init_seed=105)
    result = certify(model, molecule(), method="response", direction=molecule()["Ra"])
    assert result.status == "diagnostic" and result.evidence["slope"]["seed"] is None
    slope = result.evidence["slope"]
    assert "One-sided slopes" in result.summary()
    assert (slope["left"] + slope["right"]) / 2 == pytest.approx(slope["finite_difference"])
    small = certify(model, molecule(), method="response", step=1.e-100, direction=molecule()["Ra"])
    assert small.status == "unsupported" and "distinct" in small.evidence["reason"]
    for options in (dict(step=-1), dict(direction=[[0., 1.]]), dict(seed=4),
                    dict(observables="E"), dict(direction=molecule()["Ra"], seed=1)):
        with pytest.raises(ValueError):
            certify(model, molecule(), method="response", **options)


def test_cli_response_and_precision_drift(tmp_path, monkeypatch, capsys):
    from enerzyme.cli import main

    path = tmp_path / "input.json"
    path.write_text(json.dumps(molecule()))

    def run(name, method, *opts):
        monkeypatch.setattr(sys, "argv", ["enerzyme", "certify", name, "--method", method, "--init-seed", "105",
                                         "--dataset", str(path), "--json", *opts])
        assert main() == 0
        return json.loads(capsys.readouterr().out)

    response = run("penne", "response", "--seed", "76", "--slope-step", "1e-5")
    assert response["evidence"]["slope"]["seed"] == 76
    sampled = run("schnet", "sampled", "--pairs", "2", "--reference-dtype", "float64",
                  "--change-tolerance", "Fa=1")
    assert "reference_sha256" in sampled["metadata"] and sampled["checks"]["change_Fa"]["threshold"] == 1
    for opts in (["--change-tolerance", "Fa=1"], ["--slope-step", "1e-5"]):
        with pytest.raises(SystemExit, match="2"):
            run("schnet", "sampled", *opts)


@pytest.mark.parametrize("source", [
    "escn_layers_example.yaml", "escn_sphere_readout_example.yaml", "tace_layers_example.yaml",
    "tace_cartesian_layers_example.yaml", "tece_layers_example.yaml", "equiformer_shallow_ensemble_example.yaml",
    "equiformer_v2_shallow_ensemble_example.yaml", "recipes/slot_invariants.yaml",
])
def test_unmodified_layer_examples_and_member_norms(source):
    model = load_model(CONFIG / source, init_seed=105)
    report = certify(model)
    assert report.status != "unsupported"
    if source.endswith("slot_invariants.yaml"):
        assert report.status == "certified"
        model.embed.graph_params.use_node_path = True
        assert certify(model).status == "unsupported"
        model.embed.graph_params.use_node_path = False
    result = certify(model, dict(molecule(), Q=0.), method="sampled", pairs=1)
    assert result.status == "sampled"
    assert result.evidence["members"] == (4 if "ensemble" in source else 1)


def test_checkpoint_does_not_promote_an_entire_model_for_one_scalar(tmp_path):
    from enerzyme.models.mp.recipe.precision_report import _format

    source = load_model("spookynet", init_seed=105)
    source.pre_sequence[2].double()
    with torch.no_grad():
        next(source.pre_sequence[2].parameters()).flatten()[0] = 1.+2.**-39
    checkpoint = tmp_path / "mixed.pt"
    torch.save(source.state_dict(), checkpoint)
    model = load_model("spookynet", checkpoint=checkpoint)
    assert _format(model)[1] == torch.float32
    for name, tensor in source.state_dict().items():
        other = model.state_dict()[name]
        assert other.dtype == tensor.dtype and torch.equal(tensor, other)
    assert certify(model, dict(molecule(), Q=1., S=1.), method="sampled", pairs=2).status == "sampled"
    single = load_model("spookynet", checkpoint=checkpoint, dtype=torch.float32)
    assert {p.dtype for p in single.parameters()} == {torch.float32}


def test_local_products_and_frames_are_separate_from_the_static_verdict():
    model = load_model("equiformer_v3", init_seed=105, dtype=torch.double)
    strict = certify(model)
    report = certify(model, bound_spherical_products=True)
    assert (report.status, report.checks) == (strict.status, strict.checks)
    assert "local_bounds" not in strict.evidence
    evidence = json.loads(report.to_json())["evidence"]["local_bounds"]
    assert "No whole-model" in evidence["scope"]
    assert {q["product_bound"]["group"] for q in evidence["spherical_quadrature"].values()} == {"SO(2)", "SO(3)"}
    assert "unit product" in report.summary()
    frames = certify("dpa4", frame_min_length=.01)
    assert "Assumed minimum chart input length  0.01" in frames.summary()
    assert "quaternion frame  value" in frames.summary()
    assert frames.evidence["local_bounds"]["frames"][0]["status"] == "bounded"
    assert "No matching" in certify("schnet", frame_min_length=1.).summary()


def test_static_cli_shows_local_silu_bound_with_assumptions(monkeypatch, capsys):
    pytest.importorskip("flint")
    from enerzyme.cli import main

    opts = ["enerzyme", "certify", "dpa4", "--spherical-radius", ".5", "--frame-min-length", "0.1",
            "--assume-spherical-activation", "--bound-spherical-products"]
    monkeypatch.setattr(sys, "argv", opts)
    assert main() == 0
    out = capsys.readouterr().out
    assert "Assumed coefficient radius  0.5" in out and "SiLU  SO(3)" in out
    monkeypatch.setattr(sys, "argv", opts + ["--json"])
    assert main() == 0
    row = json.loads(capsys.readouterr().out)
    local = row["evidence"]["local_bounds"]
    assert local["bound_spherical_products"] and local["frame_min_length"] == .1
    assert all(s["silu_bound"]["radius"] == .5 for s in local["spherical_quadrature"].values())
    assert row["status"] != "certified"
    monkeypatch.setattr(sys, "argv", opts[:4] + ["0", "--method", "sampled"])
    with pytest.raises(SystemExit):
        main()
