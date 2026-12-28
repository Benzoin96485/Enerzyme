"""Audit the actual named model, the typed optimization region and the AD convention."""

from dataclasses import replace
import json

import pytest
import torch

from enerzyme.models import layers as L
from enerzyme.models.ff import build_model
from enerzyme.models.mp.ops.attention import attention_weights
from enerzyme.models.mp.recipe import (
    analyze_rewrites, analyze_symmetry, require_gradient_consistency, require_rewrites, require_symmetry,
)
from enerzyme.models.mp.recipe.__main__ import main


def _model(name, backend="native"):
    return build_model(name, build_params={"block_backend": backend}, verbose=0).eval()


@pytest.mark.parametrize("name", ["chgnet", "gemnet-q", "facto", "mattersim", "dimenet++"])
def test_specialization_preserves_model_and_accounts_for_providers(name):
    for backend in ("native", "recipe"):
        core = _model(name, backend)
        modules = list(core.named_modules())
        keys = list(core.state_dict())
        rng = torch.get_rng_state()
        report = analyze_symmetry(core)
        assert json.loads(json.dumps(report, allow_nan=False)) == report
        require_symmetry(report, "E(3)", "permutation")
        assert report["binding"]["preset"] == name
        assert report["binding"]["backend"] == backend
        assert report["binding"]["schedule"] == core.schedule
        assert all(step["modules"] for step in report["steps"])
        assert not any(".missing." in k for k in report["values"])
        assert torch.equal(rng, torch.get_rng_state())
        assert list(core.named_modules()) == modules and list(core.state_dict()) == keys
        assert not any(m.training for m in core.modules())
        assert hasattr(core, "block_recipe") == (backend == "recipe")
        if backend == "recipe":
            proof = analyze_rewrites(core)
            assert proof["scope"] == "bound_recipe_ir"
            require_rewrites(proof)


@pytest.mark.parametrize("backend", ["native", "recipe"])
def test_angular_product_and_detached_maximum_have_independent_evidence(backend):
    model = _model("equiformer_v3", backend)
    report = analyze_symmetry(model)
    require_symmetry(report, "SE(3)", "permutation")
    assert report["spherical_quadrature"]
    evidence = report["derivatives"]
    assert evidence["force_equivariance"]["rotation"] == "certified"
    assert {p["kind"] for p in evidence["diagnostics"]} == {"detached_max"}
    with pytest.raises(ValueError, match="conditional.*attention"):
        require_gradient_consistency(report)
    with torch.no_grad():
        model.blocks[0].module.ga.act.so3_grid.to_grid_mat[0, 0] += 0.5
    changed = analyze_symmetry(model, assume_spherical_activation=True)
    assert "Noncanonical spherical table" in changed["unsupported"]
    assert not changed["outputs"]


def test_local_grid_and_lebedev_bindings_are_checked():
    model = _model("equiformer_v2", "recipe")
    strict = analyze_symmetry(model)
    assert strict["outputs"]["E"]["checks"]["rotation"] == "unknown"
    assumed = analyze_symmetry(model, assume_spherical_activation=True)
    require_symmetry(assumed, "SE(3)", "permutation")
    assert assumed["derivatives"]["force_equivariance"]["rotation"] == "assumed"
    with torch.no_grad():
        model.blocks[0].layout.order_index.zero_()
    assert "order mapping" in analyze_symmetry(model)["unsupported"]
    model = _model("dpa4")
    assert analyze_symmetry(model)["outputs"]["Fa"]["checks"]["rotation"] != "certified"
    with torch.no_grad():
        model.blocks[0].module.ffns[0].grid_proj.from_grid_mat.zero_()
    assert "Noncanonical" in analyze_symmetry(model)["unsupported"]


def test_live_training_mode_and_changed_native_schedule():
    core = _model("geodite")
    require_symmetry(analyze_symmetry(core), "rotation")
    with pytest.raises(ValueError, match="conditional.*scalar dropout mask"):
        require_symmetry(analyze_symmetry(core.train()), "rotation")
    core.eval()
    with core.blocks[0].register_forward_hook(lambda *args: None):
        assert "hook" in analyze_symmetry(core)["unsupported"]
    core.schedule.pop()
    assert "schedule" in analyze_symmetry(core)["unsupported"]


def test_bound_ir_uses_installed_target_and_parameter_owner():
    model = _model("efa", "recipe")
    proof = analyze_rewrites(model)
    require_rewrites(proof)
    assert proof["blocks"]["nonlocal0"]["attribute"] == "nonlocal_fn"
    fn = model.blocks[0].nonlocal_fn
    program, paths, code = fn.meta["enerzyme_bound_ir"]
    fn.meta["enerzyme_bound_ir"] = (replace(program, cutoff=123.), paths, code)
    with pytest.raises(ValueError, match="nonlocal0.*cutoff"):
        require_rewrites(analyze_rewrites(model))
    fn.meta["enerzyme_bound_ir"] = (program, {**paths, next(iter(paths)): "wrong"}, code)
    with pytest.raises(ValueError, match="parameter paths"):
        require_rewrites(analyze_rewrites(model))
    model.block_recipe["template"]["cutoff"] += 1
    assert "binding changed" in analyze_symmetry(model)["unsupported"]
    assert analyze_rewrites(model)["status"] == "unknown"


def test_regularized_attention_constant_primal_nonzero_reverse():
    # Exactly one incoming edge. The window is independent of the logit.
    eps = 1e-16
    z = torch.tensor([[1.]], dtype=torch.float64, requires_grad=True)

    def weight(x):
        return attention_weights(x, torch.tensor([0]), 1, normalization="graph_softmax",
                                 cutoff=torch.full_like(x, eps), eps=eps)

    a = weight(z)
    assert torch.equal(a, weight(z + 1))
    assert a.item() == pytest.approx(eps / 2, abs=1e-30)
    assert torch.autograd.grad(a.sum(), z)[0].item() == pytest.approx(eps / 4, abs=1e-30)


def test_spin_interpolation_omits_a_response_even_inside_one_regular_cell():
    from math import pi
    from enerzyme.models.spinconv.geometry import bilinear_sphere_index

    def energy(t):
        local = torch.stack((t.new_zeros(()), t.sin(), t.cos())).reshape(1, 3)
        indices, weights = bilinear_sphere_index(local, torch.tensor([0]), n_lat=4, n_long=8)
        # The right corners carry one extra unit of message per unit t.
        return indices, t * (1 + weights[1, 0] + weights[3, 0])

    angle = torch.tensor(.29, dtype=torch.float64, requires_grad=True)
    h = 1e-5
    i, plus = energy(angle + h)
    j, minus = energy(angle - h)
    assert torch.equal(i, j)
    slope = (plus - minus) / (2 * h)
    partial, = torch.autograd.grad(energy(angle)[1], angle)
    assert (slope - partial).item() == pytest.approx(angle.item() * 8 / (2 * pi), abs=1e-10)


@pytest.mark.parametrize("name", ["painn", "schnet", "tucip", "dimenet++", "nequip",
                                   "alignn", "chgnet", "et", "eqnorm", "leftnet", "m3gnet",
                                   "mattersim", "so3krates", "tensornet", "visnet"])
def test_smooth_branch_consistency_and_final_wiring(name):
    model = _model(name)
    report = analyze_symmetry(model)
    require_gradient_consistency(report)
    assert report["derivatives"]["continuity"]["status"] == "unknown"
    model.post_sequence.append(L.EnergyReduceLayer())
    changed = analyze_symmetry(model)
    require_symmetry(changed, "rotation", output="E")
    with pytest.raises(ValueError, match="final E"):
        require_gradient_consistency(changed)


def test_interpolation_iterative_state_and_wrong_coordinates():
    for name, issue in (("spinconv", "detached_interpolation"), ("penne", "fixed_state")):
        evidence = analyze_symmetry(_model(name))["derivatives"]
        assert evidence["gradient_consistency"] == "conditional"
        assert {p["kind"] for p in evidence["diagnostics"]} == {issue}
    model = _model("painn")
    model.post_sequence[-1].reset_field_name(Ra="vij_lr")
    assert analyze_symmetry(model)["derivatives"]["force_binding"] == "unknown"


def test_gradient_cli_requires_a_model(tmp_path, monkeypatch, capsys):
    path = tmp_path / "named.yaml"
    path.write_text("Modelhub: {internal_FFs: {FF01: {architecture: painn}}}")
    args = ["recipe", str(path), "--require-gradient-consistency"]
    monkeypatch.setattr("sys.argv", args)
    with pytest.raises(SystemExit):
        main()
    assert "requires --model-symmetry" in capsys.readouterr().err
    monkeypatch.setattr("sys.argv", args + ["--model-symmetry"])
    main()
    require_gradient_consistency(json.loads(capsys.readouterr().out))


def _hyff(preset, backend, **options):
    from enerzyme.models.hyff import build_params

    params = dict(build_params(preset), dim_embedding=11, max_Za=12, num_rbf=7, tensor_channels=4,
                  edge_channels=3, mlp_hidden=9, radial_hidden=15, ffn_channels=6, block_backend=backend)
    return build_model("hyff", build_params=dict(params, **options), verbose=0).double().eval()


@pytest.mark.parametrize("preset", ["andante", "largo", "mol-flash", "mat-flash", "mol-pro", "mat-pro"])
@pytest.mark.parametrize("backend", ["native", "recipe"])
def test_hyff_shared_inputs_and_shell_owners(preset, backend):
    from enerzyme.models.mp.recipe.derivatives import _live

    model = _hyff(preset, backend)
    report = analyze_symmetry(model)
    require_symmetry(report, "E(3)", "permutation")
    require_gradient_consistency(report)
    if backend == "recipe":
        require_rewrites(analyze_rewrites(model))
    live = _live(report["values"], report["outputs"]["E"]["inputs"])
    fields = {key.partition(".")[2] for key in live if key.startswith("pre_sequence")}
    assert {"atom_embedding", "rbf"} <= fields
    if preset.endswith("flash"):
        assert {"element_embedding", "graph_state"} <= fields
        model.blocks[1].expert.condition = torch.nn.Linear(1, 1)
        assert analyze_symmetry(model).get("unsupported")
    if preset.endswith("pro"):
        assert "electronic_state" in fields
        assert len(report["spherical_quadrature"]) == len(model.blocks)
    if preset == "largo":
        assert "graph_state" in fields


@pytest.mark.parametrize("backend", ["native", "recipe"])
def test_polar_pro_checks_shared_order_projection_and_weight_tables(backend):
    model = _hyff("mat-pro", backend, lmax=3, mmax=1)
    require_symmetry(analyze_symmetry(model), "E(3)")
    for table in (model.embed.rows, model.embed.radial, model.blocks[3].degree,
                  model.embed.restore, model.embed.even, model.embed.weights):
        before = table.clone()
        table.view(-1)[0] += 1
        assert analyze_symmetry(model).get("unsupported")
        table.copy_(before)
    require_symmetry(analyze_symmetry(model), "E(3)")
    model.blocks[1].transverse[0].weight_type = "w1_w1"
    assert analyze_symmetry(model).get("unsupported")


def test_static_native_layer_transfer_does_not_claim_block_ir():
    from enerzyme import assess
    from enerzyme.models.mp.fusion import compile_layers
    from enerzyme.models.mp.fusion_cost import FusionPolicy

    core = compile_layers(_model("m3gnet"))
    plan = core.layer_plan
    proof = analyze_rewrites(core, layers=plan)
    assert proof["scope"] == "native_layers" and not proof["blocks"]
    require_rewrites(proof)
    report = assess(core, stress=True)
    assert "unsupported" not in report
    assert "stress" in report["contracts"]
    assert proof["layer_transfers"]["projections"][0]["source"] == "rbf"
    assert "layer_transfers" in report["contracts"]["rewrites"]
    assert core.layer_plan is plan and not hasattr(core, "block_recipe")
    for modified in (replace(plan, window_source=999), replace(plan, policy=FusionPolicy()),
                     replace(plan, projections=(("blocks.0",),)), replace(plan, projection_fields=("different",)),
                     replace(plan, projections=(tuple(reversed(plan.projections[0])),))):
        core.layer_plan = modified
        assert analyze_rewrites(core, layers=modified)["status"] == "unknown"
    core.layer_plan = plan
    core.schedule.pop()
    assert analyze_rewrites(core, layers=plan)["status"] == "unknown"


def test_native_grouped_reader_retains_bound_activation_identity():
    from enerzyme.models.mp.fusion import compile_layers

    core = compile_layers(_model("physnet"))
    fn = core.blocks[0].interaction.dense_i.activation_fn
    saved = fn._activation_fn
    require_rewrites(analyze_rewrites(core, layers=core.layer_plan))
    assert fn._activation_fn is saved and saved.__self__ is fn
    fn._activation_fn = core.blocks[1].interaction.dense_i.activation_fn._activation_fn
    assert analyze_rewrites(core, layers=core.layer_plan)["status"] == "unknown"
