"""Grid refinement follows checked typed pairs, shared owners and prediction limits."""

from copy import deepcopy
import json
from pathlib import Path
import sys

import pytest
import torch

from enerzyme import apply_rotation_precision, compile_rotation_precision, rebuild_precision_tables
from enerzyme.certification import load_model
from enerzyme.certification.inputs import model_digest
from enerzyme.models.mp.recipe import analyze_symmetry
from enerzyme.models.mp.rotation_precision import _identity

_CONFIG = Path(__file__).resolve().parents[2] / "enerzyme" / "config"


def _model(name, backend):
    if backend == "standalone":
        return load_model(_CONFIG / f"recipe_{name}.yaml", init_seed=105)
    return load_model(name, init_seed=105, block_backend=backend)


@pytest.mark.parametrize("backend", ["native", "recipe", "standalone"])
@pytest.mark.parametrize("name", ["dpa4", "equiformer_v2", "e2former_v3"])
def test_refined_tables_update_source_contracts_without_editing_the_original(name, backend):
    model = _model(name, backend)
    initial, rng = _identity(model), torch.get_rng_state()
    tuned, decisions = rebuild_precision_tables(model, quadrature_order=17)
    assert decisions["quadrature"]
    if backend == "standalone":
        from enerzyme.models.mp.recipe import explain_continuity

        assert not any(r["reason"] == "live_recipe_mismatch" for r in explain_continuity(tuned)["checks"])
    assert _identity(model) == initial
    assert torch.equal(rng, torch.get_rng_state())
    assert model_digest(tuned) != initial["tensors_sha256"]
    assert all(torch.equal(x, tuned.get_parameter(k)) for k, x in model.named_parameters())
    report = analyze_symmetry(tuned)
    assert not report.get("unsupported")
    assert {s["exact_through"] for s in report["spherical_quadrature"].values()} == {17}
    # A more accurate quadrature does not prove that SiLU is band limited.
    assert report["outputs"]["E"]["checks"]["rotation"] == "unknown"
    again, second = rebuild_precision_tables(tuned, quadrature_order=11)
    assert not second["quadrature"] and _identity(again) == _identity(tuned)
    if name == "equiformer_v2" and backend != "standalone":
        layer = tuned.blocks[0].module
        assert layer.ga.SO3_grid[2][2] is layer.ffn.SO3_grid[2][2]
        assert layer.ga.SO3_grid[2][2].grid_size == 18**2


def test_quaternion_frame_recognizes_only_exact_and_widened_canonical_couplings():
    model = _model("dpa4", "native").float().double()
    key, cg = next((k, v) for k, v in model.named_buffers() if k.endswith("._quadrupole_cg"))
    assert not analyze_symmetry(model).get("unsupported")
    rebuilt, report = rebuild_precision_tables(model)
    assert key in [row["table"] for row in report["changes"]]
    assert torch.equal(rebuilt.get_buffer(key).float(), cg.float())
    cg[0, 0, 0] += 1e-12
    kept, report = rebuild_precision_tables(model)
    assert key in report["unmatched"] and torch.equal(kept.get_buffer(key), cg)
    assert "_quadrupole_cg" in str(analyze_symmetry(kept)["unsupported"])


@pytest.mark.parametrize("backend", ["native", "recipe"])
def test_refinement_checks_old_settings_and_rebinds_only_the_checked_grid(backend):
    from enerzyme.models.preset_source import checked_source

    model = _model("equiformer_v2", backend)
    owner = model.blocks[0].module.ffn.SO3_grid[2][2]
    owner.lat_resolution += 1
    with pytest.raises(ValueError, match="changed after construction"):
        rebuild_precision_tables(model, quadrature_order=17)
    owner.lat_resolution -= 1
    tuned, _ = rebuild_precision_tables(model, quadrature_order=17, preserve_fp64=True)
    assert checked_source(tuned) == checked_source(model)


def test_grid_refinement_never_legitimizes_stale_metadata_or_custom_tables():
    shell = _model("equiformer_v2", "recipe")
    with torch.no_grad():
        shell.blocks[0].module.ffn.SO3_grid[2][2].to_grid_mat[0, 0] += .1
    with pytest.raises(ValueError, match="Noncanonical"):
        rebuild_precision_tables(shell, quadrature_order=17)
    shell.block_recipe["schedule"].append(0)
    with pytest.raises(ValueError, match="changed after construction"):
        rebuild_precision_tables(shell, quadrature_order=17)
    stray = _model("escn", "standalone")
    block = next(name for name, info in stray.recipe_plan["blocks"].items()
                 if any(op["kind"] == "s2_grid" for op in info["program"]["ops"]))
    owner = stray.blocks[stray.recipe_plan["blocks"][block]["index"]]
    saved = owner._recipe_program
    owner._recipe_program = {}
    with pytest.raises(ValueError, match="differ"):
        rebuild_precision_tables(stray, quadrature_order=17)
    owner._recipe_program = saved
    stray.recipe_plan["blocks"][block]["program"]["ops"].clear()
    with pytest.raises(ValueError, match="differ"):
        rebuild_precision_tables(stray, quadrature_order=17)


def _input():
    from enerzyme.diagnostics.harness import make_batch, random_molecules

    raw = make_batch(random_molecules(42, [5], density=.14))
    return dict(Ra=raw["Ra"].tolist(), Za=raw["Za"].tolist())


def test_search_checks_every_eligible_grid_and_replays_saved_policy():
    from enerzyme.diagnostics.audit.forces import _activate_zero_matrices

    model = _model("equiformer_v2", "native")
    _activate_zero_matrices(model, .02)
    data = _input()
    args = dict(max_local=0, allow_downcast=False, tolerance={"Fa": 1.e-8}, confidence=.8, max_probability=.5,
                screen_pairs=1, repeats=1, quadrature_orders=[17, 16, 17, 5])
    chosen, report = compile_rotation_precision(model, data, change_tolerance={"Fa": .1}, **args)
    assert report["selected"] == "fp64_grid_16"
    assert report["design"]["comparisons"] == 1 and report["design"]["quadrature_orders"] == [5, 16, 17]
    assert report["candidates"][-1]["reason"].startswith("Same grids")
    assert report["candidates"][-2]["identity_drift"]["accepted"]
    saved = json.loads(json.dumps(report, allow_nan=False))
    assert _identity(apply_rotation_precision(deepcopy(model), saved)) == _identity(chosen)
    _, denied = compile_rotation_precision(model, data, change_tolerance={"Fa": 1.e-9}, **args)
    assert denied["selected"] is None and denied["candidates"][-2]["screen"]["exceedances"]["change_Fa"]


def test_unsupported_grid_and_invalid_orders_do_not_create_new_candidates():
    model = _model("schnet", "native")
    data = _input()
    for value in (True, 0, -1, 2.5):
        with pytest.raises(ValueError, match="quadrature"):
            rebuild_precision_tables(model, quadrature_order=value)
        with pytest.raises(ValueError, match="quadrature"):
            compile_rotation_precision(model, data, tolerance={"Fa": 1.}, quadrature_orders=[value])
    _, report = compile_rotation_precision(model, data, tolerance={"Fa": 1.}, quadrature_orders=[11],
                                            max_probability=.8, max_local=0, repeats=1)
    assert report["selected"] != "fp64_grid_11"
    assert "screen" not in report["candidates"][-1]
    assert "No finer" in report["candidates"][-1]["reason"]


def test_cli_quadrature_order_requires_explicit_request(tmp_path, monkeypatch, capsys):
    from enerzyme.cli import main

    dataset = tmp_path / "frames.json"
    dataset.write_text(json.dumps([_input()]))
    monkeypatch.setattr(sys, "argv", [
        "enerzyme", "precision", "dpa4", "--dataset", str(dataset), "--init-seed", "105", "--no-downcast",
        "--tolerance", "Fa=1", "--max-probability", ".7", "--repeats", "1", "--json",
        "--quadrature-order", "17", "--quadrature-order", "999",
    ])
    assert main() == 0
    report = json.loads(capsys.readouterr().out)
    assert report["design"]["quadrature_orders"] == [17, 999]
    assert report["candidates"][-2]["policy"]["tables"]["quadrature"][0]["after"] == 17
    assert "No packaged Lebedev" in report["candidates"][-1]["reason"]


@pytest.mark.parametrize("backend", ["native", "recipe", "standalone"])
def test_high_order_policy_removes_a_normalization_floor_without_touching_defaults(backend):
    from enerzyme.diagnostics.audit.forces import _activate_zero_matrices
    from enerzyme.models.mp.fusion import compile_layers
    from enerzyme.models.mp.precision_tables import _fp64_reductions

    source = _model("dpa4", backend).double()
    _activate_zero_matrices(source, .02)
    data = _input()
    before = _identity(source)
    sites = list(_fp64_reductions(source))
    assert len(sites) > 1
    tuned, report = compile_rotation_precision(
        source, data, tolerance={"Fa": 1.e-10}, change_tolerance={"Fa": .01},
        confidence=.8, max_probability=.5, screen_pairs=2, repeats=1,
        quadrature_orders=[17], max_local=0, allow_downcast=False,
    )
    assert report["selected"] == "fp64_grid_17_compute"
    assert list(_fp64_reductions(source)) == sites and _identity(source) == before
    assert not list(_fp64_reductions(tuned))
    assert not analyze_symmetry(tuned).get("unsupported")
    assert report["candidates"][-2]["screen"]["maxima"]["rotation_Fa"] > 1.e-10
    assert report["candidates"][-1]["validation"]["maxima"]["rotation_Fa"] < 1.e-10
    direct, detail = rebuild_precision_tables(source, quadrature_order=17, preserve_fp64=True)
    assert len(detail["preserve_fp64"]) == len(sites)
    assert _identity(compile_layers(direct, enabled=False)) == _identity(tuned)
    assert _identity(apply_rotation_precision(source, json.loads(json.dumps(report)))) == _identity(tuned)
    with pytest.raises(ValueError, match="boolean"):
        rebuild_precision_tables(source, preserve_fp64=1)


def test_refinement_discards_only_the_copied_fusion_plan():
    from enerzyme.models.mp.fusion import compile_layers

    source = compile_layers(_model("equiformer_v2", "native"))
    plan = source.layer_plan
    result, info = rebuild_precision_tables(source, quadrature_order=17)
    assert source.layer_plan is plan and plan is not None
    assert info["cleared_layer_plan"] and result.layer_plan is None


def test_normalization_precision_switch_preserves_fp32_and_widens_both_halves():
    from enerzyme.models.mp.aggregate import EnvelopeGated
    from enerzyme.models.mp.equivariant.sph.layer_norm import RMSNorm

    x = torch.tensor([[1., 1.+2**-25]], dtype=torch.double, requires_grad=True)
    norm = RMSNorm(2).double()
    wide, _ = rebuild_precision_tables(norm, preserve_fp64=True)
    assert torch.equal(norm(x), norm(x.float()).double())
    assert wide(x)[0, 0] < wide(x)[0, 1]
    assert torch.equal(wide(x.float()), norm(x.float()))

    def score(op, value):
        logits = value.reshape(2, 1, 1)
        return op.weights(logits, value.new_ones(2), torch.tensor([0, 0]), 1, value.new_zeros(1, 1))

    default = EnvelopeGated()
    precise, _ = rebuild_precision_tables(default, preserve_fp64=True)
    assert (score(default, x)[0] == score(default, x)[1]).item()
    assert (score(precise, x)[0] < score(precise, x)[1]).item()
    assert torch.autograd.gradcheck(lambda t: score(precise, t), (x,))
    assert torch.equal(score(precise, x.float()), score(default, x.float()))
