"""Keep the ordinary Modelhub path and compiler walkthrough executable."""

import json
from pathlib import Path
import sys

import pytest
import torch
import yaml

from enerzyme.models.ff import build_model
from enerzyme.models.mp.recipe import build_recipe, check_recipe, load_recipe
from enerzyme.models.mp.recipe.__main__ import main as inspect_plan
from enerzyme.models.presets import default_params
from enerzyme.utils import YamlHandler
from example.compiler.verify import build as build_example
from example.compiler.verify import verify
from enerzyme.diagnostics.calibration import main as calibrate
from enerzyme.diagnostics.harness import forward, make_batch, random_molecules


ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / "example/L3-COMT-aselmdb-smoke/config/train_otf_batch_painn.yaml"
RECIPES = ROOT / "enerzyme/config/recipes"
FIRST_NETWORK = ROOT / "example/compiler/first_network.yaml"


@pytest.mark.parametrize("settings", [
    {"block_backend": "recipe"}, {"fuse_layers": True},
    {"block_backend": "recipe", "fuse_layers": True},
])
def test_execution_settings_keep_preset_defaults(settings):
    native = build_model("PaiNN", verbose=0).double()
    optimized = build_model("PaiNN", build_params=settings, verbose=0).double()
    assert hasattr(optimized, "block_recipe") == ("block_backend" in settings)
    assert (getattr(optimized, "layer_plan", None) is not None) == ("fuse_layers" in settings)
    assert native.schedule == optimized.schedule == [0, 1, 2]
    assert list(native.state_dict()) == list(optimized.state_dict())
    optimized.load_state_dict(native.state_dict(), strict=True)
    batch = make_batch(random_molecules(52, [5]))
    a, b = (forward(model, batch, torch.double) for model in (native, optimized))
    for field in ("E", "Fa"):
        torch.testing.assert_close(a[field], b[field], atol=1e-10, rtol=1e-10)
    defaults, _ = default_params("painn")
    assert settings.keys().isdisjoint(defaults)


def test_explicit_model_parameters_still_replace_defaults():
    with pytest.raises(TypeError, match="cutoff_sr"):
        build_model("painn", build_params={"num_rbf": 8, "fuse_layers": True}, verbose=0)


@pytest.mark.parametrize("bound", [False, True])
def test_reopen_checkpoint_without_explicit_layer_list(tmp_path, bound):
    from enerzyme.tasks.calculator import get_calculator

    native = build_model("PaiNN", verbose=0).double()
    folder = tmp_path / "FF01-PaiNN"
    folder.mkdir()
    torch.save({"model_state_dict": native.state_dict()}, folder / "model_best.pth")
    entry = {"architecture": "PaiNN", "active": True, "suffix": None}
    if bound:
        entry["build_params"] = {"block_backend": "recipe", "fuse_layers": True}
    config = {"Datahub": {"transforms": {}}, "Modelhub": {"internal_FFs": {"FF01": entry}}}
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(config))
    model = get_calculator(str(tmp_path), device="cpu").model
    assert hasattr(model, "block_recipe") == bound
    assert native.schedule == model.schedule
    torch.testing.assert_close(model.state_dict(), native.state_dict())


def test_inspect_existing_config(monkeypatch, capsys, tmp_path):
    def inspect(*args):
        monkeypatch.setattr(sys, "argv", ["recipe", *map(str, args)])
        inspect_plan()
        return json.loads(capsys.readouterr().out)

    template = ROOT / "enerzyme/config/train.yaml"
    original = inspect(template, "--ff", "FF01")
    assert original["block_backend"] == "native" and original["layer_fusion"] == "off"
    assert len(original["layer_candidates"]["projections"][0]) == 5
    assert inspect(template, "--ff", "FF02")["architecture"] == "SpookyNet"
    assert inspect(template, "--ff", "FF15")["architecture"] == "painn"

    report = inspect(EXAMPLE)
    assert report["architecture"] == "painn" and report["schedule"] == [0, 1]
    assert report["block_backend"] == "recipe" and report["layer_fusion"] == "static"
    assert "window_consumers" in report["layer_candidates"]
    search = inspect(EXAMPLE, "--variants", "--algebra", "--max-variants", 8)
    assert search["candidates"] and search["strategy"] == "coverage"
    legacy = inspect(EXAMPLE, "--variants", "--algebra", "--search-strategy", "breadth_first")
    assert legacy["strategy"] == "breadth_first"
    assert search["reference"] == legacy["reference"]

    doc = load_recipe(EXAMPLE)
    doc["Datahub"]["labels"] = {1: "hydrogen"}
    fields = doc["Modelhub"]["internal_FFs"]
    fields["FF02"] = {"architecture": "PaiNN"}
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(doc))
    before = path.read_bytes()
    native = inspect(path, "--ff", "FF02")
    assert native["ff"] == "FF02" and native["schedule"] == [0, 1, 2]
    assert native["block_backend"] == "native" and native["layer_fusion"] == "off"
    with pytest.raises(SystemExit):
        inspect(path, "--ff", "FF02", "--variants")
    assert "block_backend: recipe" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        inspect(path, "--ff", "missing")
    assert "Modelhub force field 'missing'" in capsys.readouterr().err
    assert path.read_bytes() == before


@pytest.mark.parametrize("ff_id", ["FF01", "FF02"])
def test_published_scalar_embeddings_with_bound_core(ff_id):
    cfg = YamlHandler(ROOT / "enerzyme/config/train.yaml").read_yaml()
    ff = cfg.Modelhub.internal_FFs[ff_id]
    batch = make_batch(random_molecules(22, [5, 4]))
    batch["Qa_xTB"] = torch.linspace(-0.5, 0.5, 9, dtype=torch.double)
    native = build_model(ff.architecture, ff.layers, ff.build_params, verbose=0).double()
    settings = dict(ff.build_params, block_backend="recipe", fuse_layers=True)
    bound = build_model(ff.architecture, ff.layers, settings, verbose=0).double()
    bound.load_state_dict(native.state_dict(), strict=True)

    def step(model):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(117)
            out = forward(model, batch, torch.double, train=True)
            (out["E"].square().mean() + out["Fa"].square().mean()).backward()
        grads = {key: p.grad for key, p in model.named_parameters() if p.grad is not None}
        return out["E"], out["Fa"], grads

    torch.testing.assert_close(step(native), step(bound), atol=1e-8, rtol=1e-8)


def test_calibrate_user_stack(monkeypatch, tmp_path):
    data = YamlHandler(EXAMPLE).read_yaml()
    fields = data.Modelhub.internal_FFs
    fields["CUSTOM"] = fields.pop("FF01")
    entry = fields["CUSTOM"]
    entry.build_params.fuse_layers = {"profile": str(tmp_path / "obsolete.json")}
    path, out = tmp_path / "config.yaml", tmp_path / "profile.json"
    YamlHandler(path).write_yaml(data)
    monkeypatch.setattr(sys, "argv", [
        "calibrate_layers", "--config", str(path), "--ff", "CUSTOM", "--atoms", "6", "--mode", "train",
        "--dtype", "float64", "--repeats", "3", "--algebra", "--max-variants", "4", "--replay",
        "--holdout-seeds", "33", "--out", str(out),
    ])
    calibrate()
    profile = json.loads(out.read_text())
    assert profile["ff"] == "CUSTOM" and profile["block_backend"] == "recipe"
    assert profile["search"]["candidates"] and profile["reference_repeat_verified"]
    assert profile["search_strategy"] == profile["search"]["strategy"] == "coverage"
    holdout = profile["holdout_seeds"]["painn"]["33"]
    assert set(holdout["abs_error_vs_plain"]) == {"E", "Fa"}
    assert holdout["verified"] and holdout["errors"]["gradients"] > 0
    assert holdout["errors"]["gradients_elementwise"] <= profile["tolerance"]
    assert holdout["plain_peak_mib"] is holdout["auto_peak_mib"] is None
    assert set(profile["replay"]["painn"]["abs_error_vs_plain"]) == {"E", "Fa"}
    entry.build_params.fuse_layers = {"profile": str(out), "expected_calls": 1000}
    model = build_model(entry.architecture, entry.layers, entry.build_params, verbose=0)
    assert model.schedule == [0, 1] and model.layer_plan.policy.algebra
    assert model.layer_plan.recipe_search.describe()["candidates"] == profile["search"]["candidates"]


@pytest.mark.parametrize("reduction, first_value", [("sum_receiver", 4.5), ("mean_receiver", 3.25)])
def test_first_network_by_hand(reduction, first_value):
    spec = load_recipe(FIRST_NETWORK)
    spec["blocks"]["exchange"]["ops"][-2][1] = reduction
    core = build_recipe(spec).double()
    # Force the pre-window filter to one. These distances give cosine
    # weights 0.5, 0.2, 0.5 on 1->0, 2->0, 0->1, with no incoming edge for atom 2.
    params = core.recipe_plan["blocks"]["exchange"]["parameters"]
    with torch.no_grad():
        core.get_parameter(params["filter.weight"]).zero_()
        core.get_parameter(params["filter.bias"]).fill_(1)
    weights = torch.tensor([0.5, 0.2, 0.5], dtype=torch.double)
    distances = (2 * weights - 1).acos() * (spec["cutoff"] / torch.pi)
    vectors = torch.diag(distances)
    vectors[2] = -vectors[0]
    output = core.get_output(
        atom_embedding=weights.new_tensor([[2], [3], [5]]).expand(-1, 8),
        idx_i_sr=torch.tensor([0, 0, 1]), idx_j_sr=torch.tensor([1, 2, 0]),
        vij_sr=vectors, Dij_sr=distances, rbf=weights.new_zeros(3, 4),
    )
    expected = weights.new_tensor([first_value, 4, 5])
    torch.testing.assert_close(output["atom_feature"], expected[:, None].expand(-1, 8))


def test_first_network_and_tutorial_edits(tmp_path):
    path = FIRST_NETWORK
    verify(path)
    spec = load_recipe(path)
    core = build_recipe(spec)
    assert sum(p.numel() for p in core.parameters()) == 40
    assert core.recipe_plan["blocks"]["exchange"]["rewrites"] == ["gather_weighted_sum total"]

    spec["schedule"].append("exchange")
    shared = build_recipe(spec)
    assert shared.recipe_plan["schedule"] == [0, 0]
    assert sum(p.numel() for p in shared.parameters()) == 40
    edited = tmp_path / "two_hops.yaml"
    edited.write_text(yaml.safe_dump(spec))
    verify(edited)

    spec = load_recipe(path)
    spec["schema"] = 2
    ops = spec["blocks"]["exchange"]["ops"]
    ops[1:2] = [["gate", "sigmoid", "filter"], ["weight", "mul", "gate", "window"]]
    ops[-2][1] = "mean_receiver"
    edited = tmp_path / "gated_mean.yaml"
    edited.write_text(yaml.safe_dump(spec))
    verify(edited)


def test_tutorial_verifier_requires_a_force_loss_signal(tmp_path):
    spec = load_recipe(FIRST_NETWORK)
    spec["cutoff"] = .5  # No bonds in the example, but the energy bias still trains.
    path = tmp_path / "inactive.yaml"
    path.write_text(yaml.safe_dump(spec))
    with pytest.raises(ValueError, match="No force-loss gradient"):
        verify(path)


def test_tutorial_rewrite_needs_private_messages():
    spec = load_recipe(RECIPES / "scalar.yaml")
    block = spec["blocks"]["filter"]
    plan = build_recipe(spec).recipe_plan["blocks"]["filter"]
    assert "gather_weighted_sum s" in plan["rewrites"]
    index = next(i for i, op in enumerate(block["ops"]) if op[0] == "s")
    block["ops"][index:index + 1] = [
        ["s1a", "sum_receiver", "m"], ["s1b", "sum_receiver", "m"], ["s", "add", "s1a", "s1b"]
    ]
    assert not build_recipe(spec).recipe_plan["blocks"]["filter"]["rewrites"]
    block["ops"][index] = ["s1a", "sum_receiver", "x"]
    with pytest.raises(ValueError, match="sum_receiver needs edge"):
        check_recipe(spec)


def test_attention_and_so2_example():
    path = ROOT / "example/compiler/attention_so2.yaml"
    verify(path)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(23)
        model = build_example(load_recipe(path), True)
    block = model.recipe_plan["blocks"]["exchange"]
    assert model.schedule == [0, 0] and block["cache_radial"]
    assert block["rewrites"] == [
        "sparse_head_dot score", "gather_degree_rotate local", "rotated_sum delta",
    ]
    batch = make_batch(random_molecules(113, [6]))
    rotation = torch.tensor([[0.36, -0.48, 0.8], [0.8, 0.6, 0.0], [-0.48, 0.64, 0.6]], dtype=torch.double)
    a = forward(model, batch, torch.double)
    b = forward(model, dict(batch, Ra=batch["Ra"] @ rotation + 1.0), torch.double)
    torch.testing.assert_close(a["E"], b["E"], atol=1e-8, rtol=1e-8)
    torch.testing.assert_close(a["Fa"] @ rotation, b["Fa"], atol=1e-8, rtol=1e-8)


@pytest.mark.parametrize("name", ["scalar", "hybrid", "windowed_attention", "so2_bottleneck"])
def test_tutorial_energy_forces_and_gradients(name):
    verify(RECIPES / f"{name}.yaml")
