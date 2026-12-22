"""BOTNet assembled from radial, tensor product, reduction and skip instructions."""

import json
from pathlib import Path

import pytest
import torch

from enerzyme.models.mp.fusion import compile_layers
from enerzyme.models.mp.recipe import build_recipe, check_recipe, load_recipe
from enerzyme.utils.config_handler import YamlHandler
from enerzyme.diagnostics.harness import build, forward, make_batch, random_molecules


CONFIG = Path(__file__).resolve().parents[1] / "enerzyme" / "config" / "recipe_botnet.yaml"


def _match(native, recipe):
    pairs = []

    def copy(source, target):
        target.load_state_dict(source.state_dict(), strict=True)
        pairs.extend((p, target.get_parameter(name)) for name, p in source.named_parameters())

    copy(native.pre_sequence, recipe.pre_sequence)
    copy(native.post_sequence, recipe.post_sequence)
    for i, (source, target) in enumerate(zip(native.blocks, recipe.blocks, strict=True)):
        interaction, fn = source.module, target.fn
        copy(interaction.linear_up, fn.op_up)
        copy(interaction.conv_tp_weights, fn.op_weights.net)
        assert interaction.conv_tp.instructions == fn.op_message.instructions
        copy(interaction.conv_tp, fn.op_message)
        copy(interaction.linear, fn.op_mixed)
        copy(interaction.skip_tp, fn.op_selected if i == 0 else fn.op_skip)
    assert {p for p, _ in pairs} == set(native.parameters())
    assert {q for _, q in pairs} == set(recipe.parameters())
    return pairs


@pytest.fixture(scope="module", params=["cpu", "cuda"])
def models(request):
    device = request.param
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(24)
        native = build("botnet").double().to(device)
        variants = []
        for optimize in (False, True):
            ff = YamlHandler(CONFIG).read_yaml().Modelhub.internal_FFs.FF01
            params = dict(ff.build_params, optimize=optimize)
            recipe = build(ff.architecture, ff.layers, params).double().to(device)
            assert recipe.feature_spec == native.feature_spec
            variants.append((recipe, _match(native, recipe)))
        variants[1][0].load_state_dict(variants[0][0].state_dict(), strict=True)
    return native, variants


def _batch(case, device):
    mols = random_molecules(108, [1] if case == "isolated" else [5, 4, 1])
    if case == "sparse":
        for mol in mols:
            mol["Ra"] *= 2
    batch = make_batch(mols)
    if case == "asymmetric":
        keep = batch["idx_i"] < batch["idx_j"]
        for key in ("idx_i", "idx_j"):
            batch[key] = batch[key][keep]
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}


def _evaluate(model, batch):
    model.zero_grad(set_to_none=True)
    out = forward(model, batch, torch.double, train=True)
    (out["E"].square().mean() + (out["Fa"] - batch["Ra"].cos()).square().mean()).backward()
    return {k: out[k].detach() for k in ("atom_embedding", "rbf", "atom_feature", "Ea", "E", "Fa")}


def _check_gradients(pairs):
    for p, q in pairs:
        assert (p.grad is None) == (q.grad is None)
        if p.grad is not None:
            torch.testing.assert_close(q.grad, p.grad, atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize("case", ["batch", "sparse", "asymmetric", "isolated"])
def test_recipe_botnet(models, case):
    native, variants = models
    batch = _batch(case, next(native.parameters()).device)
    ref = _evaluate(native, batch)
    assert ref["atom_feature"].shape == (len(batch["Za"]), 144, 2)
    if case == "isolated":
        assert not ref["rbf"].numel() and not ref["Fa"].count_nonzero()
        assert native.blocks[0].module.linear_up.weight.grad is None
        assert native.blocks[0].module.linear.weight.grad.norm() == 0
    else:
        assert ref["Fa"].norm() > 0
        assert all(p.grad is not None and p.grad.norm() > 0 for p in native.parameters() if p.requires_grad)
    for recipe, pairs in variants:
        for enabled in (False, True):
            compile_layers(recipe, enabled=enabled)
            got = _evaluate(recipe, batch)
            torch.testing.assert_close(got, ref, atol=1e-10, rtol=1e-10)
            _check_gradients(pairs)


def test_angular_features_and_gradients(models):
    # Exercise both layers' higher degrees, including the final l=1 and l=2
    # channels that have no direct connection to the scalar energy heads.
    native, variants = models
    batch = _batch("asymmetric", next(native.parameters()).device)

    def evaluate(model):
        model.zero_grad(set_to_none=True)
        out = forward(model, batch, torch.double, train=True)
        _, vector, tensor = out["atom_feature"].split((16, 48, 80), dim=1)
        assert all((degree.square().sum((0, 1)) > 0).all() for degree in (vector, tensor))
        (vector.square().sum() + tensor.square().sum()).backward()
        return out["Ra"].grad

    ref = evaluate(native)
    assert ref.norm() > 0
    for recipe, pairs in variants:
        torch.testing.assert_close(evaluate(recipe), ref, atol=1e-10, rtol=1e-10)
        _check_gradients(pairs)


def _spec():
    params = load_recipe(CONFIG)["Modelhub"]["internal_FFs"]["FF01"]["build_params"]
    return dict(
        params["recipe"], channels=params["dim_embedding"], num_rbf=params["num_rbf"], cutoff=params["cutoff_sr"]
    )


def test_e3nn_radial_schema():
    jsonschema = pytest.importorskip("jsonschema")
    schema = json.loads((CONFIG.parent / "recipes" / "recipe.schema.json").read_text())
    spec = _spec()
    jsonschema.validate(spec, schema)
    weights = next(op for op in spec["blocks"]["first"]["ops"] if op[0] == "weights")
    weights[-1]["style"] = "unknown"
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(spec, schema)


@pytest.mark.parametrize(
    "change, error",
    [
        ({"style": "unknown"}, "style e3nn"),
        ({"bias": True}, "style e3nn"),
        ({"widths": []}, "needs output widths"),
        ({"widths": ["C"]}, "needs 48 scalar weights"),
    ],
)
def test_e3nn_radial_errors(change, error):
    spec = _spec()
    weights = next(op for op in spec["blocks"]["first"]["ops"] if op[0] == "weights")
    weights[-1].update(change)
    with pytest.raises(ValueError, match=error):
        check_recipe(spec)


def test_species_projection_preserves_e3nn_radial_network():
    spec = load_recipe(CONFIG.parent / "recipes" / "species_filter.yaml")
    profile = next(op for op in spec["blocks"]["filter"]["ops"] if op[0] == "profile")
    profile[-1] = {"widths": profile[-1], "style": "e3nn"}
    with torch.random.fork_rng(devices=[]):
        plain = build_recipe(spec, optimize=False)
        fast = build_recipe(spec, optimize=True)
    fast.load_state_dict(plain.state_dict(), strict=True)
    plan = fast.recipe_plan["blocks"]["filter"]
    assert plan["cache_radial"]
    assert "species_projection profile" not in plan["rewrites"]
