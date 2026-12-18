"""Opt-in distance-dependent angular resolution in live and standalone recipes."""

import pytest
import torch

from enerzyme.models.loss import LOSS_REGISTER, training_loss
from enerzyme.models.mp.equivariant.ral import Resolution
from enerzyme.models.mp.fusion import compile_layers
from enerzyme.models.mp.fusion_cost import FusionPolicy
from enerzyme.models.mp.recipe import band_options, build_recipe, check_recipe, explain_rewrites, transfer_ral_weights
from enerzyme.models.mp.recipe.ir import load_model_document
from enerzyme.models.mp.recipe.ral import _settings
from enerzyme.models.presets import default_params
from recipe_forces import fullgraph_forces
from recipe_line import CONFIG, evaluate, schema
from scripts.core_harness import build, forward, make_batch, random_molecules, recipe_pipeline


NAMES = ("esen", "nequip", "equflashv2")


def _model(name, ral=None, **kwargs):
    params, layers = default_params(name)
    params["block_backend"] = "recipe"
    if ral is not None:
        params["ral"] = ral
    core = next(layer for layer in layers if layer["name"] == "Core")["params"]
    if name == "nequip":
        core.update(num_features=5, num_layers=2, l_max=2)
    if name == "esen":
        core.update(sphere_channels=6, hidden_channels=7, edge_channels=5)
    core.update(kwargs)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(91)
        return build(name, layers, params).double()


def _batch():
    return make_batch(random_molecules(19, [7, 5, 1]))


@pytest.mark.parametrize("name", NAMES)
def test_disabled_preserves_weights_and_full_resolution_matches_baseline(name):
    base = _model(name)
    off = _model(name, dict(enabled=False, radii=[2.0]))
    assert "ral" not in off.block_recipe["template"]
    assert not any(isinstance(layer, Resolution) for layer in base.modules())
    assert list(base.state_dict()) == list(off.state_dict())
    off.load_state_dict(base.state_dict(), strict=True)
    expected = evaluate(base, _batch())
    torch.testing.assert_close(evaluate(off, _batch()), expected, rtol=0, atol=0)
    cutoff = base.block_recipe["template"]["cutoff"]
    full = _model(name, dict(enabled=True, radii=[cutoff], widths=[1.0e-6]))
    missing, extra = full.load_state_dict(base.state_dict(), strict=False)
    assert not extra and missing == [f"blocks.{i}.ral.radii" for i in range(len(base.blocks))]
    torch.testing.assert_close(evaluate(full, _batch()), expected, atol=1.0e-9, rtol=1.0e-9)


@pytest.mark.parametrize("name", NAMES)
def test_trainable_gates_force_gradients_freeze_and_penalty(name):
    opts = dict(enabled=True, learnable=True, radii=[3.25], widths=[2.0])
    model = _model(name, opts)
    out = forward(model, _batch(), torch.double, train=True)
    routers = [b.ral for b in model.blocks]
    assert len(set(id(r.radii) for r in routers)) == len(routers)
    gates = out["ral_gates"]
    assert gates.shape[1] == 1 and 0 < gates.mean() < 1
    term = LOSS_REGISTER["ral_penalty"](weights=[2.0], weight=0.3)
    penalty = term(out, {})
    torch.testing.assert_close(penalty, 0.6 * gates.mean())
    assert next(term.components(out, {})).count == gates.shape[0]
    grads = torch.autograd.grad(out["Fa"].square().sum(), [r.radii for r in routers], retain_graph=True)
    assert all(torch.isfinite(g).all() for g in grads) and any(g.abs().sum() > 0 for g in grads)
    penalty.backward()
    assert all(r.radii.grad.item() > 0 for r in routers)
    frozen = _model(name, dict(opts, learnable=False))
    frozen.load_state_dict(model.state_dict(), strict=True)
    assert all(not r.ral.radii.requires_grad for r in frozen.blocks)
    fixed = forward(frozen, _batch(), torch.double, train=True)
    assert "ral_gates" not in fixed
    torch.testing.assert_close(fixed["Fa"], out["Fa"])
    isolated = forward(model, make_batch(random_molecules(3, [1])), torch.double, train=True)
    assert term(isolated, {}).item() == 0 and torch.isfinite(isolated["E"]).all()


@pytest.mark.parametrize("name", NAMES)
def test_compact_experts_match_masked_mixture_and_force_loss_gradients(name):
    kwargs = {"lmax": 4, "mmax": 2} if name == "esen" else {}
    radii = [3.75, 2.5, 2.0] if name == "esen" else [3.25]
    opts = dict(enabled=True, mode="bands", radii=radii, transition_width=0.75)
    sparse = _model(name, opts, **kwargs)
    dense = _model(name, dict(opts, sparse=False), **kwargs)
    dense.load_state_dict(sparse.state_dict(), strict=True)
    assert list(dict(sparse.named_parameters())) == list(dict(dense.named_parameters()))
    assert sparse.blocks[0].ral.sparse and not dense.blocks[0].ral.sparse
    batch = _batch()
    expected = evaluate(dense, batch)
    actual = evaluate(sparse, batch)
    torch.testing.assert_close(actual, expected, atol=1.0e-9, rtol=1.0e-9)
    torch.testing.assert_close(
        [p.grad for p in sparse.parameters()], [p.grad for p in dense.parameters()], atol=1.0e-9, rtol=1.0e-9
    )
    # Check a coordinate derivative through the actual router and the sparse gather.
    energies = []
    for delta in (-1.0e-5, 1.0e-5):
        displaced = dict(batch, Ra=batch["Ra"].detach().clone())
        displaced["Ra"][0, 0] += delta
        energies.append(forward(sparse, displaced, torch.double)["E"].sum())
    torch.testing.assert_close(actual["Fa"][0, 0], (energies[0] - energies[1]) / 2.0e-5, atol=1.0e-6, rtol=1.0e-5)


def test_partition_of_unity_and_endpoint_derivatives():
    opts = dict(enabled=True, mode="bands", radii=[4.0, 3.0, 2.0], transition_width=0.25)
    router = Resolution(_settings(opts, 4, 6.0)).double()
    x = torch.tensor([2.75, 3.0, 3.75, 4.0], dtype=torch.double, requires_grad=True)
    weights = router.partition(x)
    assert router.experts == (1, 2, 4)
    assert weights.tolist() == [[0, 0, 1], [0, 1, 0], [0, 1, 0], [1, 0, 0]]
    probes = router.partition(torch.linspace(0.0, 6.0, 1000))
    assert (probes >= 0).all() and ((probes > 0).sum(1) <= 2).all()
    torch.testing.assert_close(probes.sum(1), torch.ones_like(probes[:, 0]))
    for y in weights.unbind(1):
        (dy,) = torch.autograd.grad(y.sum(), x, create_graph=True, retain_graph=True)
        (d2y,) = torch.autograd.grad(dy.sum(), x, retain_graph=True)
        assert not dy.any() and not d2y.any()


def test_distant_edges_skip_high_orders_and_keep_zero_gradients(monkeypatch):
    options = dict(enabled=True, mode="bands", radii=[0.75])
    model = _model("esen", options)
    router = model.blocks[0].ral
    evaluate_expert = router.evaluate
    degrees = []

    def record(degree, *args):
        degrees.append(degree)
        return evaluate_expert(degree, *args)

    monkeypatch.setattr(router, "evaluate", record)
    actual = evaluate(model, _batch())
    assert degrees == [1]
    order = model.blocks[0].module.edge_wise.so2_conv_1.so2_m_conv[1]
    assert order.fc.weight.grad is not None and not order.fc.weight.grad.any()
    reference = _model("esen", dict(options, sparse=False))
    reference.load_state_dict(model.state_dict(), strict=True)
    torch.testing.assert_close(actual, evaluate(reference, _batch()), atol=1.0e-9, rtol=1.0e-9)


def test_compiler_option_and_warmup_are_explicit():
    _, spec = schema("esen")
    opts = dict(enabled=True, radii=[3.0], learnable=True)
    standalone = build_recipe(spec, ral=opts, optimize=False)
    assert "ral" not in spec and standalone.recipe_spec["ral"] == opts
    assert "ral_gates" in standalone._output_fields
    with pytest.raises(ValueError, match="once"):
        build_recipe(standalone.recipe_spec, ral=False)
    penalty = LOSS_REGISTER["ral_penalty"](weights=[2.0], warmup_steps=100)
    for step, expected in ((0, 0.0), (50, 0.25), (100, 0.5), (500, 0.5)):
        loss = training_loss({"ral_penalty": penalty}, {"ral_gates": torch.tensor([[0.25]])}, {}, global_step=step)
        assert loss.item() == expected
    with pytest.raises(ValueError, match="learnable"):
        penalty({}, {})


@pytest.mark.parametrize("name", NAMES)
def test_examples_train_and_preserve_rotation_symmetry(name):
    path = CONFIG.parents[1] / "example" / "compiler" / "ral" / f"{name}.yaml"
    _, entry = load_model_document(path)
    model = build(name, entry.get("layers"), entry["build_params"]).double()
    batch = _batch()
    output = forward(model, batch, torch.double, train=True)
    terms = {key: LOSS_REGISTER[key](**opts) for key, opts in entry["loss"].items()}
    targets = {k: torch.zeros_like(output[k]) for k in ("E", "Fa")}
    loss = training_loss(terms, output, targets, global_step=100)
    assert loss.isfinite()
    loss.backward()
    rotation = batch["Ra"].new_tensor([[0.36, -0.48, 0.8], [0.8, 0.6, 0.0], [-0.48, 0.64, 0.6]])
    rotated = forward(model, dict(batch, Ra=batch["Ra"] @ rotation + 1.5), torch.double)
    torch.testing.assert_close(rotated["E"], output["E"], rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(rotated["Fa"], output["Fa"] @ rotation, rtol=1e-6, atol=1e-7)
    if name == "esen":
        assert model.blocks[0].ral.radii.grad.abs().sum() > 0
    else:
        assert all(b.ral.experts for b in model.blocks)


@pytest.mark.parametrize("name", NAMES)
def test_band_initialization_averages_radii_but_preserves_backbone(name):
    model = _model(name, dict(enabled=True, radii=[3.0], learnable=True))
    with torch.no_grad():
        model.blocks[0].ral.radii.fill_(3.5)
    options = band_options(model)
    assert options["radii"] == [3.0 + 0.5 / len(model.blocks)]
    bands = _model(name, options)
    with torch.no_grad():
        next(bands.parameters()).zero_()
    transfer_ral_weights(model, bands)
    for block in bands.blocks:
        assert block.ral.radii.tolist() == options["radii"]
    shared = {k: v for k, v in model.named_parameters() if ".ral." not in k}
    torch.testing.assert_close(dict(bands.named_parameters()), shared, rtol=0, atol=0)
    assert model.blocks[0].ral.radii.item() == 3.5
    with pytest.raises(ValueError, match="gated"):
        band_options(bands)


@pytest.mark.parametrize("name", NAMES)
def test_standalone_and_search_keep_explicit_ral(name):
    opts = dict(enabled=True, mode="bands", radii=[3.25])
    model = _model(name, opts)
    template = model.block_recipe["template"]
    validator, _ = schema(name)
    validator.validate(template)
    _, programs = check_recipe(template)
    assert sum(op.kind.startswith("ral_") for p in programs.values() for op in p.ops) == len(model.blocks)
    layers, params = recipe_pipeline(CONFIG / f"recipe_{name}.yaml")
    params.update(dim_embedding=model.dim_embedding, num_rbf=model.num_rbf, recipe=template)
    standalone = build("recipe", layers, params).double()
    assert standalone.recipe_plan["ral"] == opts
    for variant in (model, standalone):
        expected = evaluate(variant, _batch())
        report = explain_rewrites(variant, algebra=True, max_variants=3)
        compile_layers(variant, policy=FusionPolicy(algebra=True, max_variants=3))
        if variant.layer_plan.recipe_search is not None:
            assert variant.layer_plan.recipe_search.describe() == report
        torch.testing.assert_close(evaluate(variant, _batch()), expected, atol=1.0e-9, rtol=1.0e-9)


def test_reflection_option_is_independent_and_respects_mirrors():
    opts = dict(enabled=True, mode="bands", radii=[3.25])
    model = _model("esen", dict(opts, reflection_symmetric=True))
    standard = _model("esen", opts)
    for a, b in zip(model.blocks, standard.blocks):
        real = a.module.edge_wise.so2_conv_1.so2_m_conv[0].fc
        complex_map = b.module.edge_wise.so2_conv_1.so2_m_conv[0].fc
        assert 2 * real.weight.numel() == complex_map.weight.numel()
    batch = _batch()
    original = forward(model, batch, torch.double)
    mirror = batch["Ra"].new_tensor([-1.0, 1.0, 1.0])
    reflected = forward(model, dict(batch, Ra=batch["Ra"] * mirror), torch.double)
    torch.testing.assert_close(reflected["E"], original["E"], atol=1.0e-7, rtol=1.0e-7)
    torch.testing.assert_close(reflected["Fa"], original["Fa"] * mirror, atol=1.0e-7, rtol=1.0e-7)


@pytest.mark.parametrize("name", NAMES)
def test_compiled_forces_and_mixed_precision_still_route(name):
    model = _model(name, dict(enabled=True, mode="bands", radii=[3.25]))
    batch = _batch()
    expected = forward(model, batch, torch.double, train=True)
    actual = fullgraph_forces(model, batch)
    for field in ("E", "Fa"):
        torch.testing.assert_close(actual[field], expected[field], atol=1.0e-9, rtol=1.0e-9)
    calls = []
    with model.blocks[0].ral.register_forward_hook(lambda *args: calls.append(1)):
        with torch.autocast("cpu", torch.bfloat16):
            out = forward(model.float(), batch, torch.float32, train=True)
    assert calls == [1] and torch.isfinite(out["Fa"]).all()


@pytest.mark.parametrize(
    "options",
    [
        True,
        {},
        {"enabled": 1},
        {"enabled": "false"},
        {"enabled": True},
        dict(enabled=True, radii=[-1.0]),
        dict(enabled=True, radii=[7.0]),
        dict(enabled=True, radii=[3.0], widths=[0.0]),
        dict(enabled=True, radii=[3.0], mode="auto"),
        dict(enabled=True, radii=[3.0], mode="bands", learnable=True),
        dict(enabled=True, radii=[3.0], mode="bands", experts=[2, 1]),
    ],
)
def test_invalid_or_implicit_opt_in_rejected(options):
    _, spec = schema("esen")
    with pytest.raises(ValueError, match="ral"):
        check_recipe(dict(spec, ral=options))


def test_incompatible_preset_or_backend_rejected():
    opts = dict(enabled=True, radii=[3.0])
    with pytest.raises(ValueError, match="block_backend"):
        build("esen", build_params={"ral": opts})
    with pytest.raises(ValueError, match="lmax"):
        build("nequip", build_params=dict(block_backend="recipe", ral=opts))
    with pytest.raises(ValueError, match="ral supports"):
        build("painn", build_params=dict(block_backend="recipe", ral=opts))
    with pytest.raises(ValueError, match="boundaries"):
        _settings(dict(opts, mode="bands", radii=[3.0, 3.0, 2.0]), 4, 6.0)
