"""Cartesian density and invariant updates against the CACE water preset."""

import json
from copy import deepcopy
from pathlib import Path

import pytest
import torch

from enerzyme.models.mp.fusion import compile_layers
from enerzyme.models.mp.recipe import check_recipe, load_recipe
from enerzyme.utils.config_handler import YamlHandler
from enerzyme.diagnostics.harness import build, forward, make_batch, random_molecules


CONFIG = Path(__file__).resolve().parents[1] / "enerzyme" / "config" / "recipe_cace.yaml"


def _match(native, recipe):
    pairs = []

    def copy(src, dst):
        dst.load_state_dict(src.state_dict(), strict=True)
        pairs.extend((p, dst.get_parameter(name)) for name, p in src.named_parameters())

    copy(native.pre_sequence, recipe.pre_sequence)
    copy(native.post_sequence, recipe.post_sequence)
    fn = recipe.blocks[0].fn
    copy(native.embed.receiver_proj, fn.op_projected)
    copy(native.embed.angular, fn.op_angular)
    copy(native.embed.mix, fn.op_bank)
    copy(native.embed.symmetrizer, fn.op_initial)
    if native.blocks:
        assert native.embed.mix is native.blocks[0].mix
        copy(native.blocks[0].gate.h, fn.op_gates)
        copy(native.embed.symmetrizer, fn.op_final)
        if "a" in native.messages:
            for source, target in (
                (native.blocks[0].prefactor, fn.op_filtered.prefactor),
                (native.blocks[0].inv_r0, fn.op_filtered.inv_r0),
                (native.blocks[0].memory_coef, fn.op_memory.weight),
            ):
                with torch.no_grad():
                    target.copy_(source)
                pairs.append((source, target))
    assert {p for p, _ in pairs} == set(native.parameters())
    assert {q for _, q in pairs} == set(recipe.parameters())
    assert len(pairs) == len(set(native.parameters()))
    return pairs


@pytest.fixture(scope="module", params=["cpu", "cuda"])
def models(request):
    return _models(request.param, "water")


def _models(device, preset):
    from enerzyme.models.cace.defaults import DEFAULT_BUILD_PARAMS, DEFAULT_LAYER_PARAMS
    from enerzyme.models.cace.presets import PAPER_PRESETS

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    config = CONFIG if preset == "water" else CONFIG.with_name("recipe_cace_ethanol.yaml")
    settings = PAPER_PRESETS[preset]
    layers = deepcopy(DEFAULT_LAYER_PARAMS)
    next(layer for layer in layers if layer["name"] == "Core")["params"]["preset"] = preset
    params = dict(
        DEFAULT_BUILD_PARAMS,
        dim_embedding=settings["dim_embedding"],
        num_rbf=settings["num_rbf"],
        cutoff_sr=settings["cutoff"],
    )
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(56)
        native = build("cace", layers, params).double().to(device)
        variants = []
        for optimize in (False, True):
            ff = YamlHandler(config).read_yaml().Modelhub.internal_FFs.FF01
            if preset == "bpa":
                ff.build_params.update(params)
                ff.build_params.recipe.window_exponent = settings["envelope_p"]
                ops = ff.build_params.recipe.blocks.density.ops
                next(op for op in ops if op[1] == "shell_decay")[-1] = settings["cutoff"]
            recipe = build("recipe", ff.layers, dict(ff.build_params, optimize=optimize)).double().to(device)
            assert recipe.feature_spec == native.feature_spec
            torch.testing.assert_close(
                recipe.blocks[0].fn.op_projected.weight,
                torch.eye(native.dim_embedding, device=device, dtype=torch.double),
            )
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


def _compare(expected, actual, pairs):
    torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)
    for p, q in pairs:
        assert (p.grad is None) == (q.grad is None)
        if p.grad is not None:
            torch.testing.assert_close(q.grad, p.grad, atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize("case", ["batch", "sparse", "asymmetric", "isolated"])
def test_recipe_cace(models, case):
    native, variants = models
    batch = _batch(case, next(native.parameters()).device)
    ref = _evaluate(native, batch)
    assert ref["atom_feature"].shape == (len(batch["Za"]), 1296)
    if case == "isolated":
        assert not ref["atom_feature"].count_nonzero() and not ref["Fa"].count_nonzero()
        assert native.embed.mix.weight.grad is None
        assert native.blocks[0].gate.h.weight.grad is None
    else:
        assert ref["Fa"].norm() > 0
        assert native.embed.mix.weight.grad.norm() > 0
        assert native.blocks[0].gate.h.weight.grad.norm() > 0
    for recipe, pairs in variants:
        for enabled in (False, True):
            compile_layers(recipe, enabled=enabled)
            _compare(ref, _evaluate(recipe, batch), pairs)


@pytest.mark.parametrize("external_window", [False, True])
def test_geometry_and_external_cutoff_gradients(models, external_window):
    native, variants = models
    device = next(native.parameters()).device
    inputs = {
        "idx_i_sr": torch.tensor([0, 0, 1], device=device),
        "idx_j_sr": torch.tensor([1, 2, 2], device=device),
    }
    # Independent distances distinguish the input geometry from a recomputed vector norm.
    variables = {
        "Dij_sr": [1.2, 0.8, 1.4],
        "vij_sr": [[0.1, -0.2, 1.2], [0.2, -0.4, 0.3], [-0.3, 0.9, -0.1]],
    }
    if external_window:
        variables["cutoff_values_sr"] = [0.35, 0.43, 0.56]
    for key, values in variables.items():
        inputs[key] = torch.tensor(values, dtype=torch.double, device=device, requires_grad=True)
    inputs["atom_embedding"] = torch.arange(9, dtype=torch.double, device=device).reshape(3, 3) / 7
    inputs["rbf"] = torch.arange(18, dtype=torch.double, device=device).reshape(3, 6) / 19

    def run(model):
        out = model.get_output(**inputs)["atom_feature"]
        gradients = torch.autograd.grad(out.square().sum(), [inputs[k] for k in variables], create_graph=True)
        mixed = torch.autograd.grad(gradients[0].square().sum(), inputs["vij_sr"])[0]
        return out, gradients, mixed

    ref = run(native)
    assert all(x.norm() > 0 for x in ref[1])
    for recipe, _ in variants:
        torch.testing.assert_close(run(recipe), ref, atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("preset", ["ethanol", "bpa"])
def test_full_density_messages(preset, device):
    native, variants = _models(device, preset)
    for case in ("batch", "asymmetric", "isolated"):
        batch = _batch(case, device)
        ref = _evaluate(native, batch)
        assert ref["atom_feature"].shape[1] == 3456
        block = native.blocks[0]
        if case != "isolated":
            for p in (block.prefactor, block.inv_r0, block.memory_coef, block.gate.h.weight):
                assert p.grad.norm() > 0
        for recipe, pairs in variants:
            for enabled in (False, True):
                compile_layers(recipe, enabled=enabled)
                _compare(ref, _evaluate(recipe, batch), pairs)


def test_shared_filter_hook_reaches_both_contractions(models):
    recipe = models[1][1][0]
    batch = _batch("batch", next(recipe.parameters()).device)
    calls = []

    def remove_filter(module, inputs, bank):
        weight, shells = bank
        calls.append(weight.shape)
        return weight * 0, shells

    compile_layers(recipe, enabled=True)
    with recipe.blocks[0].fn.op_bank.register_forward_hook(remove_filter):
        features = forward(recipe, batch, torch.double, train=True)["atom_feature"]
    assert calls == [(4, 6, 12, 9)]
    assert features.count_nonzero() == 0


def _spec():
    params = load_recipe(CONFIG)["Modelhub"]["internal_FFs"]["FF01"]["build_params"]
    return dict(
        params["recipe"], channels=params["dim_embedding"], num_rbf=params["num_rbf"], cutoff=params["cutoff_sr"]
    )


@pytest.mark.parametrize("local", [True, False])
def test_edit_density_depth_and_body_order(models, local):
    """Drop the update for water-local, or include the fourth-order invariants."""
    from enerzyme.models.cace.defaults import DEFAULT_LAYER_PARAMS

    device = next(models[0].parameters()).device
    layers = deepcopy(DEFAULT_LAYER_PARAMS)
    core = next(layer for layer in layers if layer["name"] == "Core")
    ff = YamlHandler(CONFIG).read_yaml().Modelhub.internal_FFs.FF01
    program = ff.build_params.recipe
    block = program.blocks.density
    if local:
        core["params"] = {"preset": "water-local"}
        first = next(i for i, op in enumerate(block.ops) if op[0] == "initial")
        block.ops = block.ops[: first + 1]
        block.returns.features = "initial"
        program.state.features.width = 648
    else:
        core["params"]["max_nu"] = 4
        for op in block.ops:
            if op[1] == "density_invariants":
                op[-1] = 4
        # For lmax=3 there is one additional fourth-order contraction.
        program.state.features.width = 2 * 12 * 7 * 9
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(47)
        native = build("cace", layers).double().to(device)
        recipe = build("recipe", ff.layers, ff.build_params).double().to(device)
        assert recipe.feature_spec == native.feature_spec
        pairs = _match(native, recipe)
    batch = _batch("asymmetric", device)
    _compare(_evaluate(native, batch), _evaluate(recipe, batch), pairs)


def test_density_schema_and_types():
    jsonschema = pytest.importorskip("jsonschema")
    schema = json.loads((CONFIG.parent / "recipes" / "recipe.schema.json").read_text())
    ethanol = load_recipe(CONFIG.with_name("recipe_cace_ethanol.yaml"))["Modelhub"]["internal_FFs"]["FF01"]
    jsonschema.validate(dict(ethanol["build_params"]["recipe"], channels=4, num_rbf=6, cutoff=4.0), schema)
    spec = _spec()
    jsonschema.validate(spec, schema)
    ports = check_recipe(spec)[1]["density"].ports
    assert ports["edge"].shape == (6 * 20, 9)
    assert ports["mixed"].shape == (12 * 20, 9)
    assert ports["initial"].width == 648
    spec["blocks"]["density"]["ops"].append(["bad", "density_invariants", "mixed", 5])
    assert not jsonschema.Draft202012Validator(schema).is_valid(spec)


def test_identity_requires_square_channels_and_readout_requires_flat_features():
    from enerzyme.diagnostics.harness import recipe_pipeline

    spec = _spec()
    spec["blocks"]["density"]["ops"][0][-1]["width"] = 5
    with pytest.raises(ValueError, match="square"):
        check_recipe(spec)
    layers, params = recipe_pipeline(CONFIG)
    params["recipe"]["output_mode"] = "layers"
    with pytest.raises(TypeError, match="single-step scalar"):
        build("recipe", layers, params)


@pytest.mark.parametrize(
    "line,error",
    [
        (["bad", "channel_outer", "x", "left"], "same domain"),
        (["bad", "cartesian_basis", "rbf", 3], "polar edge vector"),
        (["bad", "cartesian_basis", "direction", True], "lmax"),
        (["bad", "density_product", "rbf", "direction", "pair"], "Cartesian monomials"),
        (["bad", "shell_filter", "x", 4], "Cartesian density"),
        (["bad", "shell_mix", "mixed", "bank"], "radial count"),
        (["bad", "linear_no_bias", "bank", "C"], "parameter"),
        (["bad", "scale", "bank", 2], "parameter"),
        (["bad", "shell_gate", "edge", "pair"], "one scalar per degree"),
        (["bad", "shell_decay", "mixed", "bond_length", "window", 5.0], "edge densities"),
        (["bad", "shell_decay", "edge", "rbf", "window", 5.0], "scalar distances"),
        (["bad", "shell_decay", "edge", "bond_length", "window", 0.0], "positive length"),
        (["bad", "shell_scale", "mixed", True], "finite initial"),
        (["bad", "density_invariants", "mixed", 5], "body order"),
    ],
)
def test_density_contracts(line, error):
    spec = _spec()
    spec["blocks"]["density"]["ops"].append(line)
    with pytest.raises(ValueError, match=error):
        check_recipe(spec)
