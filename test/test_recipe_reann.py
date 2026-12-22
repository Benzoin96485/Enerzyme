"""Recursive orbital densities, coefficients and energy/force gradients."""

import json
from copy import deepcopy
from pathlib import Path

import pytest
import torch

from enerzyme.models.mp.fusion import compile_layers
from enerzyme.models.mp.recipe import check_recipe
from enerzyme.diagnostics.harness import build, forward, make_batch, random_molecules, recipe_pipeline


CONFIG = Path(__file__).resolve().parents[1] / "enerzyme" / "config"
NAMES = ("reann", "equireann")


def _match(native, recipe):
    pairs = []

    def copy(src, dst):
        dst.load_state_dict(src.state_dict(), strict=True)
        pairs.extend((p, dst.get_parameter(name)) for name, p in src.named_parameters())

    copy(native.pre_sequence, recipe.pre_sequence)
    copy(native.post_sequence, recipe.post_sequence)
    fn = recipe.blocks[0].fn
    copy(native.embed.coeff, fn.op_coeff)
    with torch.no_grad():
        fn.op_bank.weight.copy_(native.embed.hyper.reshape_as(fn.op_bank.weight))
    pairs.append((native.embed.hyper, fn.op_bank.weight))
    for step, block in enumerate(native.blocks, 1):
        mlp = block.shared
        copy(mlp.proj, getattr(fn, f"op_proj{step}"))
        for suffix, layer in zip(("a", "b"), mlp.blocks[0], strict=True):
            copy(layer.activation, getattr(fn, f"op_act{step}{suffix}"))
            if layer.norm is not None:
                copy(layer.norm, getattr(fn, f"op_norm{step}{suffix}"))
            copy(layer.linear, getattr(fn, f"op_linear{step}{suffix}"))
        copy(mlp.out_act, getattr(fn, f"op_act{step}out"))
        copy(mlp.out, getattr(fn, f"op_out{step}"))
    assert {p for p, _ in pairs} == set(native.parameters())
    assert {q for _, q in pairs} == set(recipe.parameters())
    assert len(pairs) == len(set(native.parameters())) == len(set(recipe.parameters()))
    return pairs


def _check_initial(native, recipe):
    fn = recipe.blocks[0].fn
    bank = fn.op_bank.weight
    assert bank.shape == (
        1 if native.embed.hyper.ndim == 3 else len(native.blocks) + 1,
        3,
        native.nwave,
        native.n_orbit,
    )
    torch.testing.assert_close(bank, bank[0, 0].expand_as(bank))
    torch.testing.assert_close(fn.op_coeff.state_dict(), native.embed.coeff.state_dict())
    for step, block in enumerate(native.blocks, 1):
        mlp = block.shared
        for suffix, act in (
            ("a", mlp.blocks[0][0].activation),
            ("b", mlp.blocks[0][1].activation),
            ("out", mlp.out_act),
        ):
            target = getattr(fn, f"op_act{step}{suffix}")
            torch.testing.assert_close(target.state_dict(), act.state_dict())
        for layer in (getattr(fn, f"op_linear{step}b"), getattr(fn, f"op_out{step}")):
            assert not layer.weight.count_nonzero() and not layer.bias.count_nonzero()


@torch.no_grad()
def _activate(native):
    """Break shell/step symmetry and open both zero-initialized residual paths."""
    for module in (native.embed, native.blocks):
        for name, p in module.named_parameters():
            p.add_(torch.randn(p.shape, dtype=p.dtype).to(p.device) * 0.04)
            if name.endswith(("alpha", "beta")):
                p.add_(0.3)


def _cumulene(layers, params):
    """Edit the default EquiREANN graph to use the eight-orbital, two-update preset."""
    from enerzyme.models.equireann.defaults import (
        DEFAULT_BUILD_PARAMS,
        DEFAULT_LAYER_PARAMS,
        PUBLISHED_CUMULENE_CORE_PARAMS,
    )

    native_layers = deepcopy(DEFAULT_LAYER_PARAMS)
    settings = PUBLISHED_CUMULENE_CORE_PARAMS
    next(layer for layer in native_layers if layer["name"] == "Core")["params"].update(settings)
    for stack in (native_layers, layers):
        readout = next(layer for layer in stack if layer["name"] == "SimpleReadout")
        readout["params"]["hidden_dims"] = settings["hidden_dims"]
    program = params["recipe"]
    params["num_rbf"] = program["num_rbf"] = settings["nwave"]
    program["state"]["features"]["width"] = settings["n_orbit"]
    for op in program["blocks"]["orbital"]["ops"]:
        if op[1] == "power_filter":
            op[-1]["width"] = settings["n_orbit"]
        elif op[0] == "coeff":
            op[-1]["width"] = settings["nwave"]
        elif op[1] == "tempered":
            op[-1]["fan"] = settings["n_orbit"] if op[0].endswith("a") else settings["hidden_dims"][0]
        elif op[1] in ("linear", "zero_linear"):
            op[-1] = settings["nwave"] if op[0].startswith("out") else settings["hidden_dims"][0]
    return build("equireann", native_layers, dict(DEFAULT_BUILD_PARAMS, num_rbf=settings["nwave"]))


def _models(name, device, *, active=False, cumulene=False):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(91)
        layers, params = recipe_pipeline(CONFIG / f"recipe_{name}.yaml")
        native = _cumulene(layers, params) if cumulene else build(name)
        native = native.double().to(device)
        variants = []
        for optimize in (False, True):
            recipe = build("recipe", layers, dict(params, optimize=optimize)).double().to(device)
            assert recipe.feature_spec == native.feature_spec
            _check_initial(native, recipe)
            variants.append(recipe)
        if active:
            _activate(native)
        variants = [(recipe, _match(native, recipe)) for recipe in variants]
        variants[1][0].load_state_dict(variants[0][0].state_dict(), strict=True)
    return native, variants


@pytest.fixture(scope="module", params=[(name, device) for name in NAMES for device in ("cpu", "cuda")])
def models(request):
    return _models(*request.param)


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
    keys = ("atom_embedding", "rbf", "edge_envelope_weight", "atom_feature", "Ea", "E", "Fa")
    return {k: out[k].detach() for k in keys}


def _compare(expected, actual, pairs):
    torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)
    for p, q in pairs:
        assert (p.grad is None) == (q.grad is None)
        if p.grad is not None:
            torch.testing.assert_close(q.grad.reshape_as(p), p.grad, atol=1e-10, rtol=1e-10)


def _check_case(native, variants, case, active):
    batch = _batch(case, next(native.parameters()).device)
    ref = _evaluate(native, batch)
    assert ref["atom_feature"].shape == (len(batch["Za"]), native.n_orbit)
    assert ref["rbf"].shape[1] == native.nwave
    if case == "isolated":
        assert not ref["atom_feature"].count_nonzero() and not ref["Fa"].count_nonzero()
        assert all(
            p.grad is None for m in (native.pre_sequence, native.embed, native.blocks) for p in m.parameters()
        )
    else:
        assert ref["Fa"].norm() > 0
        assert native.embed.hyper.grad.norm() > 0
        assert all(p.grad is not None for p in native.parameters() if p.requires_grad)
        for name, p in native.pre_sequence.named_parameters():
            if name.endswith((".rs", ".inta")):
                assert p.grad.norm() > 0
        if active:
            assert native.embed.coeff.weight.grad.norm() > 0
            for block in native.blocks:
                mlp = block.shared
                for p in (
                    mlp.proj.weight,
                    mlp.blocks[0][0].activation.alpha,
                    mlp.blocks[0][1].linear.weight,
                    mlp.out.weight,
                ):
                    assert p.grad.norm() > 0
    for recipe, pairs in variants:
        for enabled in (False, True):
            compile_layers(recipe, enabled=enabled)
            _compare(ref, _evaluate(recipe, batch), pairs)


@pytest.mark.parametrize("case", ["batch", "sparse", "asymmetric", "isolated"])
def test_recipe_reann(models, case):
    _check_case(*models, case, active=False)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("name,cumulene", [("reann", False), ("equireann", False), ("equireann", True)])
def test_activated_orbital_updates(name, device, cumulene):
    native, variants = _models(name, device, active=True, cumulene=cumulene)
    if cumulene:
        assert native.n_orbit == 8 and len(native.blocks) == 2
    for case in ("batch", "sparse", "asymmetric", "isolated"):
        _check_case(native, variants, case, active=True)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_replace_basis_and_window(device):
    """Swap both input layers without editing the orbital operations."""
    from enerzyme.models.equireann.defaults import DEFAULT_LAYER_PARAMS

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    layers, params = recipe_pipeline(CONFIG / "recipe_equireann.yaml")
    native_layers = deepcopy(DEFAULT_LAYER_PARAMS)
    for stack in (native_layers, layers):
        basis = next(layer for layer in stack if layer["name"] == "SpeciesGaussianRBF")
        basis.update(name="BesselRBF", params={"flavor": "default", "trainable": True, "apply_cutoff_fn": False})
        envelope = next(layer for layer in stack if layer["name"] == "EdgeEnvelope")
        envelope["params"]["kind"] = "cosine"
    params["recipe"]["window_kind"] = "cosine"
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(25)
        native = build("equireann", native_layers).double().to(device)
        _activate(native)
        recipe = build("recipe", layers, params).double().to(device)
        pairs = _match(native, recipe)
    _check_case(native, [(recipe, pairs)], "asymmetric", active=True)


@pytest.mark.parametrize("external_window", [False, True])
def test_independent_orbital_inputs(models, external_window):
    """Exercise the distance fallback and a separately supplied differentiable window."""
    native, variants = models
    device = next(native.parameters()).device
    inputs = {
        "idx_i_sr": torch.tensor([0, 0, 1, 2], device=device),
        "idx_j_sr": torch.tensor([1, 2, 2, 0], device=device),
        "Za": torch.tensor([1, 6, 8], device=device),
        "atom_embedding": torch.ones(3, native.dim_embedding, device=device, dtype=torch.double),
        "Dij_sr": torch.tensor([1.7, 1.1, 1.5, 1.1], device=device, dtype=torch.double),
        "vij_sr": torch.tensor(
            [[0.1, -0.2, 1.2], [0.2, -0.4, 0.3], [-0.3, 0.9, -0.1], [-0.2, 0.4, -0.3]],
            device=device,
            dtype=torch.double,
        ),
        "rbf": torch.linspace(0.1, 0.9, 4 * native.nwave, device=device, dtype=torch.double).reshape(4, -1),
    }
    if external_window:
        inputs["edge_envelope_weight"] = torch.tensor([0.2, 0.6, 0.1, 0.6], device=device, dtype=torch.double)
    field = "edge_envelope_weight" if external_window else "Dij_sr"
    variables = [inputs[k].requires_grad_() for k in ("vij_sr", "rbf", field)]

    def run(model):
        features = model.get_output(**inputs)["atom_feature"]
        gradients = torch.autograd.grad(features.square().sum(), variables, create_graph=True)
        mixed = torch.autograd.grad(gradients[0].square().sum(), variables[1:])
        return features, gradients, mixed

    ref = run(native)
    assert all(x.norm() > 0 for x in (*ref[1], *ref[2]))
    for recipe, _ in variants:
        torch.testing.assert_close(run(recipe), ref, atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize("name", ["reann", "equireann"])
def test_external_window_uses_the_network_precision(name):
    native, variants = _models(name, "cpu", active=True)
    inputs = dict(
        atom_embedding=torch.ones(3, native.dim_embedding),
        Za=torch.tensor([1, 6, 8]),
        idx_i_sr=torch.tensor([0, 1, 2]),
        idx_j_sr=torch.tensor([1, 2, 0]),
        vij_sr=torch.tensor([[1.0, 0.3, 0.0], [-0.2, 0.1, 0.3], [0.0, 0.0, 1.0]], dtype=torch.double),
        rbf=torch.full((3, native.nwave), 0.2, dtype=torch.double),
        edge_envelope_weight=torch.tensor([0.4, 0.7, 0.3], dtype=torch.double, requires_grad=True),
    )

    def run(model):
        x = model.get_output(**inputs)["atom_feature"]
        assert x.dtype == torch.float32
        return x, torch.autograd.grad(x.sum(), inputs["edge_envelope_weight"])[0]

    # All geometry is supplied independently, including the window. No
    # distances are needed by either Core in this case.
    reference = run(native.float())
    for model, _ in variants:
        torch.testing.assert_close(run(model.float()), reference, atol=1e-5, rtol=1e-5)


def _spec(name):
    _, params = recipe_pipeline(CONFIG / f"recipe_{name}.yaml")
    return dict(params["recipe"], channels=params["dim_embedding"], cutoff=params["cutoff_sr"])


@pytest.mark.parametrize("name", NAMES)
def test_orbital_schema_and_types(name):
    jsonschema = pytest.importorskip("jsonschema")
    schema = json.loads((CONFIG / "recipes" / "recipe.schema.json").read_text())
    spec = _spec(name)
    jsonschema.validate(spec, schema)
    ports = check_recipe(spec)[1]["orbital"].ports
    assert ports["psi0"].shape == (13, spec["num_rbf"])
    assert ports["mixed0"].shape == (13, spec["state"]["features"]["width"])
    assert ports["bank"].domain == "parameter"
    assert ports["density0"] == ports["features"]


@pytest.mark.parametrize(
    "op,error",
    [
        (["bad", "cartesian_powers", "rbf", "window", 2], "polar edge vector"),
        (["bad", "cartesian_powers", "bond_vector", "rbf", 2], "scalar edge weight"),
        (["bad", "cartesian_powers", "bond_vector", "window", True], "degree"),
        (["bad", "power_filter", "psi0", {"width": 5, "count": 0}], "positive matrix count"),
        (["bad", "power_mix", "mixed0", "bank", 0], "channel width"),
        (["bad", "power_mix", "psi0", "bank", 1], "slot"),
        (["bad", "power_mix", "psi0", "bank", True], "slot"),
        (["bad", "power_norm", "pair"], "node Cartesian powers"),
        (["bad", "tempered", "x", {"kind": "relu_like", "fan": 0}], "positive integer fan"),
        (["bad", "tempered", "psi0", {"kind": "tanh_like", "fan": 8}], "scalar features"),
    ],
)
def test_orbital_contracts(op, error):
    spec = _spec("reann")
    spec["blocks"]["orbital"]["ops"].append(op)
    with pytest.raises(ValueError, match=error):
        check_recipe(spec)
