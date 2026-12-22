"""Iterated polarization over the input graph, independent of the local cutoff."""

from copy import deepcopy
import json

import pytest
import torch

from enerzyme.models.ff import get_ff_core
from enerzyme.models.mp.recipe import check_recipe
from ..helpers.recipe_polynomial import (
    CONFIG, assert_coverage, batch_for, check_graph, check_initial_vectors, check_parity,
    copy_attention, copy_module, evaluate,
)
from enerzyme.diagnostics.harness import build, recipe_pipeline


def _charged(spec):
    """Add monopoles and keep the initial dipoles for the charged readout."""
    spec["multipoles"]["charges"] = True
    spec["state"].update(
        monopole={"domain": "node", "irrep": "0e", "width": "C"},
        seed_mu={"domain": "node", "irrep": "1o", "width": "C"},
    )
    blocks = spec["blocks"]
    # Each YAML alias points to an independent parameterized program.
    for key in blocks:
        blocks[key] = deepcopy(blocks[key])
        blocks[key]["returns"].update(monopole="monopole", seed_mu="seed_mu")
    seed = blocks["seed"]
    seed["ops"].extend([
        ["charge_in", "linear", "x", {"width": "2C", "init": "torch"}],
        ["charge_hidden", "silu", "charge_in"],
        ["charge_out", "linear", "charge_hidden", {"width": "C", "init": "torch"}],
        ["q", "mul", "charge_out", "x"],
    ])
    seed["returns"].update(monopole="q", seed_mu="initial")
    for key in ("response1", "response2", "integrate"):
        ops = blocks[key]["ops"]
        norm = ops[0]["sequence"][1]
        norm[0] = ["vec_layernorm", "q_norm"]
        norm.insert(-1, "monopole")
        pos = next(i for i, op in enumerate(ops) if isinstance(op, list) and op[1] == "multipole_field")
        gain = "pole_out" if key == "integrate" else "source_out"
        ops[pos:pos + 1] = [
            ["q_source", "mul", gain, "q_norm"],
            [["field", "potential"], "multipole_field", "source", "q_source", "field_operator"],
        ]
        if key == "integrate":
            ops[pos + 2:pos + 3] = [
                ["dipolar", "dot", "source", "field"],
                ["scalar", "mul", "q_source", "potential"],
                ["energy", "add", "dipolar", "scalar"],
            ]
            ops[-1][2] = "seed_mu"


def _map(native, recipe):
    pairs = copy_attention(native, recipe)
    pima = native.blocks[-1]

    def project(layer, fn, name):
        pairs.extend(copy_module(layer[0], getattr(fn, f"op_{name}_in")))
        pairs.extend(copy_module(layer[2], getattr(fn, f"op_{name}_out")))

    seed = recipe.blocks[native.num_layers + 1].fn
    project(pima.pole, seed, "pole")
    if pima.charge is not None:
        project(pima.charge, seed, "charge")
    for layer, block in zip((*pima.responses, pima.integration), recipe.blocks[native.num_layers + 2:], strict=True):
        fn = block.fn
        pairs += copy_module(layer.layernorm, fn.op_layernorm)
        pairs += copy_module(layer.vec_layernorm, fn.op_vec_layernorm)
        project(layer.pole, fn, "pole")
        if layer.q_proj is not None:
            project(layer.q_proj, fn, "source")
    assert_coverage(native, recipe, pairs)
    return pairs


def _models(backend="auto", charges=False, switch_width=0.0):
    layers, params = recipe_pipeline(CONFIG / "recipe_visnet_pima.yaml")
    defaults = deepcopy(get_ff_core("visnet_pima")[2])
    core = next(layer for layer in defaults if layer["name"] == "Core")
    core["params"].update(
        num_heads=4, num_layers=3, ind_num_layers=2, pima_backend=backend, pima_charge_charge=charges,
        pima_switch_width=switch_width,
    )
    spec = params["recipe"]
    spec["multipoles"]["backend"] = backend
    if switch_width:
        spec["multipoles"]["switch_width"] = switch_width
    if charges:
        _charged(spec)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(74)
        native = build("visnet_pima", defaults, {k: v for k, v in params.items() if k != "recipe"}).double()
        variants = []
        for optimize in (False, True):
            recipe = build("recipe", layers, dict(params, optimize=optimize)).double()
            assert recipe.feature_spec == native.feature_spec
            variants.append((recipe, _map(native, recipe)))
    return native, variants


@pytest.fixture(scope="module")
def stack():
    return _models()


@pytest.mark.parametrize("case", ("mixed", "directed", "images", "isolated", "vectors"))
def test_dipoles(stack, case):
    check_parity(*stack, case)


def test_prepared_force_graph(stack):
    check_graph(stack[1])
    check_initial_vectors(*stack)


def test_charged_sparse_force_graph():
    _, variants = _models("sparse", charges=True)
    check_graph(variants)


@pytest.mark.parametrize("backend", ["dense", "sparse"])
@pytest.mark.parametrize("charges", [False, True])
@pytest.mark.parametrize("switch_width", [0., 12.])
def test_long_range_operator(backend, charges, switch_width, monkeypatch):
    from enerzyme.models.mp.nonlocal_ import pima

    native, variants = _models(backend, charges, switch_width)
    batch = batch_for("mixed")
    with torch.no_grad():
        batch["Ra"][0, 0] += 9
        batch["Ra"][1, 0] += 35
    batch["atom_vector_embedding"] = torch.randn(
        len(batch["Za"]), 3, 16, generator=torch.Generator().manual_seed(78), dtype=torch.double
    )
    expected = evaluate(native, batch, vectors=True)
    assert expected["Fa"][0].norm() > 0
    assert expected["Fa"][1].norm() == 0
    calls = []
    prepare = pima.prepare_multipoles

    def count(*args):
        calls.append(args[-2:])
        return prepare(*args)

    monkeypatch.setattr(pima, "prepare_multipoles", count)
    for model, pairs in variants:
        actual = evaluate(model, batch, vectors=True)
        torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)
        for p, q in pairs:
            torch.testing.assert_close(p.grad, q.grad, atol=1e-9, rtol=1e-9)
    assert calls == [(backend, switch_width)] * 2


def test_tied_responses():
    """Repeating a block must sum both parameter gradients through the same field."""
    layers, params = recipe_pipeline(CONFIG / "recipe_visnet_pima.yaml")
    untied = build("recipe", layers, params).double()
    spec = params["recipe"]
    del spec["blocks"]["response2"]
    spec["schedule"][-2] = "response1"
    tied = build("recipe", layers, params).double()
    assert tied.schedule[-3] == tied.schedule[-2]
    # Give the untied program identical weights at each use.
    untied.pre_sequence.load_state_dict(tied.pre_sequence.state_dict())
    untied.post_sequence.load_state_dict(tied.post_sequence.state_dict())
    for dst, src in zip(untied.schedule, tied.schedule, strict=True):
        untied.blocks[dst].load_state_dict(tied.blocks[src].state_dict())
    sample = batch_for("mixed")
    torch.testing.assert_close(evaluate(untied, sample), evaluate(tied, sample))
    first, second = (untied.blocks[k] for k in untied.schedule[-3:-1])
    for name, p in tied.blocks[tied.schedule[-3]].named_parameters():
        expected = first.get_parameter(name).grad + second.get_parameter(name).grad
        torch.testing.assert_close(p.grad, expected, atol=1e-9, rtol=1e-9)


def test_multipole_schema():
    jsonschema = pytest.importorskip("jsonschema")
    schema = json.loads((CONFIG / "recipes" / "recipe.schema.json").read_text())
    _, params = recipe_pipeline(CONFIG / "recipe_visnet_pima.yaml")
    spec = dict(params["recipe"], channels=16, num_rbf=8, cutoff=5.0)
    validator = jsonschema.Draft202012Validator(schema)
    validator.validate(spec)
    _charged(spec)
    validator.validate(spec)
    check_recipe(spec)
    spec["multipoles"]["charges"] = False
    with pytest.raises(ValueError, match="matching field_operator"):
        check_recipe(spec)
    spec["multipoles"]["backend"] = "invalid"
    with pytest.raises(ValueError, match="multipoles needs"):
        check_recipe(spec)
