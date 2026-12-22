"""Native weight maps and derivative checks for separable irreps convolutions."""

from copy import deepcopy
import json
from pathlib import Path

import pytest
import torch

from enerzyme.models.ff import get_ff_core
from enerzyme.models.mp.fusion import compile_layers
from enerzyme.models.mp.recipe import check_recipe
from .recipe_forces import fullgraph_forces
from enerzyme.diagnostics.harness import build, forward, make_batch, random_molecules, recipe_pipeline

CONFIG = Path(__file__).resolve().parents[2] / "enerzyme" / "config"


def models(name, match, *, modify=None):
    layers, params = recipe_pipeline(CONFIG / f"recipe_{name}.yaml")
    _, defaults, native_layers = deepcopy(get_ff_core(name))
    if modify is not None:
        modify(params["recipe"], next(layer["params"] for layer in native_layers if layer["name"] == "Core"))
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(24)
        native = build(name, native_layers, defaults).double()
        variants = []
        for optimize in (False, True):
            recipe = build("recipe", layers, dict(params, optimize=optimize)).double()
            assert recipe.feature_spec == native.feature_spec
            assert not recipe._scripted_force_kernels
            pairs = []

            def copy(source, target):
                target.load_state_dict(source.state_dict(), strict=True)
                pairs.extend((p, target.get_parameter(k)) for k, p in source.named_parameters())

            copy(native.pre_sequence, recipe.pre_sequence)
            copy(native.post_sequence, recipe.post_sequence)
            match(native, recipe, copy)
            assert {p for p, _ in pairs} == set(native.parameters())
            assert {q for _, q in pairs} == set(recipe.parameters())
            assert len(pairs) == len(list(native.parameters())) == len(list(recipe.parameters()))
            variants.append((recipe, pairs))
        variants[1][0].load_state_dict(variants[0][0].state_dict(), strict=True)
    return native, variants


def batch_for(case):
    batch = make_batch(random_molecules(107, [1] if case == "isolated" else [5, 4, 1], density=0.12))
    if case == "directed":
        selected = batch["idx_i"] < batch["idx_j"]
        for key in ("idx_i", "idx_j"):
            batch[key] = batch[key][selected]
    if case == "images":
        offsets = torch.zeros(len(batch["idx_i"]), 3, dtype=torch.double)
        offsets[0, 0] = 1.0
        batch["offsets"] = offsets
    return batch


def _evaluate(model, batch, compiled):
    model.zero_grad(set_to_none=True)
    out = fullgraph_forces(model, batch) if compiled else forward(model, batch, torch.double, train=True)
    (out["E"].square().mean() + (out["Fa"] - batch["Ra"].cos()).square().mean()).backward()
    return {k: out[k].detach() for k in ("atom_embedding", "rbf", "atom_feature", "Ea", "E", "Fa")}


def check_values(native, variants, case, *, compiled=False):
    batch = batch_for(case)
    expected = _evaluate(native, batch, False)
    if case == "isolated":
        assert not expected["rbf"].numel() and not expected["Fa"].count_nonzero()
    else:
        assert expected["Fa"].norm() > 0
    for recipe, pairs in variants:
        actual = _evaluate(compile_layers(recipe), batch, compiled)
        torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)
        for p, q in pairs:
            torch.testing.assert_close(p.grad, q.grad, atol=1e-9, rtol=1e-9)


def check_graph(stack):
    try:
        torch.compiler.reset()
        check_values(stack[0], stack[1][-1:], "mixed", compiled=True)
    finally:
        torch.compiler.reset()


def spec_for(name):
    _, params = recipe_pipeline(CONFIG / f"recipe_{name}.yaml")
    spec = dict(
        params["recipe"], channels=params["dim_embedding"], cutoff=params["cutoff_sr"], num_rbf=params["num_rbf"]
    )
    schema = json.loads((CONFIG / "recipes" / "recipe.schema.json").read_text())
    pytest.importorskip("jsonschema").Draft202012Validator(schema).validate(spec)
    check_recipe(spec)
    return spec
