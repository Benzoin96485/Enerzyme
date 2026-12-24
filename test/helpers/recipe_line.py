"""Shared full-parameter checks for atom, bond and path state recipes."""

from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from .recipe_forces import fullgraph_forces
from enerzyme.models.ff import get_ff_core
from enerzyme.models.mp.fusion import compile_layers, explain_layers
from enerzyme.models.presets import default_params
from enerzyme.diagnostics.harness import build, forward, make_batch, random_molecules, recipe_pipeline

CONFIG = Path(__file__).resolve().parents[2] / "enerzyme" / "config"


def binding_pair(name, *, build_params=None, **options):
    params, layers = default_params(name)
    params.update(build_params or {})
    core = next(layer for layer in layers if layer["name"] == "Core").setdefault("params", {})
    core.update(options)
    rng = np.random.get_state()
    try:
        with torch.random.fork_rng(devices=[]):
            np.random.seed(82)
            torch.random.default_generator.manual_seed(82)
            native = build(name, layers, params).double()
            state = torch.get_rng_state()
            np.random.seed(82)
            torch.random.default_generator.manual_seed(82)
            bound = build(name, layers, dict(params, block_backend="recipe")).double()
            assert torch.equal(state, torch.get_rng_state())
    finally:
        np.random.set_state(rng)
    from enerzyme.diagnostics.audit.migration import graph_signature

    assert graph_signature(native) == graph_signature(bound) and native.feature_spec == bound.feature_spec
    assert list(native.state_dict()) == list(bound.state_dict())
    assert list(dict(native.named_parameters())) == list(dict(bound.named_parameters()))
    torch.testing.assert_close(native.state_dict(), bound.state_dict(), atol=0, rtol=0)
    assert explain_layers(native)["projections"] == explain_layers(bound)["projections"]
    native.load_state_dict(bound.state_dict(), strict=True)
    bound.load_state_dict(native.state_dict(), strict=True)
    return native, bound


def models(architecture, map_blocks, *, backtracking=None):
    layers, params = recipe_pipeline(CONFIG / f"recipe_{architecture}.yaml")
    _, native_params, native_layers = deepcopy(get_ff_core(architecture))
    if backtracking is not None:
        next(layer["params"] for layer in native_layers if layer["name"] == "Core")["backtracking"] = backtracking
        params["recipe"]["triplets"]["backtracking"] = backtracking
    rng = np.random.get_state()
    try:
        with torch.random.fork_rng(devices=[]):
            np.random.seed(37)
            torch.random.default_generator.manual_seed(43)
            native = build(architecture, native_layers, native_params).double()
            variants = []
            for optimize in (False, True):
                recipe = build("recipe", layers, dict(params, optimize=optimize)).double()
                pairs = _match(native, recipe, map_blocks)
                variants.append((recipe, pairs))
            variants[1][0].load_state_dict(variants[0][0].state_dict(), strict=True)
            return native, variants
    finally:
        np.random.set_state(rng)


@torch.no_grad()
def _match(native, recipe, map_blocks):
    pairs = []

    def copy(src, dst):
        if isinstance(src, torch.nn.Parameter):
            dst.copy_(src)
            pairs.append((src, dst))
        else:
            dst.load_state_dict(src.state_dict(), strict=True)
            pairs.extend((p, dst.get_parameter(name)) for name, p in src.named_parameters())

    copy(native.pre_sequence, recipe.pre_sequence)
    copy(native.post_sequence, recipe.post_sequence)
    map_blocks(native, recipe, copy)
    assert len(pairs) == len(set(native.parameters())) == len(set(recipe.parameters()))
    assert {p for p, _ in pairs} == set(native.parameters())
    assert {q for _, q in pairs} == set(recipe.parameters())
    return pairs


def evaluate(model, batch, *, compiled=False):
    model.zero_grad(set_to_none=True)
    out = fullgraph_forces(model, batch) if compiled else forward(model, batch, torch.float64, train=True)
    (out["E"].square().mean() + (out["Fa"] - batch["Ra"].cos()).square().mean()).backward()
    keys = ("rbf", "triplet_rbf", "atom_feature", "Ea", "E", "Fa")
    return {k: out[k].detach() for k in keys if k in out}


def check_values(native, variants, batch, *, compiled=False):
    expected = evaluate(native, batch)
    for recipe, pairs in variants:
        for enabled in ((True,) if compiled else (False, True)):
            compile_layers(recipe, enabled=enabled)
            actual = evaluate(recipe, batch, compiled=compiled)
            torch.testing.assert_close(actual, expected, atol=1.e-10, rtol=1.e-10)
            torch.testing.assert_close(
                [q.grad for _, q in pairs], [p.grad for p, _ in pairs], atol=1.e-9, rtol=1.e-9
            )
    return expected


def images():
    batch = make_batch(random_molecules(23, [2]))
    batch["idx_i"] = torch.tensor([0, 1, 0, 1])
    batch["idx_j"] = torch.tensor([1, 0, 1, 0])
    batch["Ra"] = torch.tensor([[0., 0., 0.], [1.2, 0.3, -0.2]], dtype=torch.float64)
    batch["offsets"] = torch.tensor([[0, 0, 0], [0, 0, 0], [0, 3, 0], [0, -3, 0]], dtype=torch.float64)
    return batch


def schema(architecture):
    jsonschema = pytest.importorskip("jsonschema")
    validator = jsonschema.Draft202012Validator(json.loads((CONFIG / "recipes" / "recipe.schema.json").read_text()))
    _, params = recipe_pipeline(CONFIG / f"recipe_{architecture}.yaml")
    spec = dict(params["recipe"], channels=params["dim_embedding"], num_rbf=params["num_rbf"], cutoff=params["cutoff_sr"])
    validator.validate(spec)
    return validator, spec
