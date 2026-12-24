"""Sparse multi-head values and degree-resolved vector attention."""

import json

import pytest
import torch

from enerzyme.models.mp.fusion import compile_layers, explain_layers
from enerzyme.models.mp.recipe import check_recipe
from enerzyme.diagnostics.harness import recipe_pipeline
from ..helpers.recipe_polynomial import (
    CONFIG, batch_for, check_graph, check_initial_vectors, check_parity, check_terminal_vector, evaluate, models,
)


@pytest.fixture(scope="module", params=("et", "visnet"))
def paired(request):
    return models(request.param)


@pytest.mark.parametrize("case", ("mixed", "directed", "images", "isolated", "vectors"))
def test_vector_attention(paired, case):
    check_parity(*paired, case)


def test_prepared_forces(paired):
    check_graph(paired[1])


def test_initial_vectors(paired):
    check_initial_vectors(*paired)


def test_vector_gradient_participation():
    check_terminal_vector(*models("visnet"))


def test_native_projections(paired, monkeypatch):
    from enerzyme.models.mp.message import vector

    native, variants = paired
    expected = 7 if native.architecture == "et" else 2
    batch = batch_for("images")
    for model in (native, variants[-1][0]):
        assert [len(group) for group in explain_layers(model)["projections"]] == [expected]
        assert model.pre_sequence[1].include_self
    monkeypatch.setattr(vector, "insert_missing_self_pairs", lambda *a, **kw: pytest.fail("late self pairs"))
    for sample in (batch, batch_for("isolated")):
        values = evaluate(compile_layers(native, enabled=False), sample)
        grads = [p.grad for p in native.parameters()]
        result = evaluate(compile_layers(native), sample)
        torch.testing.assert_close(values, result, atol=1e-10, rtol=1e-10)
        torch.testing.assert_close(grads, [p.grad for p in native.parameters()], atol=1e-9, rtol=1e-9)


@pytest.mark.parametrize("name", ("et", "visnet"))
def test_short_range_self_pairs_follow_embedding(name):
    native, _ = models(name)
    sample = batch_for("images")
    original = len(sample["idx_i"])
    nodes = len(sample["Za"])
    for enabled in (False, True, False):
        native.embed.include_self = enabled
        data = native.pre_sequence(dict(sample))
        # The input already has one true self pair and one nonzero self image.
        kept = int((data["Dij_lr"] < native.pre_sequence[1].cutoff_sr).sum())
        assert len(data["rbf"]) == kept + (nodes - 1 if enabled else 0)
        assert len(data["idx_i"]) == len(data["idx_j"]) == original
        assert len(data["rbf"]) == len(data["idx_i_sr"]) == len(data["cutoff_values_sr"])


@pytest.mark.parametrize("name", ("et", "visnet"))
def test_attention_schema(name):
    jsonschema = pytest.importorskip("jsonschema")
    schema = json.loads((CONFIG / "recipes" / "recipe.schema.json").read_text())
    _, params = recipe_pipeline(CONFIG / f"recipe_{name}.yaml")
    spec = dict(params["recipe"], channels=16, num_rbf=8, cutoff=5.0)
    jsonschema.Draft202012Validator(schema).validate(spec)
    if name == "et":
        attention = spec["blocks"]["layer1"]["ops"][0]["sequence"]
        next(line for line in attention if line[1] == "head_split")[-1] = 3
        with pytest.raises(ValueError, match="head_split"):
            check_recipe(spec)
    else:
        spec["output_features"]["atom_l2_feature"] = "angular"
        with pytest.raises(ValueError, match="atom_vector_feature"):
            check_recipe(spec)
