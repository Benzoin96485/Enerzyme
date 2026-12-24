"""QuinNet body-order terms, including the three sender reductions."""

import json

import pytest
from ..helpers.recipe_polynomial import CONFIG, check_graph, check_initial_vectors, check_parity, check_terminal_vector, models

from enerzyme.models.mp.recipe import check_recipe
from enerzyme.diagnostics.harness import recipe_pipeline


def _models():
    return models("quinnet")


@pytest.fixture(scope="module")
def stack():
    return _models()


@pytest.mark.parametrize("case", ["mixed", "directed", "images", "isolated", "vectors"])
def test_native_parity(stack, case):
    native, variants = stack
    check_parity(native, variants, case)
    if case == "mixed":
        assert native.blocks[-1].module.ratio.grad.count_nonzero() == 6


def test_prepared_force_graph(stack):
    check_graph(stack[1])


def test_independent_vector_tail(stack):
    check_terminal_vector(*stack)


def test_initial_vectors(stack):
    batch, seed = check_initial_vectors(*stack)
    with pytest.raises(ValueError, match="atom_vector_embedding"):
        stack[1][-1][0](dict(batch, atom_vector_embedding=seed[:, :3]))


def test_operator_types():
    _, params = recipe_pipeline(CONFIG / "recipe_quinnet.yaml")
    spec = dict(params["recipe"], channels=16, num_rbf=8, cutoff=5.0)
    check_recipe(spec)
    jsonschema = pytest.importorskip("jsonschema")
    validator = jsonschema.Draft202012Validator(json.loads((CONFIG / "recipes/recipe.schema.json").read_text()))
    validator.validate(spec)
    seed = spec["embedding_inputs"]["atom_vector_embedding"]
    seed["irrep"] = "1o"
    with pytest.raises(ValueError, match="return angular"):
        check_recipe(spec)
    seed["irrep"] = "polynomial:2"
    ops = spec["blocks"]["layer1"]["ops"][1]["sequence"]
    mixed = next(op for op in ops if op[1] == "learned_sum")
    mixed[2] = "angular"
    with pytest.raises(ValueError, match="matching scalar"):
        check_recipe(spec)
    mixed[2] = "inner"
    reject = next(op for op in ops if op[1] == "vector_rejection")
    original, reject[-1] = reject[-1], "axis"
    with pytest.raises(ValueError, match="matching vectors"):
        check_recipe(spec)
    reject[-1] = original
    del mixed[3:]
    assert not validator.is_valid(spec)
    with pytest.raises(ValueError, match="at least two"):
        check_recipe(spec)
