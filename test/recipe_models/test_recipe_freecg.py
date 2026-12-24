"""FreeCG grouped 1o/2e coupling, learned angular score and channel shuffle."""

import json

import pytest
from ..helpers.recipe_polynomial import CONFIG, check_graph, check_initial_vectors, check_parity, check_terminal_vector, models

from enerzyme.models.mp.recipe import check_recipe
from enerzyme.diagnostics.harness import recipe_pipeline


def _models():
    return models("freecg", num_groups=4)


@pytest.fixture(scope="module")
def stack():
    return _models()


@pytest.mark.parametrize("case", ["mixed", "directed", "images", "isolated", "vectors"])
def test_native_parity(stack, case):
    native, variants = stack
    check_parity(native, variants, case)
    if case == "mixed":
        assert native.blocks[1].module.group_cg.tp_weight.grad.norm() > 0
        assert native.blocks[1].module.vec_edge_proj.weight.grad.norm() > 0
        assert native.blocks[-1].module.group_cg.tp_weight.grad is None
    if case == "vectors":
        assert native.blocks[-1].module.group_cg.tp_weight.grad.norm() > 0


def test_prepared_force_graph(stack):
    check_graph(stack[1])


def test_independent_vector_tail(stack):
    check_terminal_vector(*stack)
    assert stack[1][-1][0].blocks[-1].fn.op_group_cg.tp_weight.grad.norm() > 0


def test_initial_vectors(stack):
    batch, seed = check_initial_vectors(*stack)
    with pytest.raises(ValueError, match="atom_vector_embedding"):
        stack[1][-1][0](dict(batch, atom_vector_embedding=seed[..., :-1]))


def test_operator_types():
    _, params = recipe_pipeline(CONFIG / "recipe_freecg.yaml")
    spec = dict(params["recipe"], channels=16, num_rbf=8, cutoff=5.0)
    check_recipe(spec)
    jsonschema = pytest.importorskip("jsonschema")
    validator = jsonschema.Draft202012Validator(json.loads((CONFIG / "recipes/recipe.schema.json").read_text()))
    validator.validate(spec)
    seed = spec["embedding_inputs"]["atom_vector_embedding"]
    seed["irrep"] = "polynomial:3"
    assert not validator.is_valid(spec)
    with pytest.raises(ValueError, match="atom_vector_embedding"):
        check_recipe(spec)
    seed["irrep"] = "polynomial:2"
    ops = spec["blocks"]["layer1"]["ops"][0]["sequence"]
    cg = next(op for op in ops if op[1] == "group_sparse_cg")
    for count in (3, 0, True):
        cg[-1] = count
        with pytest.raises(ValueError, match="group count"):
            check_recipe(spec)
    assert not validator.is_valid(spec)
    cg[-1] = 4
    cg[2] = "x"
    with pytest.raises(ValueError, match="polynomial:2"):
        check_recipe(spec)
    cg[2] = "transported"
    roll = next(op for op in ops if op[1] == "roll_channels")
    roll[-1] = 1.5
    assert not validator.is_valid(spec)
    with pytest.raises(ValueError, match="integer shift"):
        check_recipe(spec)
