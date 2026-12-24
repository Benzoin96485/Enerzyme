"""Nequix with an independent zero-filled residual and unmerged output paths."""

import pytest

from enerzyme.models.mp.recipe import check_recipe
from enerzyme.models.mp.recipe.ir import Port
from enerzyme.models.mp.recipe.irreps import infer
from ..helpers.recipe_balanced import check_graph, check_values, models, spec_for


def _match(native, recipe, copy):
    for src, dst in zip(native.blocks, recipe.blocks, strict=True):
        conv, fn = src.module, dst.fn
        assert conv.linear_2.irreps_in == fn.op_conv.irreps_in
        copy(conv.linear_1, fn.op_mix)
        copy(conv.radial_mlp, fn.op_weights)
        copy(conv.linear_2, fn.op_conv)
        copy(conv.skip, fn.op_skip)
        copy(conv.layer_norm, fn.op_balanced)


def _models():
    return models("nequix", _match)


@pytest.fixture(scope="module")
def stack():
    return _models()


@pytest.mark.parametrize("case", ("mixed", "directed", "images", "isolated"))
def test_nequix_recipe(stack, case):
    check_values(*stack, case)
    if case != "isolated":
        assert stack[0].blocks[1].module.radial_mlp.layers[-1].weights.grad.norm() > 0


def test_nequix_compiles(stack):
    check_graph(stack)


def test_nequix_insert_tensor_layer():
    def insert_layer(spec, params):
        params["num_layers"] = 3
        # Combine the hidden input of the last block with the tensor outputs
        # of the first. The 11 unmerged paths have 3×8 + 8×4 radial weights.
        first, last = (spec["blocks"][k] for k in ("first", "second"))
        ops = [op for op in last["ops"] if op[0] in ("sh", "vectors", "features", "mix", "source")]
        ops.append(["weights", "radial_mlp", "rbf", {"widths": [32, 32, 56], "init_scale": 4.0}])
        ops.extend(first["ops"][4:])
        skip = next(i for i, op in enumerate(ops) if op[0] == "skip")
        ops[skip] = ["skip", "irreps_linear", "features", "16x0e + 4x1o + 4x2e"]
        spec["blocks"]["middle"] = {"ops": ops, "returns": first["returns"]}
        spec["schedule"].insert(1, "middle")

    stack = models("nequix", _match, modify=insert_layer)
    for recipe, _ in stack[1]:
        paths = recipe.blocks[1].fn.op_messages.instructions
        assert [p.i_out for p in paths] == list(range(11))
    check_values(*stack, "directed")


def test_nequix_schema():
    spec = spec_for("nequix")
    _, programs = check_recipe(spec)
    assert programs["second"].ports["sum"].irrep == "irreps:8x0e+4x0e+4x0e"
    ops = spec["blocks"]["first"]["ops"]
    next(op for op in ops if op[0] == "weights")[-1]["init_scale"] = 0
    with pytest.raises(ValueError, match="init_scale"):
        check_recipe(spec)


@pytest.mark.parametrize("balance", ["block", "channel"])
def test_centered_norm_rejects_odd_scalar_shift(balance):
    values = Port("node", "irreps:2x0o+3x1o", 11)
    with pytest.raises(ValueError, match="cannot shift odd scalars"):
        infer("irreps_rms_norm", [values], {"balance": balance, "centering": True}, 1)


def test_nequix_requires_explicit_zero_fill():
    spec = spec_for("nequix")
    next(op for op in spec["blocks"]["first"]["ops"] if op[0] == "skip")[-1]["allow_missing"] = False
    with pytest.raises(ValueError, match="cannot introduce a new type"):
        check_recipe(spec)
