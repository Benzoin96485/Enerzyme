"""EQNorm with independently editable scalar and tensor convolutions."""

import pytest

from enerzyme.models.mp.recipe import check_recipe
from ..helpers.recipe_balanced import check_graph, check_values, models, spec_for


def _match(native, recipe, copy):
    copy(native.embed.projection, recipe.blocks[0].fn.op_species)
    for src, dst in zip(native.blocks, recipe.blocks, strict=True):
        for prefix, conv in (("", src.module.tensor_conv), ("scalar_", src.module.scalar_conv)):

            def op(name):
                return getattr(dst.fn, "op_" + prefix + name)

            assert conv.linear_2.irreps_in == op("conv").irreps_in
            copy(conv.linear_1, op("mix"))
            copy(conv.fc, op("weights").net)
            copy(conv.linear_2, op("conv"))
            copy(conv.sc, op("skip"))
            copy(conv.ln, op("balanced"))


def _models():
    return models("eqnorm", _match)


@pytest.fixture(scope="module")
def stack():
    return _models()


@pytest.mark.parametrize("case", ("mixed", "directed", "images", "isolated"))
def test_eqnorm_recipe(stack, case):
    check_values(*stack, case)
    if case != "isolated":
        for block in stack[0].blocks:
            assert block.module.tensor_conv.linear_1.weight.grad.norm() > 0
            assert block.module.scalar_conv.linear_1.weight.grad.norm() > 0


def test_radial_weights_follow_inputs(stack):
    # Only the output blocks are sorted. The final 1o × 1o path still
    # consumes the last four radial weights despite writing a 0e block.
    for recipe, _ in stack[1]:
        paths = recipe.blocks[1].fn.op_messages.instructions
        assert [(p.i_in1, p.i_in2, p.i_out) for p in paths] == [(0, 0, 0), (0, 1, 2), (1, 0, 3), (1, 1, 1)]


def test_eqnorm_compiles(stack):
    check_graph(stack)


def _degree_and_window(spec, params):
    params.update(normalization="degree", message_envelope=True)
    # Reuse the p=6 cutoff computed by RangeSeparation alongside the radial input.
    spec["window_input"] = "cutoff_values_sr"
    spec["window_exponent"] = 6
    for block in spec["blocks"].values():
        block["ops"][0:0] = [
            ["ones", "ones", "rbf"],
            ["count", "sum_receiver", "ones"],
            ["safe", "clamp", "count", {"min": 1}],
            ["root", "sqrt", "safe"],
        ]
    # Both blocks use the same YAML anchors for the two message branches.
    tensor, scalar = spec["blocks"]["first"]["ops"][-3:-1]
    for prefix, branch in (("", tensor), ("scalar_", scalar)):
        ops = branch["sequence"]
        ix = next(i for i, op in enumerate(ops) if op[0] == prefix + "sum")
        ops[ix : ix + 2] = [
            [prefix + "weighted", "irreps_scale", prefix + "messages", "window"],
            [prefix + "sum", "sum_receiver", prefix + "weighted"],
            [prefix + "normalized", "normalize_moment", prefix + "sum", "root"],
        ]


def test_eqnorm_degree_and_window():
    stack = models("eqnorm", _match, modify=_degree_and_window)
    check_values(*stack, "directed")
    check_values(*stack, "isolated")
    check_graph(stack)


def test_packed_normalizer_must_be_invariant():
    spec = spec_for("eqnorm")
    _degree_and_window(spec, {})
    tensor = spec["blocks"]["first"]["ops"][-3]["sequence"]
    # A 32-column divisor could scale the three components of each 1o independently.
    update = next(op for op in tensor if op[0] == "normalized")
    tensor.insert(tensor.index(update), ["wide", "repeat_channels", "root", 32])
    update[-1] = "wide"
    with pytest.raises(ValueError, match="one normalizer per packed row"):
        check_recipe(spec)


def test_eqnorm_schema():
    spec = spec_for("eqnorm")
    tensor = spec["blocks"]["first"]["ops"][-3]["sequence"]
    next(op for op in tensor if op[0] == "messages")[-1]["order"] = "unsupported"
    with pytest.raises(ValueError, match="input or output order"):
        check_recipe(spec)
