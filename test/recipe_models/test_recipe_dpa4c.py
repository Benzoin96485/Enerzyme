"""End-to-end parity for a declarative Cartesian moment descriptor."""

import json
from copy import deepcopy
from pathlib import Path

import pytest
import torch

from enerzyme.models.dpa4c.geometry import invariant_width
from enerzyme.models.ff import get_ff_core
from enerzyme.models.mp.fusion import compile_layers
from enerzyme.models.mp.recipe import check_recipe
from enerzyme.diagnostics.harness import build, forward, make_batch, random_molecules, recipe_pipeline

RECIPE = Path(__file__).resolve().parents[2] / "enerzyme" / "config" / "recipe_dpa4c.yaml"


def _models(extended):
    """Also exercise asymmetric degree widths and mixing a learned radial bank."""
    _, native_params, native_layers = deepcopy(get_ff_core("dpa4c"))
    layers, params = recipe_pipeline(RECIPE)
    if extended:
        spec = params["recipe"]
        params["num_rbf"] = 10
        spec["state"]["descriptor"]["width"] = invariant_width(8, 3)
        radial = {"basis_type": "gaussian", "n_radial": 5, "radial_modes": 2}
        for stack in (layers, native_layers):
            next(layer for layer in stack if layer["name"] == "DPA4CRadial")["params"] = radial
        next(layer for layer in native_layers if layer["name"] == "Core")["params"]["lmax"] = 3
        ops = spec["blocks"]["moments"]["ops"]

        def edit(name, *lines):
            index = next(i for i, op in enumerate(ops) if op[0] == name)
            ops[index:index + 1] = lines

        edit("logits", ["logits", "linear_no_bias", "hidden", {"width": "4C", "init": "torch"}])
        edit(["delta", "offset"], [["delta", "offset", "mix"], "split_widths", "bounded", ["C", "C", "2C"]])
        edit(
            "scaled",
            [["shared", "modes"], "split_widths", "rbf", ["C", 2]],
            ["scaled", "mul", "gain", "shared"],
        )
        edit(
            "amplitude",
            ["base", "add", "scaled", "shift"],
            ["adjust", "mix_modes", "mix", "modes"],
            ["amplitude", "add", "base", "adjust"],
        )
        edit(
            ["y1", "y2"],
            [["y1", "y2", "y3"], "cartesian_harmonics", "bond_vector", {"lmax": 3, "epsilon": 1e-7}],
            [["first", "rest"], "split_widths", "angular", [1, 3]],
            ["msg3", "mul", "first", "y3"],
            ["sum3", "sum_receiver", "msg3"],
            ["probe3", "normalize_moment", "sum3", "massL"],
        )
        edit(
            "grams",
            ["gram3", "channel_gram", "probe3"],
            ["gram12", "concat", "gram1", "gram2"],
            ["grams", "concat", "gram12", "gram3"],
        )
        edit(
            "cubics",
            ["cubic123", "gaunt_bispectrum", "probe1", "probe2", "probe3"],
            ["cubic233", "gaunt_bispectrum", "probe2", "probe3", "probe3"],
            ["cubic1", "concat", "cubic112", "cubic123"],
            ["cubic2", "concat", "cubic222", "cubic233"],
            ["cubics", "concat", "cubic1", "cubic2"],
        )
    native = build("dpa4c", native_layers, native_params).double()
    recipes = [build("recipe", layers, dict(params, optimize=enabled)).double() for enabled in (False, True)]
    return native, recipes


def _map_parameters(native, recipe):
    block, fn = native.blocks[0], recipe.blocks[0].fn
    pairs = []

    def copy(source, target):
        target.load_state_dict(source.state_dict(), strict=True)
        pairs.extend((p, target.get_parameter(name)) for name, p in source.named_parameters())

    copy(native.pre_sequence, recipe.pre_sequence)
    copy(native.post_sequence, recipe.post_sequence)
    copy(block.pair_film.in_proj, fn.op_pre)
    copy(block.pair_film.out_proj, fn.op_logits)
    copy(block.readout.alignment[0], fn.op_mix1)
    copy(block.readout.alignment[1], fn.op_mix2)
    copy(block.readout.probes[0], fn.op_probe1)
    copy(block.readout.probes[1], fn.op_probe2)
    copy(native.head, fn.op_calibrated)
    assert {p for p, _ in pairs} == set(native.parameters())
    assert {q for _, q in pairs} == set(recipe.parameters())
    return pairs


def _evaluate(model, batch):
    model.zero_grad(set_to_none=True)
    out = forward(model, batch, torch.double, train=True)
    (out["E"].square().mean() + (out["Fa"] - batch["Ra"].detach().cos()).square().mean()).backward()
    return {k: out[k].detach() for k in ("rbf", "edge_envelope_weight", "atom_feature", "Ea", "E", "Fa")}


@pytest.mark.parametrize("extended", [False, True])
def test_descriptor_recipe_energy_forces_and_training_gradients(extended):
    torch.manual_seed(82)
    native, recipes = _models(extended)
    sample = make_batch(random_molecules(81, [5, 2, 1]))
    keep = sample["idx_i"] < sample["idx_j"]
    for name in ("idx_i", "idx_j"):
        sample[name] = sample[name][keep]
    calibration = _evaluate(native, sample)["atom_feature"]
    native.fit_output_calibration(calibration)
    pairs = [_map_parameters(native, recipe) for recipe in recipes]
    recipes[1].load_state_dict(recipes[0].state_dict(), strict=True)
    calibrator = recipes[1].blocks[0].fn.op_calibrated
    calibrator.reset_output_calibration()
    torch.testing.assert_close(_evaluate(recipes[1], sample)["atom_feature"], calibration)
    calibrator.fit_output_calibration(calibration)
    torch.testing.assert_close(calibrator.state_dict(), native.head.state_dict())
    for batch in (sample, make_batch(random_molecules(82, [1]))):
        reference = _evaluate(native, batch)
        if not reference["rbf"].numel():
            assert not reference["Fa"].count_nonzero()
            assert all(p.grad is None for p in native.radial.parameters())
            assert all(p.grad is None for p in native.pair_film.parameters())
        else:
            assert reference["Fa"].norm() > 0
        for recipe, matched in zip(recipes, pairs, strict=True):
            for enabled in (False, True):
                compile_layers(recipe, enabled=enabled)
                actual = _evaluate(recipe, batch)
                torch.testing.assert_close(actual, reference, atol=1e-9, rtol=1e-9)
                for p, q in matched:
                    assert (p.grad is None) == (q.grad is None)
                    if p.grad is not None:
                        torch.testing.assert_close(q.grad, p.grad, atol=1e-9, rtol=1e-9)


@torch._dynamo.config.patch(capture_dynamic_output_shape_ops=True)
def test_descriptor_with_symbolic_edge_count_compiles():
    """The hard radius selection in RangeSeparation produces a symbolic edge count."""
    native, recipes = _models(False)
    batch = make_batch(random_molecules(14, [5, 2]))
    for model in (native, recipes[1]):
        expected = _evaluate(model, batch)
        gradients = [p.grad for p in model.parameters()]
        compiled = torch.compile(model, backend="eager", fullgraph=True)
        actual = _evaluate(compiled, batch)
        torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)
        torch.testing.assert_close([p.grad for p in model.parameters()], gradients, atol=1e-10, rtol=1e-10)


def test_ordinary_compilation_preserves_unused_weights_after_cutoff():
    """Keep the optimizer participation mask when all candidate edges disappear."""
    native, recipes = _models(False)
    batch = make_batch(random_molecules(23, [2]))
    assert batch["idx_i"].numel() == 2
    for model in (native, recipes[1]):
        compiled = torch.compile(model, backend="eager")
        for separation in (1.2, 8.0):
            batch["Ra"] = batch["Ra"].new_tensor([[0., 0., 0.], [separation, 0., 0.]])
            expected = _evaluate(model, batch)
            grads = [p.grad for p in model.parameters()]
            assert len(expected["rbf"]) == (2 if separation < 6.0 else 0)
            torch.testing.assert_close(_evaluate(compiled, batch), expected, atol=1e-10, rtol=1e-10)
            torch.testing.assert_close([p.grad for p in model.parameters()], grads, atol=1e-10, rtol=1e-10)


def test_cartesian_descriptor_schema():
    jsonschema = pytest.importorskip("jsonschema")
    schema = json.loads((RECIPE.parent / "recipes" / "recipe.schema.json").read_text())
    validator = jsonschema.Draft202012Validator(schema)
    _, params = recipe_pipeline(RECIPE)
    spec = dict(params["recipe"], channels=8, num_rbf=8, cutoff=6.0)
    validator.validate(spec)
    ops = spec["blocks"]["moments"]["ops"]
    next(op for op in ops if op[1] == "cartesian_harmonics")[-1]["epsilon"] = 0
    assert not validator.is_valid(spec)


@pytest.mark.parametrize(
    "name,operand,expected",
    [
        ("masses", 0, "positive offset"),
        ("moment2", "masses", "one normalizer"),
        ("probe2", 5, "rank exceeds"),
        ("cubic222", "probe1", "ordered, even"),
        ("calibrated", 69, "two masses"),
        ("gram2", "x", "Cartesian harmonic"),
        (["y1", "y2"], {"lmax": 2, "epsilon": 0}, "positive epsilon"),
        (["cubic112", "quartic"], "probe1", "degrees one and two"),
    ],
)
def test_invalid_descriptor_program(name, operand, expected):
    _, params = recipe_pipeline(RECIPE)
    spec = dict(params["recipe"], channels=8, num_rbf=8, cutoff=6.0)
    ops = spec["blocks"]["moments"]["ops"]
    next(line for line in ops if line[0] == name)[-1] = operand
    with pytest.raises(ValueError, match=expected):
        check_recipe(spec)
