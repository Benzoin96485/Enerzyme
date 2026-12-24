"""Natural-parity EquFlash with explicit skip maps, gates and radial networks."""

from contextlib import ExitStack
from copy import deepcopy
import json
from pathlib import Path

import pytest
import torch

from enerzyme.models.ff import get_ff_core
from enerzyme.models.mp.fusion import compile_layers
from enerzyme.models.mp.recipe import check_recipe
from ..helpers.recipe_forces import fullgraph_forces
from enerzyme.diagnostics.harness import build, forward, make_batch, random_molecules, recipe_pipeline

CONFIG = Path(__file__).resolve().parents[2] / "enerzyme" / "config" / "recipe_equflash.yaml"


def _match(native, recipe):
    pairs = []

    def copy(source, target):
        target.load_state_dict(source.state_dict(), strict=True)
        pairs.extend((p, target.get_parameter(name)) for name, p in source.named_parameters())

    copy(native.pre_sequence, recipe.pre_sequence)
    copy(native.post_sequence, recipe.post_sequence)
    for src, dst in zip(native.blocks, recipe.blocks, strict=True):
        layer, fn = src.module, dst.fn
        copy(layer.skip, fn.op_skip)
        copy(layer.pre_linear, fn.op_pre)
        copy(layer.conv.weight_nn, fn.op_weights.net)
        assert layer.conv.tp.instructions == fn.op_message.instructions
        copy(layer.conv.tp, fn.op_message)
        copy(layer.post_linear, fn.op_post)
        copy(layer.gate, fn.op_scalar)
        if layer.feed_forward is not None:
            copy(layer.feed_forward.linear_1, fn.op_ff_mid)
            copy(layer.feed_forward.gate, fn.op_ff_act)
            copy(layer.feed_forward.linear_2, fn.op_ff_update)
        assert layer.conv.denominator.requires_grad == fn.op_normalized.denominator.requires_grad
        assert torch.equal(layer.conv.denominator, fn.op_normalized.denominator)
        pairs.append((layer.conv.denominator, fn.op_normalized.denominator))
    assert {p for p, _ in pairs} == set(native.parameters())
    assert {q for _, q in pairs} == set(recipe.parameters())
    return pairs


def _feed_forward(blocks):
    """Append an independent gated residual to each output, including degree zero."""
    for name in ("first", "middle"):
        hidden = "Cx0e + Cx1o + Cx2e"
        blocks[name]["ops"].extend([
            ["ff_higher", "irreps_pack", "vector", "tensor"],
            ["ff_input", "irreps_pack", "scalar", "ff_higher"],
            ["ff_mid", "irreps_linear", "ff_input", "3Cx0e + Cx1o + Cx2e"],
            [["ff_act", "ff_vec", "ff_tensor"], "irreps_gate", "ff_mid", hidden],
            ["ff_angular", "irreps_pack", "ff_vec", "ff_tensor"],
            ["ff_features", "irreps_pack", "ff_act", "ff_angular"],
            ["ff_update", "irreps_linear", "ff_features", hidden],
            ["ff_result", "add", "ff_input", "ff_update"],
            [["s_out", "v_out", "t_out"], "irreps_unpack", "ff_result"],
        ])
        blocks[name]["returns"] = dict(x="s_out", polar="v_out", quad="t_out")
    blocks["final"]["ops"].extend([
        ["ff_mid", "irreps_linear", "scalar", "Cx0e"],
        ["ff_act", "irreps_gate", "ff_mid", "Cx0e"],
        ["ff_update", "irreps_linear", "ff_act", "Cx0e"],
        ["ff_scalar", "irreps_unpack", "ff_update"],
        ["ff_result", "add", "scalar", "ff_scalar"],
    ])
    blocks["final"]["returns"]["x"] = "ff_result"


def _models(trainable=False, feed_forward=False):
    layers, params = recipe_pipeline(CONFIG)
    native_layers = deepcopy(get_ff_core("equflash")[2])
    core = next(layer["params"] for layer in native_layers if layer["name"] == "Core")
    core.update(num_layers=3, lmax=2, radial_hidden=[32, 32])
    if feed_forward:
        core.update(feed_forward=True, use_bias=True)
        _feed_forward(params["recipe"]["blocks"])
    if trainable:
        core.update(train_denominator=True, conv_denominator=2.5)
    if feed_forward or trainable:
        for block in params["recipe"]["blocks"].values():
            for item in block["ops"]:
                for op in item["sequence"] if isinstance(item, dict) else [item]:
                    if feed_forward and op[1] == "irreps_linear":
                        if isinstance(op[-1], str):
                            op[-1] = {"out": op[-1]}
                        op[-1]["bias"] = True
                    if trainable and op[1] == "divide":
                        op[-1].update(trainable=True, value=2.5)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(24)
        native = build("equflash", native_layers, {k: v for k, v in params.items() if k != "recipe"}).double()
        variants = []
        for optimize in (False, True):
            recipe = build("recipe", layers, dict(params, optimize=optimize)).double()
            assert recipe.feature_spec == native.feature_spec
            variants.append((recipe, _match(native, recipe)))
        variants[1][0].load_state_dict(variants[0][0].state_dict(), strict=True)
    return native, variants


def _batch(case):
    batch = make_batch(random_molecules(107, [1] if case == "isolated" else [5, 4, 1]))
    if case == "directed":
        keep = batch["idx_i"] < batch["idx_j"]
        for key in ("idx_i", "idx_j"):
            batch[key] = batch[key][keep]
    if case == "window":
        with torch.no_grad():
            batch["Ra"][1] = batch["Ra"][0] + torch.tensor([5.75, 0, 0])
    return batch


def _evaluate(model, batch, compiled=False):
    model.zero_grad(set_to_none=True)
    out = fullgraph_forces(model, batch) if compiled else forward(model, batch, torch.double, train=True)
    (out["E"].square().mean() + (out["Fa"] - batch["Ra"].cos()).square().mean()).backward()
    return {k: out[k].detach() for k in ("rbf", "atom_feature", "Ea", "E", "Fa")}


@pytest.fixture(scope="module", params=[False, True])
def stack(request):
    return _models(trainable=request.param)


@pytest.mark.parametrize("case", ["mixed", "directed", "window", "isolated"])
def test_equflash(stack, case):
    native, variants = stack
    batch = _batch(case)
    expected = _evaluate(native, batch)
    for block in native.blocks:
        denom = block.module.conv.denominator
        assert (denom.grad is not None) == (case != "isolated" and denom.requires_grad)
    for recipe, pairs in variants:
        for enabled in (False, True):
            actual = _evaluate(compile_layers(recipe, enabled=enabled), batch)
            torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)
            for p, q in pairs:
                torch.testing.assert_close(q.grad, p.grad, atol=1e-10, rtol=1e-10)


def test_gate_outputs(stack):
    native, variants = stack
    batch = _batch("mixed")

    def capture(model):
        fields = []
        with ExitStack() as hooks:
            for block in model.blocks:
                gate = block.module.gate if model is native else block.fn.op_scalar
                hooks.enter_context(gate.register_forward_hook(lambda m, args, out: fields.append(out.detach())))
            forward(model, batch, torch.double)
        assert [t.shape[-1] for t in fields] == [144, 144, 16]
        return fields

    torch.testing.assert_close(capture(variants[-1][0]), capture(native), atol=1e-10, rtol=1e-10)


def test_optional_feed_forward():
    native, variants = _models(feed_forward=True)
    batch = _batch("mixed")
    expected = _evaluate(native, batch)
    for recipe, pairs in variants:
        torch.testing.assert_close(_evaluate(recipe, batch), expected, atol=1e-9, rtol=1e-9)
        for p, q in pairs:
            torch.testing.assert_close(q.grad, p.grad, atol=1e-9, rtol=1e-9)


def test_equflash_compiles():
    native, variants = _models(trainable=True)
    model, pairs = variants[-1]
    batch = _batch("mixed")
    assert native._joint_cpu_force_inference and model._joint_cpu_force_inference
    try:
        torch.compiler.reset()
        expected = _evaluate(native, batch)
        torch.testing.assert_close(_evaluate(model, batch, compiled=True), expected, atol=1e-9, rtol=1e-9)
        for p, q in pairs:
            torch.testing.assert_close(q.grad, p.grad, atol=1e-9, rtol=1e-9)
    finally:
        torch.compiler.reset()


def test_scripted_inference_keeps_layer_compilation():
    layers, params = recipe_pipeline(CONFIG)
    model = build("recipe", layers, dict(params, e3nn_codegen="default"))
    assert getattr(model, "_joint_cpu_force_inference", False) == (not model._scripted_force_kernels)


def test_equflash_schema():
    jsonschema = pytest.importorskip("jsonschema")
    schema = json.loads((CONFIG.parent / "recipes" / "recipe.schema.json").read_text())
    _, params = recipe_pipeline(CONFIG)
    spec = dict(params["recipe"], channels=16, num_rbf=8, cutoff=6.)
    validator = jsonschema.Draft202012Validator(schema)
    validator.validate(spec)
    check_recipe(spec)
    denominator = spec["blocks"]["final"]["ops"][-4][-1]
    for key, bad in (("value", 0), ("trainable", 1), ("skip_empty", "true")):
        good = denominator[key]
        denominator[key] = bad
        with pytest.raises(ValueError, match="divide requires"):
            check_recipe(spec)
        assert not validator.is_valid(spec)
        denominator[key] = good
