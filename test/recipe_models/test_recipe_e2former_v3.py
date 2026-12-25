"""Compact atom banks with independent, editable query and source maps."""

import json
from pathlib import Path

import pytest
import torch
from ..helpers.recipe_forces import fullgraph_forces

from enerzyme.models.mp.fusion import compile_layers
from enerzyme.models.mp.recipe import check_recipe, load_recipe
from enerzyme.diagnostics.harness import build, forward, make_batch, random_molecules

CONFIG = Path(__file__).resolve().parents[2] / "enerzyme" / "config"
NAMES = ("e2former_v3", "e2former_v3_flash")


def _config(name):
    return load_recipe(CONFIG / f"recipe_{name}.yaml")["Modelhub"]["internal_FFs"]["FF01"]


def _spec(name):
    p = _config(name)["build_params"]
    return dict(p["recipe"], channels=p["dim_embedding"], num_rbf=p["num_rbf"], cutoff=p["cutoff_sr"])


@torch.no_grad()
def _match(native, recipe):
    pairs = []

    def copy(src, dst):
        state = src.state_dict()
        dst.load_state_dict({k: state[k].reshape_as(v) for k, v in dst.state_dict().items()}, strict=True)
        pairs.extend((src.get_parameter(k), p) for k, p in dst.named_parameters())

    copy(native.pre_sequence, recipe.pre_sequence)
    copy(native.post_sequence, recipe.post_sequence)
    for index, seed in enumerate((native.embed.high, native.embed.low)):
        for degree, radial in enumerate(seed.radial):
            copy(radial, getattr(recipe.blocks[index].fn, f"op_p{degree}"))
    for block, target in zip(native.blocks, recipe.blocks[2:], strict=True):
        assert target.route == block.role
        fn = target.fn
        attention = block.attention
        if attention.flash:
            copy(block.cross, fn.op_lift)
        else:
            copy(attention.dot, fn.op_directional)
            copy(attention.direction, fn.op_direction_gate)
        copy(block.norm, fn.op_target if block.role == "H2A" else fn.op_normalized)
        for name in ("query", "key"):
            proj = getattr(attention, name)
            for src, suffix in zip((proj, *proj.final_linear[:2]), "01n", strict=True):
                copy(src, getattr(fn, f"op_{name[0]}{suffix}"))
            copy(proj.final_linear[3], getattr(fn, f"op_{name}"))
        copy(attention.value, fn.op_value)
        copy(attention.radial, fn.op_radial)
        copy(attention.out, fn.op_out)
        copy(block.ffn_norm, fn.op_pre)
        ffn = block.ffn
        copy(ffn.scalar_mlp[0], fn.op_scalar_map)
        copy(ffn.so3_linear_1, fn.op_up)
        copy(ffn.so3_linear_2, fn.op_down)
        for idx, layer in enumerate(ffn.grid_mlp[::3]):
            copy(layer, getattr(fn, f"op_g{idx}"))
    assert {p for p, _ in pairs} == set(native.parameters())
    assert {p for _, p in pairs} == set(recipe.parameters())
    return pairs


@pytest.fixture(scope="module", params=NAMES)
def models(request):
    return _models(request.param)


def _models(name):
    ff = _config(name)
    params = ff["build_params"]
    native_params = {k: v for k, v in params.items() if k != "recipe"}
    native_params.update(
        channels=16,
        light_channels=8,
        num_attn_heads=4,
        light_attn_heads=2,
        attn_scalar_head=4,
        light_attn_scalar_head=4,
        radial_hidden=12,
        num_cycles=1,
        grid_resolution=8,
    )
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(101)
        native = build(name, build_params=native_params).double()
        variants = []
        for optimize in (False, True):
            model = build("recipe", ff["layers"], dict(params, optimize=optimize)).double()
            assert model.role_widths == native.role_widths
            assert model.feature_spec == native.feature_spec
            assert model.feature_spec.num_taps == 1 and model.feature_spec.scalar_width == 16
            assert model.head.output_fields == native.head.output_fields
            assert not model.head.needs_taps
            assert ("hoh_o_mask" in model.requires.fields) == name.endswith("_flash")
            changes = model.recipe_plan["blocks"]["to_high"]["rewrites"]
            for rule in ("sparse_head_dot", "sparse_weighted_sum"):
                assert (rule in str(changes)) == optimize
            variants.append((model, _match(native, model)))
        variants[1][0].load_state_dict(variants[0][0].state_dict(), strict=True)
    return native, variants


def _batch(case):
    batch = make_batch(random_molecules(781, [6, 2, 1]))
    batch["Za"][:] = torch.tensor([1, 6, 8, 1, 8, 1, 8, 1, 6])
    mask = torch.zeros_like(batch["Za"])
    mask[2] = 1
    if case == "all_high":
        batch["Za"].fill_(6)
        mask.zero_()
    if case == "all_low":
        batch["Za"].fill_(1)
        mask.zero_()
    if case == "isolated":
        batch["Ra"] = batch["Ra"] * 20
    if case == "directed":
        batch["idx_i"] = torch.tensor([0, 1, 3, 1, 1])
        batch["idx_j"] = torch.tensor([1, 3, 0, 0, 0])
        # Two images of one source share a key, with distinct bond geometry.
        batch["offsets"] = torch.zeros((5, 3), dtype=torch.double)
        batch["offsets"][-1, 1] = 0.35
    batch["hoh_o_mask"] = mask
    batch["Q"][0] = 1
    batch["S"][0] = 1
    return batch


def _evaluate(model, batch, *, compiled=False):
    model.zero_grad(set_to_none=True)
    out = fullgraph_forces(model, batch) if compiled else forward(model, batch, torch.double, train=True)
    (out["E"].square().mean() + (out["Fa"] - batch["Ra"].detach().cos()).square().mean()).backward()
    return {
        k: out[k].detach()
        for k in (
            "atom_embedding",
            "rbf",
            "high_sphere_feature",
            "low_sphere_feature",
            "atom_feature",
            "atom_restore_index",
            "Ea",
            "E",
            "Fa",
        )
    }


@pytest.mark.parametrize("case", ["mixed", "directed", "isolated", "all_high", "all_low"])
def test_native_parity(models, case):
    native, variants = models
    batch = _batch(case)
    reference = _evaluate(native, batch)
    for recipe, pairs in variants:
        for enabled in (False, True):
            compile_layers(recipe, enabled=enabled)
            actual = _evaluate(recipe, batch)
            torch.testing.assert_close(actual, reference, atol=1e-10, rtol=1e-10)
            for p, q in pairs:
                assert (p.grad is None) == (q.grad is None)
                if p.grad is not None:
                    torch.testing.assert_close(q.grad.reshape_as(p), p.grad, atol=1e-10, rtol=1e-10)


def test_inference_and_water_labels(models):
    native, variants = models
    model = variants[-1][0]
    batch = _batch("mixed")
    wet = model.recipe_spec["roles"]["water"]
    if not wet:
        del batch["hoh_o_mask"]
    ref = forward(native, batch, torch.double)
    state = torch.random.get_rng_state()
    got = forward(model, batch, torch.double)
    assert torch.equal(torch.random.get_rng_state(), state)
    for field in (
        "E",
        "Fa",
        "atom_feature",
        "atom_restore_index",
        "high_sphere_feature",
        "low_sphere_feature",
    ):
        torch.testing.assert_close(got[field], ref[field], atol=1e-10, rtol=1e-10)
    assert got["low_sphere_feature"].shape == (4 + int(wet), 9, model.role_widths[1])
    if wet:
        batch["hoh_o_mask"].fill_(1)
        with pytest.raises(ValueError, match="hoh_o_mask"):
            forward(model, batch, torch.double)
        del batch["hoh_o_mask"]
        with pytest.raises(ValueError, match="hoh_o_mask"):
            forward(model, batch, torch.double)


def test_prepared_force_graph(models):
    _, variants = models
    model = variants[-1][0]
    try:
        torch.compiler.reset()
        for case in ("mixed", "directed"):
            batch = _batch(case)
            expected = _evaluate(model, batch)
            grads = [p.grad for p in model.parameters()]
            got = _evaluate(model, batch, compiled=True)
            torch.testing.assert_close(got, expected, atol=1e-9, rtol=1e-9)
            torch.testing.assert_close([p.grad for p in model.parameters()], grads, atol=1e-9, rtol=1e-9)
    finally:
        torch.compiler.reset()


def test_cpu_force_lowering_preserves_bank_activations(models):
    from torch._functorch import config as autograd
    from torch._inductor import config

    _, variants = models
    model = variants[-1][0]
    equal = model.role_widths[0] == model.role_widths[1]
    for device in ("cpu", "cuda"):
        for stage in ("training", "inference"):
            expected = {} if equal else {"force_pointwise_cat": True}
            assert getattr(model, f"_{device}_force_{stage}_option", {}) == expected
    if equal:
        return
    if not hasattr(config, "force_pointwise_cat") or not hasattr(autograd, "force_non_lazy_backward_lowering"):
        pytest.skip("Scoped lowering unavailable")
    batch = _batch("mixed")
    expected = _evaluate(model, batch)
    grads = [p.grad for p in model.parameters()]
    seen = []

    def capture(graph, inputs, **kwargs):
        seen.append(config.force_pointwise_cat)
        return graph.forward

    try:
        with config.patch(force_pointwise_cat=False):
            for options in (None, {"force_pointwise_cat": False}):
                torch.compiler.reset()
                seen.clear()
                actual = _evaluate(torch.compile(model, backend=capture, options=options), batch)
                torch.testing.assert_close(actual, expected, atol=1e-9, rtol=1e-9)
                torch.testing.assert_close([p.grad for p in model.parameters()], grads, atol=1e-9, rtol=1e-9)
                assert set(seen) == ({True} if options is None else set())
                assert config.force_pointwise_cat is False
    finally:
        torch.compiler.reset()


@pytest.mark.parametrize("name", NAMES)
def test_roles_schema(name):
    spec = _spec(name)
    check_recipe(spec)
    jsonschema = pytest.importorskip("jsonschema")
    validator = jsonschema.Draft202012Validator(
        json.loads((CONFIG / "recipes/recipe.schema.json").read_text())
    )
    validator.validate(spec)
    spec["roles"]["source_union_ratio"] = 1.5
    assert not validator.is_valid(spec)
    with pytest.raises(ValueError, match="source_union_ratio"):
        check_recipe(spec)
    spec["roles"]["source_union_ratio"] = 0.9
    del spec["blocks"]["seed_high"]["route"]
    assert not validator.is_valid(spec)
    with pytest.raises(ValueError, match="route"):
        check_recipe(spec)


def test_bank_type_checks():
    spec = _spec(NAMES[0])
    spec["output_mode"] = "layers"
    with pytest.raises(ValueError, match="role feature head"):
        check_recipe(spec)
    spec = _spec(NAMES[1])
    spec["blocks"]["seed_low"]["route"] = "H2A"
    with pytest.raises(ValueError, match="equal bank widths"):
        check_recipe(spec)
    spec = _spec(NAMES[1])
    spec["blocks"]["seed_low"]["ops"][0][4] = "x"
    with pytest.raises(ValueError, match="source bank"):
        check_recipe(spec)
    spec = _spec(NAMES[1])
    spec["blocks"]["to_low"]["ops"][0][-1]["width"] = 2
    with pytest.raises(ValueError, match="matching projected partner"):
        check_recipe(spec)
    spec = _spec(NAMES[1])
    spec["blocks"]["to_high"]["ops"][2]["sequence"][1][2] = "s"
    with pytest.raises(ValueError, match="row_gather indices"):
        check_recipe(spec)
    spec = _spec(NAMES[1])
    alpha = spec["blocks"]["to_high"]["ops"][3]["sequence"][-1]
    alpha[4] = "window"
    with pytest.raises(ValueError, match="eta"):
        check_recipe(spec)
