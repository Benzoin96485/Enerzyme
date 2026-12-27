"""Weight, force and mixed-precision parity of the DPA4 spherical recipe."""

from pathlib import Path

import pytest
import torch

from enerzyme.models.mp.fusion import compile_layers
from enerzyme.models.mp.recipe import check_recipe
from enerzyme.diagnostics.harness import build, forward, make_batch, random_molecules, recipe_pipeline

RECIPE = Path(__file__).resolve().parents[2] / "enerzyme" / "config" / "recipe_dpa4.yaml"


def test_s2_angular_product_and_normalization_controls():
    from scripts.audits.check_dpa4_grid import probe

    for basis, expected in (("component", [1., 3., 5.]), ("norm", [1., 1., 1.])):
        product = probe(basis+"_product")
        assert product["degree_gains"] == pytest.approx(expected, abs=1.e-6)
        assert product["rotation_difference"] < 1.e-6
        assert probe(basis+"_swiglu")["rotation_difference"] > 1.e-5


def _recipe(optimize=True):
    layers, params = recipe_pipeline(RECIPE)
    return build("recipe", layers, dict(params, optimize=optimize)).double()


@torch.no_grad()
def _activate(model):
    # The FiLM, attention mass, post-mix and per-degree FFN start at zero.
    # Perturb matrices of either rank so every path contributes to the loss.
    for parameter in model.parameters():
        if parameter.ndim >= 2 and not parameter.count_nonzero():
            parameter.normal_(std=0.04)


@torch.no_grad()
def _map(native, recipe):
    pairs = []

    def copy(source, target):
        target.load_state_dict(source.state_dict(), strict=True)
        pairs.extend((p, target.get_parameter(k)) for k, p in source.named_parameters())

    copy(native.pre_sequence, recipe.pre_sequence)
    copy(native.post_sequence, recipe.post_sequence)
    seed = recipe.blocks[0].fn
    copy(native.embed.sphere_proj, seed.op_projection)
    env = native.embed.env_embed
    copy(env.env_type_embed, seed.op_types)
    copy(env.rbf_proj[0], seed.op_rbf_in)
    copy(env.rbf_proj[2], seed.op_rbf_out)
    copy(env.g_net[0], seed.op_env_in)
    copy(env.g_net[2], seed.op_env_out)
    copy(env.output_proj, seed.op_film)
    for wrapped, block in zip(native.blocks, recipe.blocks[1:-1], strict=True):
        layer, fn = wrapped.module, block.fn
        conv = layer.so2_conv
        copy(conv.pre_mix, fn.op_pre)
        copy(conv.radial_hidden_proj, fn.op_radial)
        copy(conv.radial_mixer, fn.op_mixed)
        for i, (linear, gate) in enumerate(zip(conv.so2_layers, conv.so2_acts, strict=True), start=1):
            copy(linear, getattr(fn, f"op_linear{i}"))
            copy(gate, getattr(fn, f"op_delta{i}"))
        copy(conv.attn_radial_bias, fn.op_logits)
        fn.op_alpha.z_bias.copy_(conv.z_bias)
        pairs.append((conv.z_bias, fn.op_alpha.z_bias))
        copy(conv.post_mix, fn.op_post)
        copy(layer.post_so2_norm, fn.op_update)
        copy(layer.pre_ffn_norms[0], fn.op_normalized)
        copy(layer.ffns[0].so3_linear_1, fn.op_up)
        copy(layer.ffns[0].so3_linear_2, fn.op_down)
    copy(native.head.norm, recipe.blocks[-1].fn.op_normalized)
    assert {p for p, _ in pairs} == set(native.parameters())
    assert {q for _, q in pairs} == set(recipe.parameters())
    return pairs


def _step(model, batch, *, training=True):
    torch.manual_seed(268)
    model.zero_grad(set_to_none=True)
    out = forward(model, batch, torch.double, train=training)
    if training:
        (out["E"].square().mean() + (out["Fa"] - batch["Ra"].cos()).square().mean()).backward()
    return {k: out[k].detach() for k in (
        "rbf", "edge_envelope_weight", "edge_radial_features", "atom_sphere_feature", "atom_feature", "Ea", "E", "Fa"
    )}


@pytest.mark.parametrize("active", [False, True])
def test_dpa4_recipe_full_weight_map_and_force_gradients(active):
    torch.manual_seed(188)
    native = build("dpa4").double()
    if active:
        _activate(native)
    recipes = [_recipe(enabled) for enabled in (False, True)]
    matched = [_map(native, recipe) for recipe in recipes]
    recipes[1].load_state_dict(recipes[0].state_dict(), strict=True)
    sample = make_batch(random_molecules(14, [5, 2, 1]))
    # Directed edges detect swapping the source and destination.
    keep = sample["idx_i"] > sample["idx_j"]
    for key in ("idx_i", "idx_j"):
        sample[key] = sample[key][keep]
    for batch, train in ((sample, True), (sample, False), (make_batch(random_molecules(33, [1])), True)):
        expected = _step(native, batch, training=train)
        if active and train and expected["rbf"].numel():
            assert expected["Fa"].norm() > 0
            assert native.blocks[0].module.ffns[0].so3_linear_1.weight.grad.norm() > 0
            assert native.blocks[0].module.so2_conv.radial_mixer.weight.grad.norm() > 0
        for recipe, pairs in zip(recipes, matched, strict=True):
            for enabled in (False, True):
                compile_layers(recipe, enabled=enabled)
                actual = _step(recipe, batch, training=train)
                torch.testing.assert_close(actual, expected, atol=1e-9, rtol=1e-9)
                for p, q in pairs:
                    assert (p.grad is None) == (q.grad is None)
                    if p.grad is not None:
                        torch.testing.assert_close(q.grad, p.grad, atol=1e-9, rtol=1e-9)


@torch._dynamo.config.patch(capture_dynamic_output_shape_ops=True)
def test_dpa4_recipe_dynamo_double_backward():
    model = _recipe()
    assert model._partitioned_norm_force_dtype == torch.float64
    assert model._calibrate_fp32_projections
    _activate(model)
    batch = make_batch(random_molecules(38, [4, 2]))
    expected = _step(model, batch)
    grads = [p.grad for p in model.parameters()]
    compiled = torch.compile(model, backend="eager", fullgraph=True)
    torch.testing.assert_close(_step(compiled, batch), expected, atol=1e-9, rtol=1e-9)
    torch.testing.assert_close([p.grad for p in model.parameters()], grads, atol=1e-9, rtol=1e-9)


@pytest.mark.parametrize("key,option", [
    ("mixed", {"mode": "degree_channel", "rank": -1}),
    ("linear1", {"width": "2C", "focus": 3}),
    ("update", {"eps": 0}),
])
def test_invalid_focus_options_are_rejected(key, option):
    spec = _recipe().recipe_spec
    op = next(line for line in spec["blocks"]["first"]["ops"] if line[0] == key)
    op[-1] = option
    with pytest.raises(ValueError, match=op[1]):
        check_recipe(spec)
