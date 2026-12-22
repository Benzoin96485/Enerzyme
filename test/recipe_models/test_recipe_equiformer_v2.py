"""Full EquiformerV2 parity, including order-dependent radial gates and S² updates."""

from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path

import pytest
import torch

from enerzyme.models.mp.fusion import compile_layers
from enerzyme.utils.config_handler import YamlHandler
from enerzyme.diagnostics.harness import build, forward, make_batch, random_molecules

CONFIG = Path(__file__).resolve().parents[2] / "enerzyme" / "config" / "recipe_equiformer_v2.yaml"


@torch.no_grad()
def _match(native, recipe):
    pairs = []

    def copy(src, dst):
        source = src.state_dict()
        dst.load_state_dict({k: source[k].reshape_as(v) for k, v in dst.state_dict().items()}, strict=True)
        pairs.extend((src.get_parameter(k), p) for k, p in dst.named_parameters())

    def convolution(src, dst):
        copy(src.fc_m0, dst.fc_m0)
        for conv, linear in zip(src.so2_m_conv, dst.so2_m_linear, strict=True):
            copy(conv.fc, linear.fc)

    copy(native.pre_sequence, recipe.pre_sequence)
    copy(native.post_sequence, recipe.post_sequence)
    seed = recipe.blocks[0].fn
    copy(native.embed.sphere_proj, seed.op_projection)
    copy(native.embed.degree.source_embedding, seed.op_source_embedding)
    copy(native.embed.degree.target_embedding, seed.op_target_embedding)
    copy(native.embed.degree.rad_func, seed.op_radial)
    for layer, target in zip(native.blocks, recipe.blocks[1:], strict=True):
        m, fn = layer.module, target.fn
        copy(m.norm_1, fn.op_normalized)
        copy(m.ga.source_embedding, fn.op_source_embedding)
        copy(m.ga.target_embedding, fn.op_target_embedding)
        radial = m.ga.rad_func if m.ga.use_m_share_rad else m.ga.so2_conv_1.rad_func
        copy(radial, fn.op_radial)
        convolution(m.ga.so2_conv_1, fn.op_so2_conv_1)
        convolution(m.ga.so2_conv_2, fn.op_so2_conv_2)
        copy(m.ga.alpha_norm, fn.op_alpha_norm)
        fn.op_alpha_dot.weight.copy_(m.ga.alpha_dot)
        pairs.append((m.ga.alpha_dot, fn.op_alpha_dot.weight))
        copy(m.ga.proj, fn.op_proj)
        copy(m.norm_2, fn.op_pre)
        copy(m.ffn.gating_linear, fn.op_gate)
        copy(m.ffn.so3_linear_1, fn.op_up)
        copy(m.ffn.so3_linear_2, fn.op_down)
    copy(native.head.norm, recipe.blocks[-1].fn.op_norm)
    assert {p for p, _ in pairs} == set(native.parameters())
    assert {q for _, q in pairs} == set(recipe.parameters())
    return pairs


@pytest.fixture(scope="module", params=["cpu", "cuda"])
def models(request):
    device = request.param
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(30)
        native = build("equiformer_v2").double().to(device)
        variants = []
        for optimize in (False, True):
            ff = YamlHandler(CONFIG).read_yaml().Modelhub.internal_FFs.FF01
            params = dict(ff.build_params, optimize=optimize)
            recipe = build(ff.architecture, ff.layers, params).double().to(device)
            assert recipe.feature_spec == native.feature_spec
            seed = recipe.recipe_plan["blocks"]["seed"]["rewrites"]
            assert ("zonal_inverse global_value" in seed) == optimize
            for name in ("first", "second"):
                changes = recipe.recipe_plan["blocks"][name]["rewrites"]
                assert ("rotated_sum aggregate" in changes) == optimize
                assert ("activation_head_score alpha_dot" in changes) == optimize
            variants.append((recipe, _match(native, recipe)))
        variants[1][0].load_state_dict(variants[0][0].state_dict(), strict=True)
    return native, variants


def _batch(case, device):
    mols = random_molecules(108, [1] if case == "isolated" else [5, 4, 1])
    if case == "sparse":
        for mol in mols:
            mol["Ra"] *= 2
    batch = make_batch(mols)
    if case == "asymmetric":
        # A bidirectional list can hide an incorrect edge convention.
        keep = batch["idx_i"] < batch["idx_j"]
        for key in ("idx_i", "idx_j"):
            batch[key] = batch[key][keep]
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}


def _evaluate(model, batch):
    model.zero_grad(set_to_none=True)
    out = forward(model, batch, torch.double, train=True)
    force_error = (out["Fa"] - batch["Ra"].cos()).square().mean()
    (out["E"].square().mean() + force_error).backward()
    return {
        k: out[k].detach()
        for k in ("atom_embedding", "rbf", "atom_feature", "atom_sphere_feature", "Ea", "E", "Fa")
    }


def _assert_match(expected, actual, pairs):
    torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)
    for p, q in pairs:
        assert (p.grad is None) == (q.grad is None)
        if p.grad is not None:
            torch.testing.assert_close(q.grad.reshape_as(p), p.grad, atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize("case", ["batch", "sparse", "isolated", "asymmetric"])
def test_recipe_equiformer_v2(models, case):
    native, variants = models
    batch = _batch(case, next(native.parameters()).device)
    expected = _evaluate(native, batch)
    sphere = expected["atom_sphere_feature"]
    assert sphere.shape == (len(batch["Ra"]), 9, 64)
    torch.testing.assert_close(expected["atom_feature"], sphere[:, 0])
    if case == "isolated":
        assert not expected["rbf"].numel() and not expected["Fa"].count_nonzero()
        assert native.embed.degree.rad_func.net[0].weight.grad is None
        for layer in native.blocks:
            grad = layer.module.ga.so2_conv_1.rad_func.net[0].weight.grad
            assert grad is not None and not grad.count_nonzero()
    else:
        assert expected["Fa"].norm() > 0 and sphere[:, 1:].norm() > 0
    for recipe, pairs in variants:
        for enabled in (False, True):
            compile_layers(recipe, enabled=enabled)
            _assert_match(expected, _evaluate(recipe, batch), pairs)


def test_equiformer_v2_states(models):
    """Check the degree seed and first residual before the final normalization."""
    native, variants = models
    batch = _batch("asymmetric", next(native.parameters()).device)

    def capture(model, modules):
        values = []

        def record(module, args, state):
            sphere = state.equi.embedding if state.equi is not None else state.aux["s"]
            values.append(sphere.detach())

        with ExitStack() as hooks:
            for module in modules:
                hooks.enter_context(module.register_forward_hook(record))
            forward(model, batch, torch.double)
        return values

    states = capture(native, (native.embed, native.blocks[0]))
    assert len(states) == 2 and all(s[:, 4:].norm() > 0 for s in states)
    for recipe, _ in variants:
        torch.testing.assert_close(capture(recipe, recipe.blocks[:2]), states, atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize("shared,mmax", [(True, 2), (False, 1), (True, 1)])
def test_equiformer_v2_radial_and_order_edits(models, shared, mmax):
    """Degree-only radial profiles commute with rotation. Order-dependent profiles stay local."""
    from enerzyme.models.equiformer_v2.defaults import DEFAULT_LAYER_PARAMS
    from enerzyme.models.mp.recipe import load_recipe

    device = next(models[0].parameters()).device
    layers = deepcopy(DEFAULT_LAYER_PARAMS)
    core = next(layer for layer in layers if layer["name"] == "Core")
    core["params"].update(mmax=mmax, use_m_share_rad=shared)
    ff = load_recipe(CONFIG)["Modelhub"]["internal_FFs"]["FF01"]
    spec = ff["build_params"]["recipe"]
    spec["sphere"]["mmax"] = mmax
    first = spec["blocks"]["first"]["ops"][1]
    assert first is spec["blocks"]["second"]["ops"][1]
    ops = first["sequence"]
    if shared:
        start = next(i for i, op in enumerate(ops) if op[0] == "local")
        ops[start : start + 3] = [
            ["radial", "radial_mlp", "features", ["C", "C", "6C"]],
            ["gated", "degree_gate", "pair", "radial"],
            ["modulated", "rotate", "gated"],
        ]
    elif mmax == 1:
        # Keep three m=0 and two |m|=1 coefficients for both endpoints.
        radial = next(op for op in ops if op[0] == "radial")
        radial[-1][-1] = "10C"

    batch = _batch("asymmetric", device)
    with torch.random.fork_rng(devices=[]), ExitStack() as restore:
        # Native computes sqrt(5/3) on first forward. The fused frame caches
        # the same inverse scale at construction, so use FP64 for both.
        restore.callback(torch.set_default_dtype, torch.get_default_dtype())
        torch.set_default_dtype(torch.double)
        torch.random.default_generator.manual_seed(31)
        native = build("equiformer_v2", layers).double().to(device)
        recipe = build("recipe", ff["layers"], ff["build_params"]).double().to(device)
        pairs = _match(native, recipe)
    for name in ("first", "second"):
        changes = recipe.recipe_plan["blocks"][name]["rewrites"]
        assert ("gather_degree_rotate modulated" in changes) == shared
    expected = _evaluate(native, batch)
    assert expected["atom_sphere_feature"][:, 4:].norm() > 0
    _assert_match(expected, _evaluate(recipe, batch), pairs)
