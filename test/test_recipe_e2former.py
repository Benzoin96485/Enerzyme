"""First-order attention using Wigner recoupling or axial products."""

from pathlib import Path

import pytest
import torch

from enerzyme.models.mp.fusion import compile_layers
from enerzyme.utils.config_handler import YamlHandler
from enerzyme.diagnostics.harness import build, forward, make_batch, random_molecules

CONFIG = Path(__file__).resolve().parents[1] / "enerzyme" / "config"


@torch.no_grad()
def _match(native, recipe):
    pairs = []

    def copy(src, dst):
        source = src.state_dict()
        dst.load_state_dict({k: source[k].reshape_as(v) for k, v in dst.state_dict().items()}, strict=True)
        pairs.extend((src.get_parameter(k), param) for k, param in dst.named_parameters())

    copy(native.pre_sequence, recipe.pre_sequence)
    copy(native.post_sequence, recipe.post_sequence)
    seed = recipe.blocks[0].fn
    copy(native.embed.projection, seed.op_projection)
    degree = native.embed.degree
    copy(degree.source_embedding, seed.op_source)
    copy(degree.target_embedding, seed.op_target)
    for i, profile in enumerate(degree.gbf_projs):
        copy(profile, getattr(seed, f"op_p{i}"))

    lsr = hasattr(native.head, "norm_short")
    dormant = set(native.head.norm.parameters()) if lsr else set()
    layers = list(native.blocks)
    if lsr:
        copy(layers.pop(4).radial, recipe.blocks[4].fn.op_long_rbf)
    for b, target in zip(layers, recipe.blocks[1:], strict=True):
        m, fn = b.module, target.fn
        copy(m.norm_1, fn.op_normalized)
        if hasattr(m.ga, "source_embedding"):
            copy(m.ga.source_embedding, fn.op_source)
        copy(m.ga.target_embedding, fn.op_target)
        alpha = m.ga.alpha_module
        dormant.add(alpha.alpha_dot)  # Used by dot attention, not by QK.
        for projection, name in ((alpha.query_linear, "query"), (alpha.key_linear, "key")):
            for source, suffix in zip((projection, *projection.final_linear[:2]), "01n"):
                copy(source, getattr(fn, f"op_{name[0]}{suffix}"))
            copy(projection.final_linear[3], getattr(fn, f"op_{name}"))
        copy(alpha.fc_easy, fn.op_edge_gate)
        order = m.ga.attention_order_module
        copy(order.rad_func_intputhead, fn.op_profile)
        if hasattr(order, "proj_value"):
            copy(order.proj_value, fn.op_value)
            tp = order.first_order_tp.so2_tp
            copy(tp, fn.op_moment)
            # The shared frame keeps just one copy of these constant tables.
            torch.testing.assert_close(tp.selected_idx, recipe.embed.axial.index)
            torch.testing.assert_close(tp.CG_weight, recipe.embed.axial.weight)
            dormant.update((tp.selected_idx, tp.CG_weight))
        else:
            copy(order.first_order_tp, fn.op_moment)
        copy(order.proj_first, fn.op_projected)
        copy(m.norm_s2, fn.op_pre)
        ffn = m.ffn_s2.ffn
        copy(ffn.gating_linear, fn.op_gate)
        copy(ffn.so3_linear_1, fn.op_up)
        copy(ffn.so3_linear_2, fn.op_down)
    final = recipe.blocks[-1].fn
    if lsr:
        copy(native.head.norm_short, final.op_norm_short)
        copy(native.head.norm_long, final.op_norm_long)
        copy(native.head.fuse, final.op_fused)
    else:
        copy(native.head.norm, final.op_norm)
    assert {p for p, _ in pairs} == set(native.parameters()) - dormant
    assert {q for _, q in pairs} == set(recipe.parameters())
    return pairs, dormant


@pytest.fixture(
    scope="module",
    params=[(arch, device) for arch in ("e2former", "e2former_lsr", "e2former_v2") for device in ("cpu", "cuda")],
)
def models(request):
    arch, device = request.param
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(27)
        native = build(arch).double().to(device)
        variants = []
        for optimize in (False, True):
            ff = YamlHandler(CONFIG / f"recipe_{arch}.yaml").read_yaml().Modelhub.internal_FFs.FF01
            recipe = (
                build(ff.architecture, ff.layers, dict(ff.build_params, optimize=optimize)).double().to(device)
            )
            assert recipe.feature_spec == native.feature_spec
            changes = recipe.recipe_plan["blocks"]["seed"]["rewrites"]
            assert ("neighbor_degree_sum" in str(changes)) == optimize
            variants.append((recipe, *_match(native, recipe)))
        variants[1][0].load_state_dict(variants[0][0].state_dict(), strict=True)
    return native, variants


def _batch(case, device):
    mols = random_molecules(108, [1] if case == "isolated" else [5, 4, 1])
    if case == "sparse":
        for mol in mols:
            mol["Ra"] *= 2
    batch = make_batch(mols)
    if case == "asymmetric":
        keep = batch["idx_i"] < batch["idx_j"]
        for k in ("idx_i", "idx_j"):
            batch[k] = batch[k][keep]
    if case == "fragments":
        batch["cluster_ids"] = torch.tensor([0, 1, 0, 2, 2, 1, 1, 0, 0, 0])
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}


def _evaluate(model, batch):
    model.zero_grad(set_to_none=True)
    # Match the shared random roll used by axial attention during training.
    with torch.random.fork_rng(devices=[batch["Ra"].device] if batch["Ra"].is_cuda else []):
        torch.random.default_generator.manual_seed(23)
        if batch["Ra"].is_cuda:
            torch.cuda.default_generators[batch["Ra"].device.index].manual_seed(23)
        out = forward(model, batch, torch.double, train=True)
    (out["E"].square().mean() + (out["Fa"] - batch["Ra"].cos()).square().mean()).backward()
    return {
        k: out[k].detach()
        for k in ("atom_embedding", "rbf", "atom_sphere_feature", "atom_feature", "Ea", "E", "Fa")
    }


@pytest.mark.parametrize("case", ["batch", "sparse", "isolated", "asymmetric", "fragments"])
def test_recipe_e2former(models, case, monkeypatch):
    native, variants = models
    batch = _batch(case, next(native.parameters()).device)
    if case == "fragments":
        monkeypatch.setattr(native.embed, "max_neighbors", 2)
        for recipe, *_ in variants:
            monkeypatch.setattr(recipe.embed, "limit", 2)
        if hasattr(native.head, "norm_short"):
            monkeypatch.setattr(native.blocks[4], "mode", "precomputed")
            for recipe, *_ in variants:
                monkeypatch.setitem(recipe.embed.fragments, "mode", "precomputed")
    ref = _evaluate(native, batch)
    if case == "fragments" and hasattr(native.head, "norm_short"):
        assert native.blocks[5].module.ga.alpha_module.key_linear.weight.grad.norm() > 0
    for recipe, pairs, dormant in variants:
        assert all(p.grad is None for p in dormant)
        for enabled in (False, True):
            compile_layers(recipe, enabled=enabled)
            got = _evaluate(recipe, batch)
            torch.testing.assert_close(got, ref, atol=1e-10, rtol=1e-10)
            for p, q in pairs:
                assert (p.grad is None) == (q.grad is None)
                if p.grad is not None:
                    torch.testing.assert_close(q.grad.reshape_as(p), p.grad, atol=1e-10, rtol=1e-10)


def test_axial_inference_does_not_sample_rolls():
    with torch.random.fork_rng(devices=[]):
        ff = YamlHandler(CONFIG / "recipe_e2former_v2.yaml").read_yaml().Modelhub.internal_FFs.FF01
        native = build("e2former_v2").double()
        recipe = build(ff.architecture, ff.layers, ff.build_params).double()
        _match(native, recipe)
        batch = _batch("batch", "cpu")
        expected = forward(native, batch, torch.double)
        state = torch.random.get_rng_state()
        actual = forward(recipe, batch, torch.double)
        assert torch.equal(state, torch.random.get_rng_state())
        for k in ("atom_sphere_feature", "E", "Fa"):
            torch.testing.assert_close(actual[k], expected[k], atol=1e-10, rtol=1e-10)


def test_cpu_force_training_option_is_scoped():
    from torch._functorch import config as autograd
    from torch._inductor import config

    if not hasattr(config, "pattern_matcher") or not hasattr(autograd, "force_non_lazy_backward_lowering"):
        pytest.skip("Scoped lowering unavailable")
    ff = YamlHandler(CONFIG / "recipe_e2former.yaml").read_yaml().Modelhub.internal_FFs.FF01
    model = build(ff.architecture, ff.layers, ff.build_params).double()
    batch = _batch("batch", "cpu")
    expected = _evaluate(model, batch)
    seen = []

    def capture(graph, inputs, **kwargs):
        seen.append(config.pattern_matcher)
        return graph.forward

    try:
        with config.patch(pattern_matcher=True):
            for options in (None, {"pattern_matcher": True}):
                torch.compiler.reset()
                seen.clear()
                actual = _evaluate(torch.compile(model, backend=capture, options=options), batch)
                torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)
                if options is None:
                    assert set(seen) == {False}
                else:
                    assert not seen
                assert config.pattern_matcher is True
    finally:
        torch.compiler.reset()
