"""Spherical two-layer TACE with external uvu weights and degree-three messages."""

from contextlib import ExitStack
from pathlib import Path

import pytest
import torch

from enerzyme.models.mp.fusion import compile_layers
from enerzyme.utils.config_handler import YamlHandler
from enerzyme.diagnostics.harness import build, forward, make_batch, random_molecules


CONFIG = Path(__file__).resolve().parents[1] / "enerzyme" / "config" / "recipe_tace.yaml"


def _match(native, recipe):
    pairs = []

    def copy(src, dst):
        dst.load_state_dict(src.state_dict(), strict=True)
        pairs.extend((p, dst.get_parameter(name)) for name, p in src.named_parameters())

    copy(native.pre_sequence, recipe.pre_sequence)
    copy(native.post_sequence, recipe.post_sequence)
    copy(native.embed.edge_embedding.radial_proj, recipe.blocks[0].fn.op_radial)
    for block, stage in zip(native.blocks, recipe.blocks[1:], strict=True):
        fn = stage.fn
        inter = block.interaction
        copy(block.edge_update.source_embedding, fn.op_source)
        copy(block.edge_update.target_embedding, fn.op_target)
        for i, name in enumerate(("hidden1", "hidden2", "hidden3", "radial_weights")):
            copy(inter.edge_info.net[2 * i], getattr(fn, "op_" + name))
        copy(inter.linear_up, fn.op_up)
        copy(inter.linear_down, fn.op_pre_gate)
        copy(inter.linear_nonlinearity, fn.op_projected)
        copy(block.product.coefs[0], fn.op_first_order)
        copy(block.product.coefs[1], fn.op_second_order)
        copy(block.product.linear, fn.op_mixed)
        if hasattr(inter, "resnetBB"):
            copy(inter.resnetBB, fn.op_skip)
        assert inter.rejector.tp.instructions == fn.op_messages.instructions
        assert block.product.aces[0].tp.instructions == fn.op_square.tp.instructions
    assert {p for p, _ in pairs} == set(native.parameters())
    assert {p for _, p in pairs} == set(recipe.parameters())
    return pairs


@pytest.fixture(scope="module", params=["cpu", "cuda"])
def models(request):
    device = request.param
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(24)
        native = build("tace").double()
        # Exercise every harmonic path despite the zero-initialized nuclear embedding.
        with torch.no_grad():
            rng = torch.Generator().manual_seed(173)
            for parameter in native.pre_sequence[3].parameters():
                parameter.normal_(0.0, 0.1, generator=rng)
        native.to(device)
        variants = []
        for optimize in (False, True):
            ff = YamlHandler(CONFIG).read_yaml().Modelhub.internal_FFs.FF01
            recipe = (
                build(ff.architecture, ff.layers, dict(ff.build_params, optimize=optimize)).double().to(device)
            )
            assert recipe.feature_spec == native.feature_spec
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
        keep = batch["idx_i"] < batch["idx_j"]
        for k in ("idx_i", "idx_j"):
            batch[k] = batch[k][keep]
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}


def _evaluate(model, batch):
    model.zero_grad(set_to_none=True)
    out = forward(model, batch, torch.double, train=True)
    (out["E"].square().mean() + (out["Fa"] - batch["Ra"].cos()).square().mean()).backward()
    return {k: out[k].detach() for k in ("atom_embedding", "rbf", "atom_feature", "Ea", "E", "Fa")}


def test_degree_three_messages_and_quadratic_products(models):
    # The scalar readout alone does not observe every component of the last layer.
    native, variants = models
    batch = _batch("asymmetric", next(native.parameters()).device)

    def capture(model, layers):
        aggregates, products = [], []
        with ExitStack() as hooks:
            for down, square in layers:
                hooks.enter_context(down.register_forward_pre_hook(lambda m, args: aggregates.append(args[0])))
                hooks.enter_context(square.register_forward_hook(lambda m, args, y: products.append((args[0], y))))
            out = forward(model, batch, torch.double, train=True)
        assert len(aggregates) == len(products) == 2
        for features, _ in products:
            assert features.shape[1] == 16 * 48
            assert features[:, 9 * 48 :].abs().max() > 0
        objective = sum(y.square().sum() for _, y in products)
        grad = torch.autograd.grad(objective, out["Ra"])[0]
        return aggregates, products, grad

    ref = capture(native, [(b.interaction.linear_down, b.product.aces[0]) for b in native.blocks])
    for recipe, _ in variants:
        got = capture(recipe, [(b.fn.op_pre_gate, b.fn.op_square) for b in recipe.blocks[1:]])
        torch.testing.assert_close(got, ref, atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize("case", ["batch", "sparse", "isolated", "asymmetric"])
def test_recipe_tace(models, case):
    native, variants = models
    batch = _batch(case, next(native.parameters()).device)
    ref = _evaluate(native, batch)
    if case == "batch":
        for block in native.blocks:
            assert block.interaction.edge_info.net[-1].weight.grad.norm() > 0
            assert block.product.coefs[1].weight.grad.norm() > 0
    for recipe, pairs in variants:
        for enabled in (False, True):
            compile_layers(recipe, enabled=enabled)
            got = _evaluate(recipe, batch)
            torch.testing.assert_close(got, ref, atol=1e-10, rtol=1e-10)
            for p, q in pairs:
                assert (p.grad is None) == (q.grad is None)
                if p.grad is not None:
                    torch.testing.assert_close(q.grad, p.grad, atol=1e-10, rtol=1e-10)
