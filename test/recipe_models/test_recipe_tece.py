"""Native TECE and a two-stage recipe with nontrivial radial phases."""

from pathlib import Path

import pytest
import torch

from enerzyme.models.mp.fusion import compile_layers, explain_layers
from enerzyme.models.mp.recipe import check_recipe
from enerzyme.utils.config_handler import YamlHandler
from enerzyme.diagnostics.harness import build, forward, make_batch, random_molecules

CONFIG = Path(__file__).resolve().parents[2] / "enerzyme" / "config" / "recipe_tece.yaml"


@torch.no_grad()
def _match(native, recipe):
    pairs = []

    def copy(src, dst):
        dst.load_state_dict(src.state_dict(), strict=True)
        pairs.extend((p, dst.get_parameter(name)) for name, p in src.named_parameters())

    copy(native.pre_sequence, recipe.pre_sequence)
    copy(native.post_sequence, recipe.post_sequence)
    seed = recipe.blocks[0].fn
    copy(native.embed.edge_embed.radial_proj, seed.op_radial)
    copy(native.embed.seed.edge_info, seed.op_profile)
    copy(native.embed.seed.source_embedding, seed.op_source)
    copy(native.embed.seed.target_embedding, seed.op_target)
    for block, dest in zip(native.blocks, recipe.blocks[1:], strict=True):
        fn = dest.fn
        inter, product = block.interaction, block.product
        copy(block.edge_update.source_embedding, fn.op_source)
        copy(block.edge_update.target_embedding, fn.op_target)
        copy(inter.linear_up, fn.op_up)
        for i, name in enumerate(("hidden1", "hidden2", "weights")):
            copy(inter.edge_info.net[2 * i], getattr(fn, "op_" + name))
        r = inter.rejector
        copy(r.query_proj, fn.op_query)
        copy(r.key_proj, fn.op_key)
        copy(r.radial_proj, fn.op_rotary)
        fn.op_tempered.logit.copy_(r.temperature_logit)
        pairs.append((r.temperature_logit, fn.op_tempered.logit))
        copy(r.linear_coefs.m0_rlinear, fn.op_raw_coefs)
        copy(r.linear_up, fn.op_left)
        copy(r.linear_glu, fn.op_right)
        copy(r.linear_down, fn.op_value)
        copy(inter.linear_down, fn.op_pre_gate)
        copy(inter.linear_nonlinearity, fn.op_projected)
        copy(product.coefs[0], fn.op_first_order)
        copy(product.coefs[1], fn.op_second_order)
        copy(product.linear, fn.op_mixed)
        if hasattr(inter, "resnetBB"):
            copy(inter.resnetBB, fn.op_skip)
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
        native = build("tece").double()
        # Both radial phase and radial bias start at zero. Break this
        # degeneracy so a missing rotation cannot pass the comparison.
        with torch.no_grad():
            rng = torch.Generator().manual_seed(173)
            for block in native.blocks:
                for p in block.interaction.rejector.radial_proj.parameters():
                    p.normal_(0.0, 0.1, generator=rng)
        native.to(device)
        variants = []
        for optimize in (False, True):
            ff = YamlHandler(CONFIG).read_yaml().Modelhub.internal_FFs.FF01
            recipe = (
                build(ff.architecture, ff.layers, dict(ff.build_params, optimize=optimize)).double().to(device)
            )
            assert [len(g) for g in explain_layers(recipe)["projections"]] == ([2] if optimize else [])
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


@pytest.mark.parametrize("case", ["batch", "sparse", "isolated", "asymmetric"])
def test_recipe_tece(models, case):
    native, variants = models
    batch = _batch(case, next(native.parameters()).device)
    ref = _evaluate(native, batch)
    if case == "batch":
        for block in native.blocks:
            grad = block.interaction.rejector.radial_proj.weight.grad
            assert grad[1].norm() > 0
    for recipe, pairs in variants:
        for enabled in (False, True):
            compile_layers(recipe, enabled=enabled)
            got = _evaluate(recipe, batch)
            torch.testing.assert_close(got, ref, atol=1e-10, rtol=1e-10)
            for p, q in pairs:
                assert (p.grad is None) == (q.grad is None)
                if p.grad is not None:
                    torch.testing.assert_close(q.grad, p.grad, atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize(
    "op, error",
    [
        (["z", "irreps_to_sphere", "x"], "complete layout"),
        (["z", "sphere_to_irreps", "x"], "complete layout"),
        (["z", "irreps_conditioned", "x", "v", "Cx0e"], "scalar attributes"),
        (["z", "irreps_affine", "x", "Cx1o"], "new type"),
        (["z", "irreps_square", "x", ["1o"]], "unreachable"),
        (["z", "irreps_square", "x", ["0e", "0e"]], "distinct"),
    ],
)
def test_cluster_types(op, error):
    spec = dict(
        schema=2,
        channels=3,
        num_rbf=4,
        cutoff=5.0,
        edge_convention="swap",
        vectors=True,
        sphere={"lmax": 2, "mmax": 2, "edge_sign": -1},
        blocks={"step": {"ops": [op], "returns": {"x": "z", "v": "v", "s": "s"}}},
        schedule=["step"],
    )
    with pytest.raises(ValueError, match=error):
        check_recipe(spec)
