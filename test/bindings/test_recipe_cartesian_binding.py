"""Cartesian rank paths on native TACE weights and standalone recipe parameters."""

import json

import pytest
import torch

from enerzyme.models.mp.fusion import compile_layers
from enerzyme.models.mp.fusion_cost import FORMAT, FusionPolicy, trace_fusions
from enerzyme.models.mp.recipe import check_recipe, explain_rewrites, load_recipe
from ..helpers.recipe_line import CONFIG, binding_pair, check_values, evaluate, images, schema
from enerzyme.diagnostics.audit.forces import _activate_zero_matrices
from enerzyme.diagnostics.harness import build, make_batch, random_molecules, recipe_pipeline


def test_shared_coupling_pairs_trailing_axes_in_order():
    from enerzyme.models.mp.equivariant import cartesian_rank
    from enerzyme.models.tace.cartesian import core_blocks

    for name in ("InterEinsum", "RankLinear", "ElementRankLinear"):
        assert getattr(core_blocks, name) is getattr(cartesian_rank, name)
    # Nonsymmetric operands distinguish leading, trailing and reversed contractions.
    left = torch.arange(108, dtype=torch.double).reshape(2, 2, 3, 3, 3)
    right = torch.arange(54, dtype=torch.double).reshape(2, 1, 3, 3, 3).square()
    coupled = cartesian_rank.InterEinsum((3, 3, 2, 2))(left, right)
    expected = torch.einsum("bcijk,bcljk->bcil", left, right) / 3
    torch.testing.assert_close(coupled, expected)


def _pair(**options):
    params = dict(dim_embedding=8, num_rbf=5, e3nn_codegen="fx")
    settings = dict(num_channel=6, tensor_basis="cartesian", radial_mlp=[9, 7])
    native, bound = binding_pair("tace", build_params=params, **{**settings, **options})
    _activate_zero_matrices(native, 0.08)
    with torch.no_grad():
        for block in native.blocks:
            if hasattr(block, "density_beta"):
                block.density_beta.fill_(0.35)
    bound.load_state_dict(native.state_dict(), strict=True, assign=True)
    return native, bound


def _batch():
    batch = make_batch(random_molecules(113, [5, 4, 1]))
    keep = batch["idx_i"] < batch["idx_j"]
    batch["idx_i"], batch["idx_j"] = batch["idx_i"][keep], batch["idx_j"][keep]
    return batch


def _exported(native, bound):
    info = json.loads(json.dumps(bound.block_recipe))
    spec = info["template"]
    schema("tace")[0].validate(spec)
    layers, params = recipe_pipeline(CONFIG / "recipe_tace.yaml")
    params.update(dim_embedding=native.dim_embedding, num_rbf=native.num_rbf, recipe=spec)
    recipe = build("recipe", layers, params).double()
    assert recipe.feature_spec == native.feature_spec
    pairs = []
    with torch.no_grad():
        for path, dst in recipe.named_parameters():
            if path.startswith("blocks."):
                _, index, _, name, tail = path.split(".", 4)
                label = name.removeprefix("op_")
                i = int(index)
                if i:
                    target = info["bindings"][spec["schedule"][i]][label]
                    target = f"blocks.{i - 1}.{target}"
                else:
                    target = "embed." + info["embedding_bindings"][label]
                path = target + "." + tail
                if label == "inverse_density":
                    path = f"blocks.{i - 1}.density_{tail}"
            src = native.get_parameter(path)
            dst.copy_(src)
            pairs.append((src, dst))
    return recipe, pairs


@pytest.mark.parametrize(
    "options",
    [
        {},
        dict(num_layers=1, Lmax=0, lmax=0, correlation=1),
        dict(num_layers=1, Lmax=1, lmax=1, use_first_resnet=True, resnet_linear_type="identity"),
        dict(
            num_layers=2,
            Lmax=1,
            lmax=2,
            correlation=[3, 2],
            l1l2="<=",
            radial_bias=True,
            use_first_resnet=True,
            scatter_norm="density",
        ),
        dict(
            num_layers=3,
            Lmax=2,
            lmax=2,
            correlation=[1, 3, 1],
            bias=False,
            avg_num_neighbors=4.5,
            use_first_resnet=True,
            resnet_linear_type="agnostic",
            scatter_norm="no_cutoff_density",
        ),
        dict(num_layers=2, Lmax=2, lmax=2, correlation=3, l1l2="=="),
        dict(num_layers=2, Lmax=1, lmax=2, l1l2="<"),
        dict(
            num_layers=2,
            Lmax=1,
            lmax=1,
            correlation=4,
            num_channel=8,
            edge_embedding="identity",
            edge_update="identity",
        ),
    ],
)
def test_cartesian_paths_on_native_and_independent_weights(options):
    native, model = _pair(**options)
    assert all(isinstance(b.fn, torch.fx.GraphModule) and not b.fn.state_dict() for b in model.blocks)
    pairs = list(zip(native.parameters(), model.parameters(), strict=True))
    recipe, copied = _exported(native, model)
    check_values(native, [(model, pairs), (recipe, copied)], _batch())
    # The final scalar readout cannot see some native rank projections.
    # Their checkpoint entries survive binding but need no standalone parameter.
    missing = set(native.parameters()) - {src for src, _ in copied}
    assert all(p.grad is None for p in missing)
    if not options:
        assert missing
        assert model.blocks[0].contraction.linear_downs["2"].weight.grad.count_nonzero()
    for block in model.blocks:
        if hasattr(block, "edge_density"):
            assert block.density_beta.grad != 0 and block.edge_density.net[0].weight.grad.count_nonzero()


def test_replay_live_projectors_and_hooks():
    native, model = _pair(lmax=2, Lmax=1, correlation=3)
    pairs = list(zip(native.parameters(), model.parameters(), strict=True))
    with torch.no_grad():
        native.blocks[0].contraction.D_2.mul_(0.8)
        native.blocks[0].product.D_1.mul_(0.6)
        native.blocks[0]._avg.fill_(6.0)
    model.load_state_dict(native.state_dict(), strict=True)
    for data in (images(), make_batch(random_molecules(34, [1]))):
        check_values(native, [(model, pairs)], data)
    data = _batch()
    expected = evaluate(native, data)
    compile_layers(model, policy=FusionPolicy(algebra=True))
    assert model.layer_plan.recipe_search.describe() == explain_rewrites(model, algebra=True)
    with trace_fusions() as events:
        evaluate(model, data)
    row = next(r for r in events if "project_before_gather" in r["workload"].get("operations", ()))
    record = dict(row, verified=True, plain_ms=[2.0] * 3, candidate_ms=[1.0] * 3, first_ms=1.0)
    compile_layers(model, policy=FusionPolicy(dict(format=FORMAT, records=[record], algebra=True)))
    with trace_fusions() as events:
        actual = evaluate(model, data)
    assert any(r["selected"] and r["workload"] == row["workload"] for r in events)
    torch.testing.assert_close(actual, expected, atol=1.0e-9, rtol=1.0e-9)
    torch.testing.assert_close([q.grad for _, q in pairs], [p.grad for p, _ in pairs], atol=1.0e-9, rtol=1.0e-9)
    compile_layers(model, enabled=False)
    calls = []
    block = model.blocks[0]
    with block.fn.register_forward_hook(lambda *_: calls.append("fx")):
        with block.contraction.register_forward_hook(lambda *_: calls.append("native")):
            evaluate(model, data)
        evaluate(model, data)
    assert calls == ["native", "fx"]


def test_fullgraph_cartesian_density():
    native, bound = _pair(Lmax=1, lmax=2, scatter_norm="density", correlation=[3, 2])
    torch.compiler.reset()
    try:
        pairs = list(zip(native.parameters(), bound.parameters(), strict=True))
        check_values(native, [(bound, pairs)], _batch(), compiled=True)
    finally:
        torch.compiler.reset()


@pytest.mark.parametrize(
    "instruction,reason",
    [
        (["bad", "cartesian_couple", "moment", "moment", 1], "invalid Cartesian coupling"),
        (["bad", "cartesian_couple", "moment", "moment", 6], "invalid Cartesian coupling"),
        (["bad", "cartesian_project", "x"], "non-scalar"),
        (["bad", "cartesian_zeros", "x", 7], "rank in 0..6"),
        (["bad", "cartesian_conditioned", "moment", "rbf", "C"], "same domain"),
        (["bad", "cartesian_linear", "moment", {"width": "C", "bias": True}], "only on scalars"),
    ],
)
def test_invalid_cartesian_ports(instruction, reason):
    spec = load_recipe(CONFIG / "recipes/cartesian_correlation.yaml")
    spec["blocks"]["step"]["ops"].insert(0, instruction)
    with pytest.raises(ValueError, match=reason):
        check_recipe(spec)
