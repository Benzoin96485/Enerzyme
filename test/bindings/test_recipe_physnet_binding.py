"""Exercise nonzero learned filters, per-step readouts and the shared activation on export."""

from contextlib import ExitStack
import json
from unittest.mock import patch

import pytest
import torch

from enerzyme.models.loss import LOSS_REGISTER
from enerzyme.models.mp.fusion import compile_layers
from enerzyme.models.mp.fusion_cost import FORMAT, FusionPolicy, trace_fusions
from enerzyme.models.mp.recipe import build_recipe, explain_rewrites
from enerzyme.models.mp.recipe.bind import bind_recipe_blocks
from enerzyme.models.presets.scalar import physnet
from enerzyme.utils.config_handler import YamlHandler
from ..helpers.recipe_basis import assert_basis_search
from ..helpers.recipe_line import _match, binding_pair, check_values, schema
from enerzyme.diagnostics.harness import build
from ..recipe_models.test_recipe_physnet import CONFIG, _activate_branches, _batch, _evaluate


def _pair(ensemble=1, **options):
    params = dict(dim_embedding=12, num_rbf=7, shallow_ensemble_size=ensemble)
    native, bound = binding_pair("physnet", build_params=params, **options)
    _activate_branches(native)
    bound.load_state_dict(native.state_dict(), strict=True, assign=True)
    assert all(isinstance(block.fn, torch.fx.GraphModule) and not block.fn.state_dict() for block in bound.blocks)
    return native, bound, params


def _run(model, batch, *, capture=False):
    ff = YamlHandler(CONFIG).read_yaml().Modelhub.internal_FFs.FF01
    losses = {key: LOSS_REGISTER[key](**opts) for key, opts in ff.loss.items()}
    if model.head.ensemble_size > 1:
        losses["l2_penalty"] = LOSS_REGISTER["l2_penalty"](weight=0.03)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(715)
        values = _evaluate(model, batch, losses, capture=capture)
        values["rng"] = torch.get_rng_state()
    return values


@pytest.mark.parametrize("ensemble", [1, 3])
def test_bound_physnet_taps_and_active_projection_cache(ensemble):
    native, bound, _ = _pair(ensemble)
    batch = _batch("cpu", False)
    expected = _run(native, batch, capture=True)
    assert expected["nh_loss"] > 0 and torch.count_nonzero(expected["Fa"])
    compile_layers(bound)
    assert bound.layer_plan.projections == (tuple(f"blocks.{i}.interaction.k2f" for i in range(5)),)

    # Inspect the actual FX calls without a hook that could edit a later filter.
    with ExitStack() as stack:
        calls = [stack.enter_context(patch.object(b.fn, "_call_impl", wraps=b.fn._call_impl)) for b in bound.blocks]
        grouped = _run(bound, batch)
    for block, call in zip(bound.blocks, calls, strict=True):
        call.assert_called_once()
        assert ("radial_projection", block.interaction.k2f) in call.call_args.kwargs["radial_cache"]
    torch.testing.assert_close(grouped, {k: expected[k] for k in grouped}, atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(
        [p.grad for p in bound.parameters()], [p.grad for p in native.parameters()], atol=1e-9, rtol=1e-9
    )
    actual = _run(bound, batch, capture=True)
    torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(
        [p.grad for p in bound.parameters()], [p.grad for p in native.parameters()], atol=1e-9, rtol=1e-9
    )


def _map(native, recipe, copy):
    copy(native.head, recipe.head)
    for block, exported in zip(native.blocks, recipe.blocks, strict=True):
        layer, fn = block.interaction, exported.fn
        copy(layer.u, fn.op_scaled.weight)
        copy(layer.k2f, fn.op_g)
        copy(layer.activation_fn, fn.op_xa)
        for dense, linear, act in (
            (layer.dense_i, fn.op_central, fn.op_xi),
            (layer.dense_j, fn.op_neighbor, fn.op_source),
        ):
            copy(dense.weight, linear.weight)
            copy(dense.bias, linear.bias)
            copy(dense.activation_fn, act)
        copy(layer.residual_stack, fn.op_m)
        copy(layer.dense, fn.op_delta)
        copy(block.residual_stack, fn.op_x_out)


def test_physnet_export_shares_tempered_parameters_and_dropout_stream():
    native, bound, params = _pair(
        ensemble=2,
        num_blocks=2,
        num_residual_interaction=1,
        num_residual_atomic=0,
        num_residual_output=2,
        dropout_rate=0.25,
        activation_fn="swish",
        activation_params=dict(initial_alpha=1.2, initial_beta=0.7, learnable=True, dim_feature=12),
    )
    spec = json.loads(json.dumps(bound.block_recipe["template"]))
    schema("physnet")[0].validate(spec)
    ff = YamlHandler(CONFIG).read_yaml().Modelhub.internal_FFs.FF01
    recipe = build("recipe", ff.layers, dict(ff.build_params, **params, recipe=spec)).double()
    assert bound._match_training_dropout and recipe._match_training_dropout
    fn = recipe.blocks[0].fn
    assert [node.target for node in fn.graph.nodes].count("op_xa") == 2
    assert not hasattr(fn, "op_activated")
    pairs = _match(native, recipe, _map)
    batch = _batch("cpu", False)
    reference = _run(native, batch)
    assert torch.count_nonzero(native.blocks[0].interaction.activation_fn.alpha.grad)
    for model, mapping in ((bound, list(zip(native.parameters(), bound.parameters(), strict=True))), (recipe, pairs)):
        actual = _run(compile_layers(model), batch)
        torch.testing.assert_close(actual, reference, atol=1e-10, rtol=1e-10)
        torch.testing.assert_close([q.grad for _, q in mapping], [p.grad for p, _ in mapping], atol=1e-9, rtol=1e-9)


def test_physnet_binding_fullgraph_hooks_and_empty():
    native, bound, _ = _pair(num_blocks=2, num_residual_interaction=0, num_residual_output=0)
    batch = _batch("cpu", False)
    variants = [(bound, list(zip(native.parameters(), bound.parameters(), strict=True)))]
    check_values(native, variants, batch, compiled=True)
    check_values(native, variants, _batch("cpu", True))
    calls = []
    layer = bound.blocks[0].interaction
    with layer.register_forward_hook(lambda *args: calls.append("interaction")), layer.dense_i.register_forward_hook(
        lambda *args: calls.append("dense")
    ):
        check_values(native, variants, batch)
    assert calls == ["dense", "interaction"] * 2


def test_physnet_replay_grouped_dense_projections():
    native, bound, _ = _pair(num_blocks=2)
    batch = _batch("cpu", False)
    expected = _run(native, batch)
    compile_layers(bound, policy=FusionPolicy(algebra=True))
    assert_basis_search(bound.layer_plan.recipe_search.describe(), explain_rewrites(bound, algebra=True), range(2))
    with trace_fusions() as events:
        _run(bound, batch)
    row = next(r for r in events if "gather_weighted_sum" in r["workload"].get("operations", ()))
    record = dict(row, verified=True, plain_ms=[2.0] * 3, candidate_ms=[1.0] * 3, first_ms=1.0)
    compile_layers(bound, policy=FusionPolicy(dict(format=FORMAT, records=[record], algebra=True)))
    with trace_fusions() as events:
        actual = _run(bound, batch)
    assert any(r["selected"] and r["workload"] == row["workload"] for r in events)
    torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(
        [p.grad for p in bound.parameters()], [p.grad for p in native.parameters()], atol=1e-9, rtol=1e-9
    )


@pytest.mark.parametrize("activation", [None, "silu", "ssp", "tanh_like"])
def test_physnet_feature_mode(activation):
    core = physnet(12, 7, num_blocks=2, activation_fn=activation, output_mode="feature")
    bind_recipe_blocks(core, cutoff=4.5)
    spec = core.block_recipe["template"]
    assert spec["output_mode"] == "layers" and "readout" not in spec
    assert build_recipe(spec).head.output_mode == core.head.output_mode
    data = dict(
        atom_embedding=torch.randn(3, 12),
        rbf=torch.randn(2, 7),
        idx_i_sr=torch.tensor([0, 2]),
        idx_j_sr=torch.tensor([1, -1]),
        Dij_sr=torch.ones(2),
    )
    assert core.get_output(**data)["atom_feature"].shape == (3, 12, 2)
