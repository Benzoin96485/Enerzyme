"""Live GRACE product ladders, interlayer indicators and native density taps."""

import json

import pytest
import torch

from enerzyme.models.grace import PAPER_PRESETS
from enerzyme.models.mp.fusion import compile_layers
from enerzyme.models.mp.fusion_cost import FORMAT, FusionPolicy, trace_fusions
from enerzyme.models.mp.recipe import check_recipe, explain_rewrites
from ..helpers.recipe_line import CONFIG, _match, binding_pair, check_values, evaluate, images, schema
from enerzyme.diagnostics.harness import build, make_batch, random_molecules, recipe_pipeline


def _pair(preset):
    return binding_pair(
        "grace", preset=preset, avg_n_neigh=2.75, rms_epsilon=3.e-7,
        build_params=dict(dim_embedding=12, max_Za=20, cutoff_sr=5.4),
    )


def _export(native, info):
    spec = json.loads(json.dumps(info["template"]))
    schema("grace")[0].validate(spec)
    layers, params = recipe_pipeline(CONFIG / "recipe_grace.yaml")
    params.update(dim_embedding=native.dim_embedding, max_Za=native.max_Za,
                  cutoff_sr=native.cutoff_sr, num_rbf=native.num_rbf, recipe=spec)
    for layer in layers:
        if layer["name"] == "GRACERadial":
            layer["params"] = dict(preset=native.preset)
        if layer["name"] == "GRACEEnergyReadout":
            layer["params"] = dict(head=native.readout_head, hidden=native.readout_hidden,
                                   activation=native.readout_activation, fs_terms=native.fs_terms)
    model = build("recipe", layers, params).double()

    def transfer(source, target, copy):
        fn = target.blocks[0].fn
        for block, paths in zip(source.blocks, info["bindings"].values(), strict=True):
            for key, path in paths.items():
                copy(block.get_submodule(path), getattr(fn, "op_" + key))
        copy(source.head.density.linear, fn.op_projected)

    return model, _match(native, model, transfer)


@pytest.mark.parametrize("preset", PAPER_PRESETS)
def test_all_ladders_and_exported_programs(preset):
    native, model = _pair(preset)
    assert all(isinstance(b.fn, torch.fx.GraphModule) and not b.fn.state_dict() for b in model.blocks)
    variants = [(model, list(zip(native.parameters(), model.parameters(), strict=True)))]
    if preset in ("1L", "2L-L", "2L-M", "FS", "custom-2L"):
        variants.append(_export(native, model.block_recipe))
    check_values(native, variants, images())
    if len(model.blocks) > 1:
        for layer in model.blocks[0].indicator.species:
            assert layer.weight.grad.count_nonzero()
        assert model.blocks[1].atomic.edge_product.path_weight.grad.count_nonzero()


def test_live_scale_taps_hooks_and_empty_graph():
    native, model = _pair("custom-2L")
    pairs = list(zip(native.parameters(), model.parameters(), strict=True))
    native.embed.avg_n_neigh.fill_(4.1)
    model.load_state_dict(native.state_dict(), strict=True)
    batch = make_batch(random_molecules(82, [4, 2, 1]))
    check_values(native, [(model, pairs)], batch, compiled=True)
    calls = []
    hooks = [
        module.register_forward_hook(lambda *args: calls.append(args[0]))
        for module in (model.blocks[0].indicator, model.blocks[1].atomic, model.blocks[1].ladder)
    ]
    try:
        check_values(native, [(model, pairs)], batch)
        assert calls == [model.blocks[0].indicator, model.blocks[1].atomic, model.blocks[1].ladder] * 2
    finally:
        for hook in hooks:
            hook.remove()
    check_values(native, [(model, pairs)], make_batch(random_molecules(43, [1])))
    assert model.blocks[0].atomic.embed.weight.grad is None


@pytest.mark.parametrize("exchange", [False, True])
def test_joint_replay_keeps_both_radial_slices_and_live_indicator(exchange):
    native, model = _pair("custom-2L")
    batch = make_batch(random_molecules(42, [5, 4, 1]))
    expected = evaluate(native, batch)
    report = explain_rewrites(model, algebra=True)
    compile_layers(model, policy=FusionPolicy(algebra=True))
    lowered = model.layer_plan.recipe_search.describe()
    packed = lowered["candidates"].pop(0)
    assert packed["operations"] == ["packed_cg"] and packed["sites"]
    moments = lowered["candidates"].pop(0)
    assert moments["operations"] == ["receiver_moments_bmm"] and len(moments["sites"]) == 2
    assert lowered == report
    with trace_fusions() as events:
        evaluate(model, batch)
    row = next(r for r in events if
               r["workload"]["operations"].count("degree_modulate_sum") == 2
               and ("exchange_cg" in r["workload"]["operations"]) == exchange)
    if exchange:
        assert row["workspace_bytes"] > 0
    record = dict(row, verified=True, plain_ms=[2.] * 3, candidate_ms=[1.] * 3, first_ms=1.)
    compile_layers(model, policy=FusionPolicy(dict(format=FORMAT, records=[record], algebra=True)))
    with trace_fusions() as events:
        result = evaluate(model, batch)
    assert any(r["selected"] and r["workload"] == row["workload"] for r in events)
    torch.testing.assert_close(result, expected, atol=1e-10, rtol=1e-10)
    torch.testing.assert_close([p.grad for p in model.parameters()], [p.grad for p in native.parameters()],
                               atol=1e-9, rtol=1e-9)


def test_receiver_moments_skip_empty_native_ladder():
    native, model = _pair("custom-2L")
    batch = make_batch(random_molecules(43, [4]))
    compile_layers(model, policy=FusionPolicy(algebra=True))
    with trace_fusions() as events:
        evaluate(model, batch)
    row, = (r for r in events if r["workload"].get("operations") == ["receiver_moments_bmm"])
    assert row["edge_kernel"] and row["workload"]["moment_degree"] == 3
    record = dict(row, verified=True, plain_ms=[2.] * 3, candidate_ms=[1.] * 3, first_ms=1.)
    compile_layers(model, policy=FusionPolicy(dict(format=FORMAT, records=[record], algebra=True)))
    with trace_fusions() as events:
        actual = evaluate(model, batch)
    selected, = (r for r in events if r["selected"])
    assert selected["workload"] == row["workload"] and selected["backend_workspace_bytes"] > 0
    torch.testing.assert_close(actual, evaluate(native, batch), atol=1e-10, rtol=1e-10)
    torch.testing.assert_close([p.grad for p in model.parameters()], [p.grad for p in native.parameters()],
                               atol=1e-9, rtol=1e-9)

    # Empty graphs run the native ladder before reaching the bound program.
    isolated = make_batch(random_molecules(43, [1]))
    with trace_fusions() as events:
        actual = evaluate(model, isolated)
    assert not any(r["workload"]["rule"] == "recipe_contractions" for r in events)
    torch.testing.assert_close(actual, evaluate(native, isolated), atol=1e-10, rtol=1e-10)
    assert model.blocks[0].atomic.embed.weight.grad is None


def test_species_bias_is_invariant_only():
    _, model = _pair("custom-2L")
    spec = model.block_recipe["template"]
    ops = spec["blocks"]["products"]["ops"]
    next(op for op in ops if op[0] == "layer0_l1_hidden")[-1]["bias"] = True
    with pytest.raises(ValueError, match="bias requires 0e"):
        check_recipe(spec)


def test_two_layer_shared_products_have_an_independent_node_candidate():
    native, model = _pair("2L")
    batch = make_batch(random_molecules(63, [5, 3]))
    expected = evaluate(native, batch)
    compile_layers(model, policy=FusionPolicy(algebra=True))
    search = model.layer_plan.recipe_search
    assert not search.truncated
    # The second layer also projects the previous indicator on each edge.
    products = [c for c in search.candidates
                if set(c.key["operations"]) == {"shared_cg", "exchange_cg"}]
    local, = [c for c in products if c.node_local]
    mixed, = [c for c in products if not c.node_local]
    assert local.key["operations"].count("shared_cg") == 2
    assert mixed.key["operations"].count("shared_cg") == 3
    assert mixed.per_node == local.per_node > 0
    assert not any(local.per_edge) and mixed.per_edge[1] > 0
    with trace_fusions() as rows:
        evaluate(model, batch)
    for choice in (mixed, local):
        row = next(r for r in rows if r["workload"]["graph_id"] == choice.key["graph_id"])
        layout = row["workload"]["layout"]
        elements = choice.fixed + choice.per_node * 8 + choice.per_edge[1] * layout[1][0]
        assert row["workspace_bytes"] == elements * 8
        record = dict(row, verified=True, plain_ms=[2.] * 3, candidate_ms=[1.] * 3, first_ms=1.)
        compile_layers(model, policy=FusionPolicy(dict(format=FORMAT, records=[record], algebra=True)))
        with trace_fusions() as events:
            actual = evaluate(model, batch)
        assert [r["workload"] for r in events if r["selected"]] == [row["workload"]]
        torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)
        torch.testing.assert_close([p.grad for p in model.parameters()], [p.grad for p in native.parameters()],
                                   atol=1e-9, rtol=1e-9)
