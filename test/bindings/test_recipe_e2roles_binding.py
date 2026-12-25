"""Compact role attention with native checkpoints and independently executable recipes."""

from copy import deepcopy
import json

import pytest
import torch

from enerzyme.models.mp.fusion import compile_layers
from enerzyme.models.mp.fusion_cost import FORMAT, FusionPolicy, trace_fusions
from enerzyme.models.mp.recipe import check_recipe, explain_rewrites
from ..helpers.recipe_line import CONFIG, binding_pair, schema
from enerzyme.diagnostics.harness import build, recipe_pipeline
from ..recipe_models.test_recipe_e2former_v3 import NAMES, _batch, _evaluate, _match


def _pair(name, cycles=1, union=True):
    native, bound = binding_pair(
        name,
        build_params=dict(dim_embedding=12, num_rbf=9),
        channels=16,
        light_channels=8 if union else 16,
        num_attn_heads=4,
        attn_scalar_head=3,
        light_attn_heads=2,
        light_attn_scalar_head=5,
        radial_hidden=10,
        grid_resolution=6,
        num_cycles=cycles,
        a2h_kv_union=union,
    )
    with torch.no_grad():
        for block in native.blocks:
            block.attention.query.weight.mul_(1.2)
            block.attention.radial.receiver.weight.mul_(0.8)
    bound.load_state_dict(deepcopy(native.state_dict()), strict=True, assign=True)
    assert all(isinstance(block.fn, torch.fx.GraphModule) and not block.fn.state_dict() for block in bound.blocks)
    return native, bound


def _check(native, bound, batch, *, compiled=False):
    expected = _evaluate(native, batch)
    actual = _evaluate(bound, batch, compiled=compiled)
    torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(
        [p.grad for p in bound.parameters()], [p.grad for p in native.parameters()], atol=1e-9, rtol=1e-9
    )
    return expected


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("cycles,union", [(1, False), (2, True)])
def test_role_schedule_and_export(name, cycles, union):
    native, bound = _pair(name, cycles, union)
    spec = json.loads(json.dumps(bound.block_recipe["template"]))
    schema(name)[0].validate(spec)
    check_recipe(spec)
    assert spec["channels"] == 12 and spec["sphere_channels"] == 16
    assert spec["roles"]["source_union_ratio"] == (0.9 if union else 0)
    assert [spec["blocks"][k]["route"] for k in spec["schedule"][2:]] == [b.role for b in native.blocks]
    assert len(set(spec["schedule"])) == 2 + len(native.blocks)
    layers, params = recipe_pipeline(CONFIG / f"recipe_{name}.yaml")
    params.update(dim_embedding=spec["channels"], num_rbf=spec["num_rbf"], recipe=spec)
    exported = build("recipe", layers, params).double()
    assert exported.feature_spec == native.feature_spec and exported.role_widths == native.role_widths
    for device in ("cpu", "cuda"):
        for stage in ("training", "inference"):
            key = f"_{device}_force_{stage}_option"
            expected = {"force_pointwise_cat": True} if bound.role_widths[0] != bound.role_widths[1] else {}
            assert getattr(bound, key, {}) == getattr(exported, key, {}) == expected
    pairs = _match(native, exported)
    for case in ("mixed", "directed"):
        batch = _batch(case)
        expected = _check(native, bound, batch)
        actual = _evaluate(exported, batch)
        torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)
        for p, q in pairs:
            assert (p.grad is None) == (q.grad is None)
            if p.grad is not None:
                torch.testing.assert_close(q.grad.reshape_as(p), p.grad, atol=1e-9, rtol=1e-9)


@pytest.mark.parametrize("name", NAMES)
def test_empty_banks_and_hooks(name):
    native, bound = _pair(name)
    compile_layers(bound)
    for case in ("isolated", "all_low", "all_high"):
        _check(native, bound, _batch(case))
    compile_layers(bound, enabled=False)
    block = bound.blocks[0]
    calls = []

    def inspect_inputs(module, args, kwargs):
        # Only two low-bank senders are reachable, including a periodic image.
        assert kwargs["extra"][3].size(0) == 2
        calls.append("bound")

    with block.fn.register_forward_pre_hook(inspect_inputs, with_kwargs=True):
        with block.attention.query.register_forward_hook(lambda *_: calls.append("native")):
            _check(native, bound, _batch("directed"))
        _check(native, bound, _batch("directed"))
    assert calls == ["native", "bound"]


@pytest.mark.parametrize("name", NAMES)
@torch.no_grad()
def test_role_fixed_list_topology(name):
    from enerzyme.models.e2former.roles import padded_neighbors
    from enerzyme.models.mp.graph import PreparedTopology

    native, bound = _pair(name)
    inputs = native.pre_sequence(_batch("mixed"))
    expected = native.get_output(**inputs)
    graphs, restore = bound.embed.topology(inputs, inputs["idx_i_sr"], inputs["idx_j_sr"])
    # FixedGraph supplies precomputed indices and omits the original labels.
    fixed = {k: inputs[k] for k in ("atom_embedding", "idx_i_sr", "idx_j_sr", "vij_sr", "cutoff_values_sr", "rbf")}
    context = bound.context(inputs)
    assert "atom_banks" not in context.cache
    prepared = PreparedTopology.build(context, bound.requires.topology)
    actual = bound.get_output(**fixed, _prepared_topology=prepared)
    torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)
    graph = graphs["A2H"]
    table = padded_neighbors(graph.i, graph.j, graph.query_atoms.numel())
    assert table is not None
    calls = []
    with bound.blocks[0].fn.register_forward_hook(lambda *_: calls.append("bound")):
        for neighbors in (None, table):
            graphs["A2H"] = graph._replace(neighbors=neighbors)
            actual = bound.get_output(**fixed, _role_topology=(graphs, restore))
            torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)
    assert calls == ["bound"]


@pytest.mark.parametrize("name", NAMES)
def test_role_replay(name):
    native, bound = _pair(name)
    for model in (native, bound):
        model.blocks[0].attention.query.requires_grad_(False)
    batch = _batch("mixed")
    compile_layers(bound, policy=FusionPolicy(algebra=True))
    assert bound.layer_plan.recipe_search.describe() == explain_rewrites(bound, algebra=True)
    with trace_fusions() as events:
        _evaluate(bound, batch)
    event = next(row for row in events if row["workload"].get("sites") == ["to_high.dot:sparse_head_dot"])
    row = dict(event, verified=True, plain_ms=[2.0] * 3, candidate_ms=[1.0] * 3, first_ms=1.0)
    compile_layers(bound, policy=FusionPolicy(dict(format=FORMAT, records=[row], algebra=True)))
    with trace_fusions() as replay:
        _check(native, bound, batch)
    assert [r["workload"] for r in replay if r["selected"]] == [row["workload"]]


@pytest.mark.parametrize("name", NAMES)
def test_role_prepared_force_graph(name):
    native, bound = _pair(name)
    torch.compiler.reset()
    try:
        for case in ("mixed", "directed"):
            _check(native, bound, _batch(case), compiled=True)
    finally:
        torch.compiler.reset()
