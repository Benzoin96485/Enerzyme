"""Composing typed edits, lowering variants and replaying a measured graph."""

from copy import deepcopy
import json
from pathlib import Path

import pytest
import torch

from enerzyme.models.ff import build_model
from enerzyme.models.mp import fusion
from enerzyme.models.mp.calibration import calibrate_layers
from enerzyme.models.mp.fusion_cost import FORMAT, FusionPolicy, trace_fusions
from enerzyme.models.mp.recipe import build_recipe, check_recipe, explain_rewrites, load_recipe
from enerzyme.models.mp.recipe.search import enumerate_rewrites


@pytest.fixture(autouse=True)
def seed():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(412)
        yield


def recipe(name):
    spec = load_recipe(Path(__file__).parents[2] / "enerzyme/config/recipes" / (name + ".yaml"))
    spec.update(channels=8, num_rbf=5)
    return spec


def variants(spec, cap=32, fuse=True):
    _, programs = check_recipe(spec)
    before = deepcopy(programs)
    original, graphs, truncated = enumerate_rewrites(
        programs, fuse_edges=fuse, projections=False, max_variants=cap
    )
    assert original.blocks == programs == before
    assert len({g.identity() for g in (original, *graphs)}) == 1 + len(graphs)
    return [g.describe() for g in graphs], truncated


def test_rematch_exposed_rotation_and_conflicting_reductions():
    graphs, truncated = variants(recipe("so2_transport"))
    assert not truncated
    # The gate does not consume a gather until the projection moves.
    assert [g["operations"] for g in graphs] == [
        ["project_before_gather", "gather_degree_rotate"],
        ["project_before_gather"],
    ]
    spec = recipe("equivariant_attention")
    graphs, truncated = variants(spec)
    assert not truncated and len(graphs) == 23
    assert all(len(set(g["operations"]) & {"rotated_sum", "rotate_before_weight"}) <= 1 for g in graphs)
    assert sum("rotate_before_weight" in g["operations"] for g in graphs) == 8
    assert variants(spec, cap=23) == (graphs, False)
    assert variants(spec, cap=5) == (graphs[:5], True)
    assert variants(spec, fuse=False)[0][0]["operations"] == ["rotate_before_weight"]
    spec["sphere"]["mmax"] = 1
    graphs, truncated = variants(spec)
    assert not truncated and len(graphs) == 15
    assert all("rotate_before_weight" not in g["operations"] for g in graphs)


def test_sparse_and_materialized_weighted_reductions_are_alternatives():
    graphs, truncated = variants(recipe("sparse_attention"))
    assert not truncated
    assert {tuple(g["operations"]) for g in graphs} == {
        ("sparse_head_dot",),
        ("sparse_weighted_sum",),
        ("weighted_sum",),
        ("sparse_head_dot", "sparse_weighted_sum"),
        ("sparse_head_dot", "weighted_sum"),
    }


def test_inspector_preserves_the_reference_with_no_legal_edits():
    core = build_recipe(recipe("vector"))
    report = explain_rewrites(core)
    assert not report["truncated"] and not report["candidates"]
    assert not report["reference"]["sites"]
    assert getattr(core, "layer_plan", None) is None
    with pytest.raises(ValueError, match="optimize"):
        explain_rewrites(build_recipe(recipe("scalar"), optimize=False))


def test_same_rule_at_two_sites_is_independently_selectable():
    spec = recipe("scalar")
    block = spec["blocks"]["filter"]
    block["ops"] += [
        ["other", "sender", "x"],
        ["weighted", "mul", "w", "other"],
        ["second", "sum_receiver", "weighted"],
        ["final", "add", "x_out", "second"],
    ]
    block["returns"] = ["final"]
    graphs, truncated = variants(spec)
    assert not truncated and len(graphs) == 3
    sites = ["filter.s:gather_weighted_sum", "filter.second:gather_weighted_sum"]
    assert [g["sites"] for g in graphs] == [sites, sites[:1], sites[1:]]


def repeated_blocks(name, count):
    spec = recipe(name)
    block, = spec["blocks"].values()
    spec["blocks"] = {f"layer{i}": deepcopy(block) for i in range(count)}
    spec["schedule"] = [*spec["blocks"], "layer0"]
    return spec


def test_coverage_reorders_complete_search_without_losing_descendants():
    _, programs = check_recipe(repeated_blocks("sparse_attention", 2))

    def enumerate_ids(cap, strategy):
        ref, graphs, truncated = enumerate_rewrites(
            programs, max_variants=cap, fuse_edges=True, projections=True, algebra=True, search_strategy=strategy,
        )
        ids = [g.identity() for g in graphs]
        assert ref.identity() not in ids and len(ids) == len(set(ids))
        return ids, truncated

    # Two blocks with six choices each (including no edit), and one RBF group.
    previous, clipped = enumerate_ids(128, "breadth_first")
    current, more = enumerate_ids(71, "coverage")
    assert not clipped and not more and len(current) == 71
    assert set(previous) == set(current) and previous[0] == current[0]
    assert previous[1] != current[1]
    for cap in (1, 2, 8, 70):
        assert enumerate_ids(cap, None) == (current[:cap], True)
    with pytest.raises(ValueError, match="search_strategy"):
        enumerate_ids(8, "unknown")


def test_small_budget_covers_so2_across_distinct_blocks_once():
    from enerzyme.diagnostics.audit.search import compare

    net = build_recipe(repeated_blocks("so2_transport", 3))
    report = explain_rewrites(net, algebra=True, max_variants=8)
    assert report["strategy"] == "coverage" and report["truncated"]
    assert explain_rewrites(net)["strategy"] == "breadth_first"
    for method in ("so2_separate", "so2_packed", "so2_gauss"):
        assert any(c["operations"] == [method] * 3 for c in report["candidates"])
    rows, clipped = compare(net, [4, 8])
    assert clipped and rows[8]["coverage"]["graphs"] == rows[8]["breadth_first"]["graphs"] == 8
    assert rows[8]["coverage"]["joint_sites"] > rows[8]["breadth_first"]["joint_sites"]
    assert not any(
        op.startswith("so2_")
        for c in explain_rewrites(net, search_strategy="coverage")["candidates"] for op in c["operations"]
    )
    with pytest.raises(ValueError, match="search_strategy"):
        FusionPolicy({"format": FORMAT, "records": [], "search_strategy": "unknown"})


def network(spec):
    params = dict(recipe=spec, max_Za=94, cutoff_sr=5.0, dim_embedding=8, num_rbf=5)
    return build_model("recipe", build_params=params, verbose=0).double()


def batch(n=6):
    i, j = torch.where(~torch.eye(n, dtype=torch.bool))
    z = torch.arange(1, n + 1)
    return dict(Ra=torch.rand(n, 3, dtype=torch.double), Za=z, N=[n], idx_i=i, idx_j=j, batch_seg=z * 0)


def step(model, fields):
    model.zero_grad(set_to_none=True)
    with trace_fusions() as events:
        out = model(dict(fields, Ra=fields["Ra"].detach().requires_grad_()))
        (out["E"].square().mean() + out["Fa"].square().mean()).backward()
    return (out["E"], out["Fa"], {k: p.grad for k, p in model.named_parameters()}), events


def measured(event):
    return dict(
        format=FORMAT,
        records=[dict(event, verified=True, plain_ms=[2] * 3, candidate_ms=[1] * 3, first_ms=1)],
    )


@pytest.mark.parametrize("legacy", [False, True])
def test_strategy_replay_and_workspace_shortlist(monkeypatch, legacy):
    from enerzyme.models.mp.recipe.execution import Execution, RecipeSearch

    net, data = network(repeated_blocks("sparse_attention", 2)), batch()
    strategy = "breadth_first" if legacy else "coverage"
    options = dict(algebra=True, max_variants=3)
    fusion.compile_layers(net, policy=FusionPolicy(**options, search_strategy=strategy))
    report = explain_rewrites(net, **options, search_strategy=strategy)
    assert net.layer_plan.recipe_search.describe() == report
    original, rows = step(net, data)
    event = rows[1]
    assert event["workload"]["operations"] == (["sparse_head_dot"] if legacy else ["weighted_sum"] * 2)
    profile = dict(measured(event), **options)
    if not legacy:
        profile["search_strategy"] = strategy
    profile["records"].append(dict(measured(rows[0])["records"][0], verified=False))
    policy = FusionPolicy(json.loads(json.dumps(profile)))
    fusion.compile_layers(net, policy=policy)
    assert net.layer_plan.recipe_search.describe() == report

    workspace, choose = Execution.workspace, RecipeSearch.choose
    tested, selected = [], []

    def count(graph, *args, **kwargs):
        tested.append(graph.key["graph_id"])
        return workspace(graph, *args, **kwargs)

    def record(search, *args, **kwargs):
        winner = choose(search, *args, **kwargs)
        selected.append(winner.key["graph_id"])
        return winner

    monkeypatch.setattr(Execution, "workspace", count)
    monkeypatch.setattr(RecipeSearch, "choose", record)
    result = net(dict(data, Ra=data["Ra"].clone().requires_grad_()))
    assert tested == selected == [event["workload"]["graph_id"]]
    torch.testing.assert_close(result["E"], original[0])
    torch.testing.assert_close(result["Fa"], original[1])
    tested.clear()
    actual, trace = step(net, data)
    assert len(tested) == len(trace) == 3
    assert [e["workload"] for e in trace if e["selected"]] == [event["workload"]]
    torch.testing.assert_close(actual, original)
    # A matching graph ID alone cannot authorize a changed workload.
    net.eval()
    net(dict(data, Ra=data["Ra"].clone().requires_grad_()))
    assert selected[-1] == report["reference"]["graph_id"]


def test_irreps_projection_group_keeps_output_layout_and_local_choices():
    # A direct-sum projection doubles the vector multiplicity. Moving it
    # across the gather must change the layout at the node, not the edge.
    block = dict(
        ops=[
            ["radial", "irreps_affine", "rbf", "Cx0e"],
            ["directional", "mul", "radial", "direction"],
            ["pooled", "sum_receiver", "directional"],
            ["vectors", "add", "pooled", "v"],
            ["atoms", "irreps_pack", "x", "vectors"],
            ["sent", "sender", "atoms"],
            ["mixed", "irreps_affine", "sent", "Cx0e + 2Cx1o"],
            [["scalar", "wide"], "irreps_unpack", "mixed"],
            ["reduced", "sum_receiver", "wide"],
            ["narrow", "linear_no_bias", "reduced", "C"],
            ["invariant", "dot", "narrow", "vectors"],
            ["other", "receiver", "x"],
            ["ordinary", "linear", "other", "C"],
            ["combined", "add", "scalar", "ordinary"],
            ["neighbor", "sum_receiver", "combined"],
            ["next_x", "add", "invariant", "neighbor"],
        ],
        returns=["next_x", "narrow"],
    )
    spec = dict(
        schema=2,
        channels=8,
        num_rbf=5,
        cutoff=5.0,
        vectors=True,
        edge_convention="receiver_i",
        blocks={"a": block, "b": deepcopy(block)},
        schedule=["a", "b"],
    )
    options, truncated = variants(spec)
    # Two ordinary projections remain independently selectable. Both
    # direct-sum projections together add one binary decision.
    assert not truncated and len(options) == 7
    for option in options:
        assert sum(".mixed:" in site for site in option["sites"]) in (0, 2)
    model = network(spec)
    for info in model.recipe_plan["blocks"].values():
        ports = info["program"]["ports"]
        assert ports["_mixed"] == {**ports["mixed"], "domain": "node"}
        assert ports["_mixed"]["irrep"] == "irreps:8x0e+16x1o"

    data = batch(5)
    fusion.compile_layers(model, policy=FusionPolicy())
    reference, trace = step(model, data)
    assert len(trace) == len(options)
    for event in trace:
        fusion.compile_layers(model, policy=FusionPolicy(measured(event)))
        actual, events = step(model, data)
        assert [e["workload"] for e in events if e["selected"]] == [event["workload"]]
        torch.testing.assert_close(actual, reference, rtol=1e-8, atol=1e-9)


def test_reciprocal_recipe_execution_is_measured_and_rechecked():
    from enerzyme.models.mp.nn.radial_projection import reciprocal_projection_bytes

    spec = recipe("scalar")
    spec["blocks"]["other"] = deepcopy(spec["blocks"]["filter"])
    spec["schedule"] = ["filter", "other", "filter"]
    net, fields = network(spec), batch()
    fusion.compile_layers(net, policy=FusionPolicy(algebra=True))
    reference, events = step(net, fields)
    rule = "reciprocal_projection"
    candidate, = [e for e in events if rule in e["workload"]["operations"]]
    ordinary = events[0]
    assert candidate["workload"]["sites"] == ["rbf:" + rule]
    assert candidate["workload"]["graph_id"] != ordinary["workload"]["graph_id"]
    rbf = fields["Ra"].new_empty(len(fields["idx_i"]), 5)
    workspace = reciprocal_projection_bytes(rbf, 16, bias=True)
    assert candidate["workspace_bytes"] == workspace
    profile = dict(measured(candidate), algebra=True, max_variants=2)
    fusion.compile_layers(net, policy=FusionPolicy(profile))
    actual, events = step(net, fields)
    torch.testing.assert_close(actual, reference)
    assert [e["workload"] for e in events if e["selected"]] == [candidate["workload"]]

    # Preserve shape but replace one edge with a duplicate. The profile
    # still matches the workload, but the reverse-pair bijection no longer holds.
    changed = dict(fields, idx_j=fields["idx_j"].clone())
    changed["idx_j"][0] = changed["idx_j"][1]
    guarded, events = step(net, changed)
    assert not any(e["selected"] for e in events)
    fusion.compile_layers(net, policy=FusionPolicy(profile, workspace_bytes=workspace - 1))
    _, events = step(net, fields)
    assert not any(e["selected"] for e in events)
    fusion.compile_layers(net, policy=FusionPolicy(algebra=False))
    expected, events = step(net, changed)
    torch.testing.assert_close(guarded, expected)
    assert all(rule not in e["workload"]["operations"] for e in events)


def test_global_decision_and_atomic_projection_group(monkeypatch):
    spec = recipe("scalar")
    spec["blocks"]["other"] = deepcopy(spec["blocks"]["filter"])
    spec["schedule"] = ["filter", "other", "filter"]
    data = batch()
    net = network(spec)
    keys = list(net.state_dict())
    before = torch.random.get_rng_state()
    fusion.compile_layers(net, policy=FusionPolicy())
    torch.testing.assert_close(before, torch.random.get_rng_state())
    assert keys == list(net.state_dict())
    search = net.layer_plan.recipe_search
    assert explain_rewrites(net) == search.describe()
    assert len(search.candidates) == 7
    assert search.reference.blocks[1] is search.candidates[1].blocks[1]
    for graph in (search.reference, *search.candidates):
        for code in graph.blocks:
            for fn in (code.radial, code.fn):
                if fn is not None:
                    assert not list(fn.parameters()) and not list(fn.buffers())
    ref, events = step(net, data)
    assert len(events) == 7
    assert events[0]["workload"]["sites"] == [
        "filter.s:gather_weighted_sum",
        "other.s:gather_weighted_sum",
        "rbf:radial_projection",
    ]
    winner = next(
        e
        for e in events
        if e["workload"]["sites"]
        == [
            "other.s:gather_weighted_sum",
            "rbf:radial_projection",
        ]
    )
    assert winner["workspace_bytes"] == (2 * 8 * (5 + 1 + 30)) * 8
    profile = measured(winner)
    fusion.compile_layers(net, policy=FusionPolicy(profile))
    loaded = deepcopy(net)
    loaded.load_state_dict(net.state_dict(), strict=True)
    actual, events = step(loaded, data)
    torch.testing.assert_close(actual, ref)
    assert [e["workload"] for e in events if e["selected"]] == [winner["workload"]]
    fusion.compile_layers(net, policy=FusionPolicy(profile, workspace_bytes=1))
    _, events = step(net, data)
    assert not any(e["selected"] for e in events)
    monkeypatch.setattr(fusion, "project_radial_group", lambda *args, **kwargs: None)
    fallback, events = step(loaded, data)
    torch.testing.assert_close(fallback, ref, rtol=0, atol=0)
    assert not any(e["selected"] for e in events)
    assert any(e["reason"] == "backend declined" for e in events)


@pytest.mark.parametrize(
    "name,count", [("hybrid", 3), ("sparse_attention", 5), ("so2_transport", 2), ("angular", 1)]
)
def test_borrowed_graph_training_and_checkpoint(name, count):
    spec, data = recipe(name), batch()
    net = network(spec)
    fusion.compile_layers(net, policy=FusionPolicy())
    original, trace = step(net, data)
    assert len(trace) == count
    for event in trace:
        fusion.compile_layers(net, policy=FusionPolicy(measured(event)))
        actual, events = step(net, data)
        assert [e["workload"] for e in events if e["selected"]] == [event["workload"]]
        torch.testing.assert_close(actual, original, rtol=1e-8, atol=1e-9)


def test_replay_cap_and_rejection_on_changed_training_inputs():
    spec = recipe("hybrid")
    net, data = network(spec), batch()
    report = calibrate_layers(net, data, max_variants=1, repeats=3, reference="float64")
    assert report["max_variants"] == 1 and report["search"]["truncated"]
    (row,) = report["records"]
    assert row["errors"]["vs_native"]["gradients_elementwise"] < 1e-8
    assert report["reference_repeat_errors"]["gradients_elementwise"] == 0
    row.pop("confirmation", None)
    row.update(plain_ms=[2] * 3, candidate_ms=[1] * 3, first_ms=1)
    fusion.compile_layers(net, policy=FusionPolicy(json.loads(json.dumps(report))))
    result, (event,) = step(net, data)
    assert event["selected"]
    seen = []
    layer = net.blocks[0].fn.op_context
    with layer.register_forward_pre_hook(lambda _, args: seen.append(len(args[0]))):
        hooked, events = step(net, data)
    assert seen == [30, 30] and not any(e["selected"] for e in events)
    torch.testing.assert_close(hooked, result)
    layer.weight.requires_grad_(False)
    _, (event,) = step(net, data)
    assert not event["selected"] and event["reason"] == "unmeasured workload"


@pytest.mark.parametrize("limit", [True, -1, 0, 1.5, 129])
def test_variant_limit(limit):
    with pytest.raises(ValueError, match="max_variants"):
        FusionPolicy(max_variants=limit)


def test_unstable_reference_never_provides_timing_evidence(monkeypatch):
    from enerzyme.models.mp import calibration

    net = network(recipe("hybrid"))
    compare = calibration._compare
    calls = []

    def noisy_reference(a, b, tolerance, *, elementwise=False):
        calls.append(elementwise)
        if len(calls) == 1:
            return False, {"gradients_elementwise": tolerance * 2}
        return compare(a, b, tolerance, elementwise=elementwise)

    monkeypatch.setattr(calibration, "_compare", noisy_reference)
    report = calibrate_layers(net, batch(), repeats=3)
    assert not report["reference_repeat_verified"] and not report["records"]
    assert len(report["skipped"]) == 3
    assert all(row["reason"] == "unstable reference" for row in report["skipped"])


def test_policy_and_code_serialization(tmp_path):
    net, data = network(recipe("species_filter")), batch(11)
    fusion.compile_layers(net, policy=FusionPolicy())
    ref, events = step(net, data)
    path = tmp_path / "plan.pt"
    fusion.compile_layers(net, policy=FusionPolicy(measured(events[0])))
    torch.save(net.layer_plan, path)
    target = network(net.recipe_spec)
    target.load_state_dict(net.state_dict(), strict=True)
    target.layer_plan = torch.load(path, weights_only=False)
    actual, trace = step(target, data)
    assert trace[0]["selected"]
    torch.testing.assert_close(actual, ref)
