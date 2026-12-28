"""Transferring node rewrites and measured kernels to other neighbor counts."""

import pytest
import torch

from enerzyme.models.mp.fusion_cost import FORMAT, FusionPolicy
from enerzyme.diagnostics.harness import build, make_batch, random_molecules, recipe_pipeline
from ..recipes.test_recipe_body_order import CONFIG, _step


def measured(event, saving=1.0):
    timings = dict(plain_ms=[4.0] * 6, candidate_ms=[4.0 - saving] * 6)
    return dict(
        event,
        **timings,
        verified=True,
        first_ms=3.0,
        comparisons=7,
        confirmation=timings,
    )


def policy(*records, skipped=(), **kwargs):
    return FusionPolicy(
        dict(format=FORMAT, algebra=True, records=list(records), skipped=list(skipped)),
        **kwargs,
    )


def event(edges, **kwargs):
    key = dict(
        rule="recipe_contractions",
        graph_id="cg",
        program="model",
        nodes=8,
        training=False,
        layout=[[edges, 0], [edges, 0]],
        shape=[edges, 4],
        stride=[4, 1],
        trainable=[True],
    )
    return dict(target={"cpu": "cpu"}, workload={**key, **kwargs})


def decide(active, destination=None, *, workspace=0):
    return active.decide(
        {"cpu": "cpu"},
        (destination or event(26))["workload"],
        workspace,
        node_local=True,
    )


def test_trace_prices_startup_without_changing_admission_or_ranking():
    from types import SimpleNamespace
    from enerzyme.models.mp.fusion_cost import declined, trace_fusions

    model = torch.nn.Module()
    model.test_mode = False
    model.layer_plan = SimpleNamespace(signature="test")
    variants = [(name, dict(graph_id=name, operations=[name]), 0) for name in ("a", "b")]

    def select(p, n):
        return p.select(model, "recipe_contractions", torch.empty(n, 4), variants,
                        nodes=8, layout=[[n, 0]], edge_kernels=("a", "b"))

    def records(n, first, second):
        with trace_fusions() as traces:
            select(policy(), n)
        return [dict(measured(row, saving), first_ms=4 - saving + startup)
                for row, (saving, startup) in zip(traces, (first, second), strict=True)]

    # At 10 calls graph b pays 1.5 ms per call at the low endpoint.
    # Its worse warm saving is at the high endpoint. The minima differ.
    low = records(10, (1., 0.), (2., 15.))
    high = records(20, (1.5, 0.), (1.25, 0.))
    profile = dict(format=FORMAT, algebra=True, interpolate_edges=True, records=low + high)
    active = FusionPolicy(profile, expected_calls=10)
    for n, warm in ((10, 2.), (15, 1.25)):
        assert select(active, n) == "a"
        with trace_fusions() as rows:
            assert select(active, n) == "a"
            selected, rejected = rows
            assert rejected["reason"] == "another variant saves more"
            assert selected["startup_alternative"] == dict(
                graph_id="b", operations=["b"], expected_calls=10, selected_net_saving_ms=1.,
                alternative_net_saving_ms=.5, selected_warm_saving_ms=1., alternative_warm_saving_ms=warm)
            declined("recipe_contractions")
            assert not selected["selected"] and "startup_alternative" not in selected

    # A vetoed graph, a warm tie or a different priority tier is never
    # advertised as an alternative. Long deployments can select b outright.
    for calls, rows, chosen in (
        (7, low + high, "a"),
        (100, low + high, "b"),
        (10, low + records(20, (1.5, 0.), (1., 0.)), "a"),
        (100, [*low, *high, records(15, (.25, 0.), (1., 0.))[0]], "a"),
    ):
        with trace_fusions(include_unmeasured=False) as events:
            p = FusionPolicy(dict(profile, records=rows), expected_calls=calls)
            assert select(p, 15) == chosen
            assert not any("startup_alternative" in e for e in events)


def test_row_screen_is_conservative_for_audits_and_node_transfers():
    from types import SimpleNamespace
    from enerzyme.models.mp.fusion_cost import trace_fusions

    first, last = measured(event(8)), measured(event(12))
    p = FusionPolicy(dict(format=FORMAT, algebra=True, interpolate_edges=True, records=[first, last]))
    graphs = p.recipe_graph_ids("model")
    assert graphs == {"cg"}
    candidate = SimpleNamespace(node_local=False, key=dict(graph_id="cg"))

    def possible(n):
        return p.may_match_rows(graphs, torch.empty(n, 4), [candidate])

    assert [possible(n) for n in (7, 8, 10, 12, 13)] == [False, True, True, True, False]
    with trace_fusions(include_unmeasured=False):
        assert possible(7)
    p.interpolate_edges = False
    assert not possible(10) and possible(12)
    candidate.node_local = True
    assert possible(13)
    p.keep_recipe = True
    assert not possible(13)
    p._trial = event(15)["workload"]
    assert possible(15)


def test_row_screen_does_not_join_endpoints_from_unrelated_graphs():
    records = [measured(event(8)), measured(event(12, graph_id="cg2"))]
    p = FusionPolicy(dict(format=FORMAT, algebra=True, interpolate_edges=True, records=records))
    assert not p.may_match_rows(p.recipe_graph_ids("model"), torch.empty(10, 4), [])


def test_angular_transfer_requires_joint_brackets_and_a_fixed_receiver_width():
    def graph(edges, paths, degree=6):
        return event(edges, angular_degree=degree, layout=[[edges, paths]] * 2, operations=["angular_bmm"])

    low, high = measured(graph(24, 90)), measured(graph(28, 110))
    policy = FusionPolicy(dict(format=FORMAT, algebra=True, interpolate_edges=True, records=[low, high]))

    def trial(*args, live=True):
        return policy.decide(low["target"], graph(*args)["workload"], 0, edge_kernel=live)

    ok, reason, cost = trial(26, 100)
    assert ok and reason == "between measured edge and triplet counts"
    assert cost.source_edges == (24, 28) and cost.source_triplets == (90, 110)
    assert not trial(26, 100, live=False)[0]
    for outside in ((26, 100, 7), (26, 100, 5), (26, 110), (28, 100), (26, 88), (26, 130)):
        assert not trial(*outside)[0]


def test_edge_kernels_require_live_eligibility_and_confirmed_measurements_on_both_sides():
    low = measured(event(24), .5)
    high = measured(event(28))

    def trial(*records, edges=26, live=True, enabled=True, skipped=(), **changes):
        profile = dict(format=FORMAT, algebra=True, interpolate_edges=enabled, records=list(records),
                       skipped=list(skipped))
        active = FusionPolicy(profile)
        return active.decide(low["target"], event(edges, **changes)["workload"], 0, edge_kernel=live)

    ok, reason, cost = trial(low, high)
    assert ok and reason == "between measured edge counts"
    assert cost.source_edges == (24, 28) and cost.saving_ms == .5
    assert trial(low, high, edges=28)[1] == "measured saving"
    assert not trial(low, high, enabled=False)[0]
    assert not trial(low, high, live=False)[0]
    assert not trial(low, high, edges=22)[0]
    assert not trial(low, high, edges=29)[0]
    assert not trial(low, high, nodes=7)[0]
    assert not trial(low, high, layout=[[26, 1], [26, 0]])[0]
    assert not trial(low, high, trainable=[False])[0]
    assert not trial(low, dict(high, verified=False))[0]
    assert not trial(low, dict(high, target={"device": "other"}))[0]
    assert not trial(low, high, high)[0]
    assert not trial(low, high, skipped=[dict(event(27), reason="unstable")])[0]
    assert not trial(low, dict(high, peak_extra_bytes=2**30))[0]


def test_node_replay_requires_strict_guards_and_independent_confirmation():
    source = measured(event(28))
    active = policy(source)
    assert decide(active)[:2] == (True, "measured node saving")
    assert not active.decide(source["target"], event(26)["workload"], 0)[0]
    assert not active.decide(
        {"cpu": "other"}, event(26)["workload"], 0, node_local=True
    )[0]
    for changed in (
        dict(nodes=9),
        dict(training=True),
        dict(trainable=[False]),
        dict(program="other"),
        dict(graph_id="other"),
        dict(stride=[1, 26]),
        dict(shape=[26, 5]),
        dict(layout=[[26, 0]]),
        dict(layout=[[26, 1], [26, 0]]),
        dict(layout=[[26, 0], [25, 0]]),
        dict(slot_shape=[4, 8]),
    ):
        assert not decide(active, event(26, **changed))[0]
    assert not decide(active, event(0))[0]
    assert not decide(policy(measured(event(0))))[0]
    assert not decide(
        policy(measured(event(28, slot_shape=[4, 8]))), event(26, slot_shape=[4, 8])
    )[0]
    assert decide(policy(dict(source, first_ms=200.0)))[1] == "startup cost"
    assert (
        decide(policy(dict(source, peak_extra_bytes=17), workspace_bytes=16))[1]
        == "measured memory budget"
    )
    assert (
        decide(policy(source, workspace_bytes=16), workspace=17)[1]
        == "workspace budget"
    )
    unconfirmed = {
        k: v for k, v in source.items() if k not in ("confirmation", "comparisons")
    }
    assert decide(policy(unconfirmed))[1] == "unconfirmed node saving"
    active._trial = source["workload"]
    assert decide(active)[:2] == (False, "calibration")


def test_node_replay_prioritizes_exact_evidence_and_checks_all_sources():
    source = measured(event(28))
    another = measured(event(24), saving=0.5)
    exact = measured(event(26))
    result = decide(policy(source, another))
    assert result[2].source_edges == (24, 28)
    assert result[2].saving_ms == 0.5
    assert decide(policy(source, source))[1] == "ambiguous measurements"
    assert (
        decide(policy(source, dict(another, verified=False)))[1] == "validation failed"
    )
    assert (
        decide(policy(source, measured(event(24), saving=-1)))[1]
        == "no consistent saving"
    )
    assert (
        decide(policy(source, skipped=[dict(event(24), reason="unstable reference")]))[
            1
        ]
        == "unstable reference"
    )
    assert decide(policy(source, dict(exact, verified=False)))[1] == "validation failed"
    assert (
        decide(policy(source, skipped=[dict(event(26), reason="backend declined")]))[1]
        == "backend declined"
    )
    assert decide(policy(source, exact))[1] == "measured saving"


@pytest.mark.parametrize(
    "name, node_ops, edge_op",
    [
        ("grace", ["exchange_cg", "shared_cg"], "degree_modulate_sum"),
        ("mace", ["indexed_contraction"] * 2, "scalar_tp_sum"),
    ],
)
def test_actual_training_graph_reuses_only_proven_node_rewrites(
    name, node_ops, edge_op
):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(43)
        model = build(
            "recipe", *recipe_pipeline(CONFIG / f"recipe_{name}.yaml")
        ).double()
    # Vary the neighborhood without changing the structure count seen by the head.
    a, b, single = [
        make_batch(random_molecules(31, sizes), torch.double) for sizes in ([3, 6], [4, 5], [9])
    ]
    _, events = _step(model, a, torch.double, policy())
    expected, live = _step(model, b, torch.double, policy())

    def find(rows, ops):
        return next(
            e for e in rows if sorted(e["workload"]["operations"]) == sorted(ops)
        )

    node = find(events, node_ops)
    edge = find(events, [edge_op, *node_ops])
    prior = node["workload"]["shape"][0]
    assert prior != find(live, node_ops)["workload"]["shape"][0]
    # A graph containing one edge edit would pay off more at the source.
    assert node["node_local"] and not edge["node_local"]
    # Changing the profile metadata cannot authorize a mixed-domain graph.
    calibrated = policy(dict(measured(edge, 3), node_local=True), measured(node))
    actual, rows = _step(model, b, torch.double, calibrated)
    torch.testing.assert_close(actual, expected, atol=1e-9, rtol=1e-9)
    (selected,) = [e for e in rows if e["selected"]]
    assert selected["source_edges"] == [prior]
    assert selected["workload"] == find(live, node_ops)["workload"]
    assert find(rows, [edge_op, *node_ops])["reason"] == "unmeasured workload"
    # Also exercise the optimized shortlist outside trace_fusions().
    model.zero_grad(set_to_none=True)
    out = model(dict(b, Ra=b["Ra"].detach().requires_grad_()))
    torch.testing.assert_close(out["Fa"], expected[0]["Fa"], atol=1e-9, rtol=1e-9)
    local = find(live, [edge_op, *node_ops])
    _, traces = _step(
        model, b, torch.double, policy(measured(node, 3), measured(local))
    )
    assert [e["workload"] for e in traces if e["selected"]] == [local["workload"]]
    assert find(traces, node_ops)["reason"] == "exact workload preferred"
    _, different = _step(model, single, torch.double, calibrated)
    assert find(different, node_ops)["workload"]["structures"] == 1
    assert not any(e["selected"] for e in different)


def test_retained_radial_control_needs_two_endpoints_for_a_node_edit():
    from enerzyme.models.presets import default_params

    params, layers = default_params("et")
    net = build("et", layers, dict(params, block_backend="recipe")).double()
    fit = dict(format=FORMAT, algebra=True, keep_recipe=True, keep_projections=True, max_variants=8)
    empty = FusionPolicy(dict(fit, records=[]))

    def trial(sizes, active=empty):
        batch = make_batch(random_molecules(34, sizes), torch.double)
        _, rows = _step(net, batch, torch.double, active)
        return next(e for e in rows if set(e["workload"].get("operations", ())) == {"parallel_linear"})

    low, high = trial([4, 5]), trial([2, 7])
    assert low["edge_kernel"] and not low["node_local"]
    one = FusionPolicy(dict(fit, records=[dict(measured(low), node_local=True)]))
    assert trial([4, 5], one)["reason"] == "measured saving"
    assert not trial([3, 6], one)["selected"]
    both = FusionPolicy(dict(fit, interpolate_edges=True, records=[measured(low), measured(high)]))
    row = trial([3, 6], both)
    assert row["selected"] and row["reason"] == "between measured edge counts"


def test_projection_with_edge_weights_requires_bracketing_and_excludes_mixed_graphs():
    source = CONFIG / "recipes/weighted_paths.yaml"
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(241)
        net = build("recipe", *recipe_pipeline(source)).double()
    # All pairs inside the radius. Each geometry has six nodes.
    def batch(sizes):
        data = make_batch(random_molecules(19, sizes), torch.double)
        data["Ra"] = (data["Ra"].detach() * .25).requires_grad_()
        return data

    def find(rows):
        return next(r for r in rows if r["workload"].get("operations") == ["project_uvu"])

    def run(sizes, profile=None):
        return _step(net, batch(sizes), torch.double, FusionPolicy(profile, algebra=True))

    lo, hi, single = [run(sizes)[1] for sizes in ([3, 3], [1, 5], [6])]
    reference, middle = run([2, 4])
    assert all(find(rows)["edge_kernel"] for rows in (lo, middle, hi))
    assert [find(rows)["workload"]["shape"][0] for rows in (lo, middle, hi)] == [12, 14, 20]
    mixed = [r for r in lo if "degree_modulate_sum" in r["workload"].get("operations", ())]
    assert mixed and all(not r.get("edge_kernel") for r in mixed)
    endpoints = [measured(find(rows)) for rows in (lo, hi)]
    profile = dict(format=FORMAT, algebra=True, interpolate_edges=True, records=endpoints, skipped=[])
    actual, events = run([2, 4], profile)
    assert find(events)["selected"] and find(events)["source_edges"] == [12, 20]
    torch.testing.assert_close(actual, reference)
    # A high endpoint from a single structure does not bracket a two-structure batch.
    profile["records"] = [endpoints[0], measured(find(single))]
    assert not find(run([2, 4], profile)[1])["selected"]
    profile["records"] = endpoints[:1]
    assert not find(run([2, 4], profile)[1])["selected"]
