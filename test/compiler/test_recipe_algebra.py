"""Checks of order-level rewrites, calibration and periodic derivative signatures."""

from pathlib import Path

import pytest
import torch

from enerzyme.models.ff import build_model
from enerzyme.models.mp.calibration import _stress, calibrate_layers
from enerzyme.models.mp.fusion import compile_layers
from enerzyme.models.mp.fusion_cost import FORMAT, FusionPolicy, estimate, trace_fusions
from enerzyme.models.mp.recipe import build_recipe, check_recipe, explain_rewrites, load_recipe
from enerzyme.models.mp.recipe.search import enumerate_rewrites


def spec_for(name):
    spec = load_recipe(Path(__file__).parents[2] / "enerzyme/config/recipes" / f"{name}.yaml")
    spec.update(channels=4, num_rbf=5)
    return spec


def model_for(spec):
    args = dict(recipe=spec, dim_embedding=4, num_rbf=5, cutoff_sr=5.0, max_Za=94)
    return build_model("recipe", build_params=args, verbose=0).double()


def batch():
    n = 5
    i, j = torch.where(~torch.eye(n, dtype=torch.bool))
    z = torch.arange(1, n + 1)
    return dict(Ra=torch.rand(n, 3, dtype=torch.double), Za=z, N=[n], idx_i=i, idx_j=j, batch_seg=z * 0)


@pytest.fixture(autouse=True)
def seed():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(921)
        yield


def step(net, data):
    net.zero_grad(set_to_none=True)
    with trace_fusions() as rows:
        out = net(dict(data, Ra=data["Ra"].clone().requires_grad_()))
        (out["E"].square().mean() + out["Fa"].square().mean()).backward()
    return (out["E"], out["Fa"], {k: p.grad for k, p in net.named_parameters()}), rows


def profile(event, cap=64):
    row = dict(event, verified=True, plain_ms=[2.0] * 3, candidate_ms=[1.0] * 3, first_ms=1.0)
    return dict(format=FORMAT, records=[row], max_variants=cap, algebra=True)


@pytest.mark.parametrize("name", ["cluster_correlation", "alignment_attention", "cartesian_correlation"])
def test_invariant_energy_and_covariant_forces(name):
    net = model_for(spec_for(name))
    data = batch()
    (energy, force, grads), _ = step(net, data)
    assert force.norm() > 0
    transform = torch.tensor([[0., -0.8, 0.6], [0., 0.6, 0.8], [1., 0., 0.]], dtype=torch.double)
    (moved, rotated, other), _ = step(net, dict(data, Ra=data["Ra"] @ transform))
    torch.testing.assert_close(moved, energy)
    torch.testing.assert_close(rotated, force @ transform)
    torch.testing.assert_close(other, grads)


def test_expansion_is_optional_and_bounded():
    spec = spec_for("so2_transport")
    net = build_recipe(spec)
    assert len(explain_rewrites(net)["candidates"]) == 2
    report = explain_rewrites(net, algebra=True, max_variants=64)
    assert len(report["candidates"]) == 47 and not report["truncated"]
    assert len(set(x["graph_id"] for x in report["candidates"])) == 47
    assert explain_rewrites(net, algebra=True, max_variants=8)["candidates"] == report["candidates"][:8]
    assert all(sum(r.startswith("so2_") for r in g["operations"]) <= 1 for g in report["candidates"])
    assert not any(
        r.startswith("so2_")
        for g in explain_rewrites(build_recipe(spec, fuse_edges=False), algebra=True)["candidates"]
        for r in g["operations"]
    )
    with pytest.raises(ValueError, match="algebra"):
        FusionPolicy(algebra=1)
    # Even before an exhaustive traversal, cover SO(2) on the static plan.
    report = explain_rewrites(build_recipe(spec_for("equivariant_attention")), algebra=True, max_variants=24)
    assert report["truncated"]
    assert any({"rotated_sum", "so2_gauss"} <= set(c["operations"]) for c in report["candidates"])


@pytest.mark.parametrize("preset", [None, "et", "visnet"])
def test_parallel_linear_replays_with_live_weights_and_force_loss(preset):
    if preset is None:
        net = model_for(spec_for("sparse_attention"))
    else:
        net = build_model(preset, build_params={"block_backend": "recipe"}, verbose=0).double()
    data = batch()
    compile_layers(net, policy=FusionPolicy(algebra=True))
    reference, events = step(net, data)
    selected = next(e for e in events if "parallel_linear" in e["workload"]["operations"])
    compile_layers(net, policy=FusionPolicy(profile(selected)))
    actual, trace = step(net, data)
    assert any(e["selected"] for e in trace)
    torch.testing.assert_close(actual, reference, rtol=1e-8, atol=1e-9)


def test_scaled_transport_replays_with_the_supplied_frame_direction():
    params = load_recipe(Path(__file__).parents[2] / "enerzyme/config/recipe_leftnet.yaml")["Modelhub"][
        "internal_FFs"
    ]["FF01"]["build_params"]
    spec = dict(params["recipe"], channels=4, num_rbf=5, cutoff=5.0)
    # A noticeable damping distinguishes this axis from the ordinary unit direction.
    spec["local_frame"]["eps"] = 0.1
    spec["schedule"] = ["environment", "layer0", "layer1"]
    spec["blocks"] = {key: spec["blocks"][key] for key in spec["schedule"]}
    net, data = model_for(spec), batch()
    op = "scaled_transport_sum"
    assert all(op not in a["operations"] for a in explain_rewrites(net)["candidates"])
    compile_layers(net, policy=FusionPolicy(algebra=True))
    reference, events = step(net, data)
    selected = next(e for e in events if e["workload"]["operations"].count(op) == 2)
    compile_layers(net, policy=FusionPolicy(profile(selected)))
    actual, trace = step(net, data)
    assert [e["workload"] for e in trace if e["selected"]] == [selected["workload"]]
    torch.testing.assert_close(actual, reference, rtol=1e-9, atol=1e-10)
    block = spec["blocks"]["layer0"]
    block["ops"].extend([["observed", "sum_sender", "scaled"], ["final_v", "add", "observed", "v2"]])
    block["returns"]["v"] = "final_v"
    report = explain_rewrites(model_for(spec), algebra=True)
    assert all("layer0.dv:" + op not in row["sites"] for row in report["candidates"])


def commuting_spec(mmax):
    spec = spec_for("so2_bottleneck")
    spec["sphere"]["mmax"] = mmax
    return spec


@pytest.mark.parametrize("mmax", [0, 1, 2])
def test_commuting_biased_projections_and_gates_on_rectangular_frames(mmax):
    spec = commuting_spec(mmax)
    net, data = model_for(spec), batch()
    for layer in (net.blocks[0].fn.op_wide, net.blocks[0].fn.op_value):
        with torch.no_grad():
            layer.bias.uniform_(0.1, 0.7)
    check = compile_layers(net, policy=FusionPolicy(algebra=True, max_variants=128))
    reference, events = step(check, data)
    assert all("local_degrees" not in k for k in net.state_dict())
    candidates = [
        e
        for e in events
        if e["workload"]["operations"].count("rotate_before_map") == 2
        and {"map_before_inverse", "weighted_inverse_sum"} <= set(e["workload"]["operations"])
    ]
    assert len(candidates) == (4 if mmax else 1)
    for e in candidates:
        compile_layers(net, policy=FusionPolicy(profile(e, 128)))
        actual, trace = step(net, data)
        assert [x["workload"] for x in trace if x["selected"]] == [e["workload"]]
        torch.testing.assert_close(actual, reference, rtol=1e-8, atol=1e-9)
    assert net.blocks[0].fn.op_wide.local_degrees.numel() == (3, 7, 9)[mmax]
    observed = []
    with net.blocks[0].fn.op_wide.register_forward_hook(lambda m, args, y: observed.append(y.shape)):
        hooked, trace = step(net, data)
    assert observed == [(20, 9, 8)] * 2 and not any(r["selected"] for r in trace)
    torch.testing.assert_close(hooked, reference)


def test_intermediate_reads_bar_retyping():
    spec = commuting_spec(1)
    block = spec["blocks"]["transport"]
    block["ops"][-1:] = [
        ["extra", "add", "wide", "world"],
        ["edge_x", "degree", "extra", 0],
        ["emb", "linear", "edge_x", "C"],
        ["next_x", "sum_receiver", "emb"],
    ]
    _, programs = check_recipe(spec)
    _, candidates, truncated = enumerate_rewrites(
        programs, fuse_edges=True, projections=False, max_variants=64, algebra=True
    )
    assert not truncated and candidates
    assert all(
        not ({"map_before_inverse", "rotate_before_map"} & set(c.describe()["operations"])) for c in candidates
    )


def test_cost_index_keeps_full_key_and_ambiguity_checks():
    model = model_for(spec_for("so2_transport"))
    data = batch()
    compile_layers(model, policy=FusionPolicy(algebra=True, max_variants=12))
    _, events = step(model, data)
    event = next(e for e in events if e["workload"]["operations"] == ["so2_gauss"])
    assert event["workspace_bytes"] > 0
    config = profile(event, 12)
    policy = FusionPolicy(config)
    target, key = event["target"], event["workload"]
    assert policy.decide(target, key, 0)[0]
    assert policy.decide(target, dict(key, nodes=1024), 0)[1] == "unmeasured workload"
    assert policy.decide(dict(target, threads=1024), key, 0)[1] == "target mismatch"
    config["records"] *= 2
    assert FusionPolicy(config).decide(target, key, 0)[1] == "ambiguous measurements"
    config["skipped"] = [dict(event, reason="validation failed")]
    assert FusionPolicy(config).decide(target, key, 0)[1] == "validation failed"


def test_search_wide_win_screen_and_roundtrip():
    event = dict(target={}, workload=dict(rule="recipe_contractions", graph_id="test"))
    config = profile(event)
    row = config["records"][0]
    row.update(
        plain_ms=[2.0] * 6,
        candidate_ms=[1.0] * 6,
        confirmation={"plain_ms": [2.0] * 6, "candidate_ms": [1.0] * 5 + [2.5]},
    )
    # Eleven out of twelve pairs can be convincing for a single graph.
    # With 47 comparisons this would be too easy to find by chance.
    assert estimate(row, comparisons=1).break_even_calls == 1
    config["search"] = dict(candidates=[{}] * 47)
    policy = FusionPolicy(config)
    ok, reason, cost = policy.decide({}, event["workload"], 0)
    assert not ok and reason == "inconclusive after graph search"
    assert cost.adjusted_tail == pytest.approx(47 * 13 / 4096)
    row["confirmation"]["candidate_ms"][-1] = 1.0
    assert FusionPolicy(config).decide({}, event["workload"], 0)[0]
    del row["confirmation"]
    assert not FusionPolicy(config).decide({}, event["workload"], 0)[0]


def test_combined_calibration_keeps_each_search_size():
    config = dict(format=FORMAT, records=[], searches={}, algebra=True)
    for name, count in (("equiformer_v2", 12), ("dpa4", 3)):
        workload = dict(rule="recipe_contractions", architecture=name, graph_id="same")
        config["searches"][name] = dict(search=dict(candidates=[{}] * count))
        config["records"].append(dict(
            workload=workload, target={}, verified=True, first_ms=1.0,
            plain_ms=[2.0] * 3, candidate_ms=[1.0] * 3,
            confirmation=dict(plain_ms=[2.0] * 3, candidate_ms=[1.0] * 3),
        ))
    policy = FusionPolicy(config)
    for row, count in zip(config["records"], (12, 3)):
        ok, _, cost = policy.decide({}, row["workload"], 0)
        assert cost.adjusted_tail == pytest.approx(count / 64)
        assert ok == (count == 3)


def test_short_calibration_can_confirm_an_algebra_graph(monkeypatch):
    from enerzyme.models.mp import calibration

    # Elapsed times are fixed here so that at least one confirmation is required.
    from enerzyme.models.mp.recipe.execution import RecipeSearch

    real = RecipeSearch.choose
    clock = [0.0]

    def choose(search, *args, **kw):
        result = real(search, *args, **kw)
        clock[0] += 0.002 if result is search.reference else 0.001
        return result

    monkeypatch.setattr(calibration, "perf_counter", lambda: clock[0])
    monkeypatch.setattr(RecipeSearch, "choose", choose)
    net = model_for(spec_for("so2_transport"))
    report = calibrate_layers(net, batch(), repeats=3, max_variants=4, algebra=True)
    assert report["algebra"] and report["search"]["truncated"]
    assert len(report["records"]) == 4
    for row in report["records"]:
        assert len(row["confirmation"]["plain_ms"]) == 4
        assert row["comparisons"] == 4 and row["adjusted_tail"] == 4 / 128
    assert FusionPolicy(report).algebra

    # A tight search can still confirm a winner. Pruning three others
    # must not reduce the comparisons used in the sign test.
    limited = calibrate_layers(net, batch(), repeats=3, max_variants=4, algebra=True, max_search_calls=16)
    winner, = limited["records"]
    assert winner["comparisons"] == 4 and winner["adjusted_tail"] == 4 / 128
    assert len(winner["confirmation"]["plain_ms"]) == 4
    assert limited["search_budget"]["skipped"] == 3
    stop = limited["search_budget"]["stop"]
    assert stop["pending_ms"] > 0 and stop["reference_steps"] == 4
    assert stop["elapsed_ms"] + stop["pending_ms"] > (16 - 4) * limited["search_budget"]["plain_ms"]
    assert len(limited["search"]["candidates"]) == 4
    assert FusionPolicy(limited).records

    # Only edge-transferable workloads are needed from the second graph.
    # Preserve its control even when there is no new timing to retain.
    report = calibrate_layers(net, batch(), repeats=3, max_variants=4, algebra=True,
                              max_search_calls=32, edge_batch=batch())
    assert report["edge_controls"]["reference_repeat_verified"]
    assert report["edge_controls"]["search_budget"]["calls"] == report["search_budget"]["calls"] == 16

    # Losing on a strict prefix puts evidence only in skipped. A partial
    # chart with a few lucky wins can never be replayed as a measurement.
    def slower(search, *args, **kw):
        result = real(search, *args, **kw)
        clock[0] += 0.002 if result is search.reference else 0.003
        return result

    monkeypatch.setattr(RecipeSearch, "choose", slower)
    complete = calibrate_layers(net, batch(), repeats=3, max_variants=4, algebra=True)
    assert not complete["skipped"] and len(complete["records"]) == 4
    assert all(len(r["plain_ms"]) == 3 and r["break_even_calls"] is None for r in complete["records"])
    lost = calibrate_layers(net, batch(), repeats=8, max_variants=4, algebra=True, max_search_calls=1000)
    assert not lost["records"] and not FusionPolicy(lost).records
    assert len(lost["skipped"]) == 4
    for row in lost["skipped"]:
        prefix = row["eliminated"]
        assert row["reason"] == "timing screen" and prefix["comparisons"] == 4
        assert len(prefix["plain_ms"]) == len(prefix["candidate_ms"]) == prefix["losses"] == 4


def test_stress_uses_cell_and_periodic_images_once_including_parameter_derivatives():
    x = torch.randn(4, 3, dtype=torch.double, requires_grad=True)
    c = x.new_tensor([[3.0, 0.0, 0.0], [0.1, 3.4, 0.2], [0.4, 0.3, -2.7]]).requires_grad_()
    shifts = c.detach()[[2, 0]].clone().requires_grad_()
    w = x.new_tensor(1.25, requires_grad=True)

    def energy(x, c, offsets):
        return w * (x[2:] - x[:2] + offsets).square().sum() + w.square() * c.det()

    e = energy(x, c, shifts)
    (f,) = torch.autograd.grad(-e, x, create_graph=True)
    actual = _stress(dict(Ra=x, cell=c, offsets=shifts), dict(E=e, Fa=f), True)
    direction = torch.randn_like(c)

    def probe(t):
        q = torch.eye(3, dtype=c.dtype) + t * direction
        return energy(x @ q, c @ q, shifts @ q)

    diff = (probe(1e-5) - probe(-1e-5)) / (2e-5 * c.det().abs())
    dot = (actual * direction).sum()
    torch.testing.assert_close(dot, diff)
    torch.testing.assert_close(torch.autograd.grad(dot, w), torch.autograd.grad(diff, w))
    constant = _stress(dict(Ra=x, cell=c), dict(E=x.new_tensor(2.0), Fa=torch.zeros_like(x)), False)
    torch.testing.assert_close(constant, torch.zeros_like(c))


def test_stress_separates_recipe_workloads_and_rejects_invalid_cells():
    net, data = model_for(spec_for("scalar")), batch()
    data.update(cell=torch.eye(3, dtype=torch.double) * 10, offsets=torch.zeros(20, 3, dtype=torch.double))
    report = calibrate_layers(net, data, repeats=3, stress=True)
    (row,) = report["records"]
    assert row["workload"]["cell_grad"] and row["workload"]["offsets_grad"]
    assert "stress" in row["errors"]
    compile_layers(net, policy=FusionPolicy(profile(row)))
    _, events = step(net, data)
    assert events[0]["reason"] == "unmeasured workload"
    for invalid in [dict(pbc=[1, 0, 1]), dict(cell=data["cell"] * 0), dict(N=[2, 3]), dict(offsets=data["idx_i"])]:
        with pytest.raises(ValueError, match="stress calibration"):
            calibrate_layers(net, {**data, **invalid}, stress=True)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_irreps_sum_omits_only_structural_zeros(device, monkeypatch):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from enerzyme.models.mp.ops import attention
    from enerzyme.diagnostics.harness import make_batch, random_molecules

    ff = load_recipe(Path(__file__).parents[2] / "enerzyme/config/recipe_equiformer.yaml")["Modelhub"][
        "internal_FFs"
    ]["FF01"]
    model = build_model("recipe", ff["layers"], ff["build_params"], verbose=0).double().to(device)
    sample = make_batch(random_molecules(107, [4, 3]))
    data = {k: v.to(device) if torch.is_tensor(v) else v for k, v in sample.items()}
    compile_layers(model, policy=FusionPolicy(algebra=True, max_variants=64))
    reference, events = step(model, data)
    selected = next(
        e
        for e in events
        if e["workload"]["operations"].count("prune_irreps_sum") == 2
        and "radial_projection" not in e["workload"]["operations"]
    )
    # Replay the same traversal that produced this multi-site graph.
    compile_layers(model, policy=FusionPolicy(profile(selected), search_strategy="coverage"))
    observed = []
    weighted_sum = attention.weighted_sum

    def record(weights, values, *args):
        observed.append(values.shape[1])
        return weighted_sum(weights, values, *args)

    monkeypatch.setattr(attention, "weighted_sum", record)
    actual, trace = step(model, data)
    assert [e["workload"] for e in trace if e["selected"]] == [selected["workload"]]
    assert observed == [72, 72]  # 32x0e + 8x2e, without the 16x1o zero slots
    torch.testing.assert_close(actual, reference, rtol=1e-9, atol=1e-10)
    observed.clear()

    def inspect_value(module, args, result):
        assert result.shape[1] == 120
        assert not result[:, 32:80].count_nonzero()

    with model.blocks[1].fn.op_value.register_forward_hook(inspect_value):
        hooked, trace = step(model, data)
    assert not observed and not any(e["selected"] for e in trace)
    torch.testing.assert_close(hooked, reference)
