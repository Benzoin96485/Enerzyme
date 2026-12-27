"""Transformations of recipe dataflow independently of variable names and modules."""

from pathlib import Path

import pytest
import torch

from enerzyme.models.ff import build_model
from enerzyme.models.mp.calibration import calibrate_layers, _compare
from enerzyme.models.mp.dataflow import Dataflow, Op
from enerzyme.models.mp.fusion import compile_layers, explain_layers
from enerzyme.models.mp.fusion_cost import FORMAT, FusionPolicy, trace_fusions
from enerzyme.models.mp.nn.species_projection import species_projection
from enerzyme.models.mp.recipe import build_recipe, load_recipe
from enerzyme.models.mp.recipe.lower import _gated_sum


@pytest.fixture()
def spec():
    obj = load_recipe(Path(__file__).parents[2] / "enerzyme/config/recipes/species_filter.yaml")
    obj.update(channels=8, num_rbf=5)
    return obj


@pytest.fixture(autouse=True)
def seed():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(536)
        yield


@pytest.mark.parametrize(
    "name",
    [
        "tece",
        "tace",
        "visnet_lsrm",
        "e2former",
        "e2former_lsr",
        "e2former_v2",
        "equiformer_v2",
        "equiformer_v3",
        "botnet",
        "mace",
        "allegro",
        "cace",
        "cace_ethanol",
        "reann",
        "equireann",
        "grace",
        "grace_fs",
        "camp",
        "dpa4c",
    ],
)
def test_recipe_round_trip_after_training_forward(name):
    import copy
    import io

    from enerzyme.diagnostics.harness import build, forward, make_batch, random_molecules, recipe_pipeline

    layers, params = recipe_pipeline(Path(__file__).parents[2] / f"enerzyme/config/recipe_{name}.yaml")
    model = build("recipe", layers, params).double()
    batch = make_batch(random_molecules(107, [5, 4]))
    rng = torch.random.get_rng_state()
    expected = forward(model, batch, torch.double, train=True)
    stream = io.BytesIO()
    torch.save(model, stream)
    stream.seek(0)
    for restored in (copy.deepcopy(model), torch.load(stream, weights_only=False)):
        torch.testing.assert_close(restored.state_dict(), model.state_dict())
        restored.load_state_dict(model.state_dict(), strict=True)
        torch.random.set_rng_state(rng)
        actual = forward(restored, batch, torch.double, train=True)
        for key in ("edge_feature" if name == "allegro" else "atom_feature", "E", "Fa"):
            torch.testing.assert_close(actual[key], expected[key])


def network(spec, enabled=True):
    params = dict(recipe=spec, max_Za=94, cutoff_sr=5.0, dim_embedding=8, num_rbf=5, fuse_edges=enabled)
    return build_model("recipe", build_params=params, verbose=0).double()


def inputs(n=14):
    i, j = torch.where(~torch.eye(n, dtype=torch.bool))
    z = torch.arange(n) % 8 + 1
    return dict(Ra=torch.rand(n, 3, dtype=torch.float64), Za=z, idx_i=i, idx_j=j, N=[n], batch_seg=z * 0)


def step(net, batch):
    net.zero_grad(set_to_none=True)
    y = net({**batch, "Ra": batch["Ra"].detach().requires_grad_()})
    (y["E"].square().mean() + y["Fa"].square().mean()).backward()
    return y["E"], y["Fa"], {k.removeprefix("_orig_mod."): p.grad for k, p in net.named_parameters()}


def test_vector_partition_uses_dependencies_on_an_ordinary_graph():
    spec = dict(
        schema=2,
        edge_convention="receiver_i",
        vectors=True,
        state={"response": {"domain": "node", "irrep": "1o", "width": "C"}},
        output_features={"atom_vector_feature": "response"},
        blocks={
            "update": dict(
                ops=[
                    ["strength", "linear", "rbf", "C"],
                    ["message", "mul", "strength", "direction"],
                    ["aggregate", "sum_receiver", "message"],
                    ["shared", "add", "v", "aggregate"],
                    ["invariant", "dot", "shared", "shared"],
                    ["primary", "add", "x", "invariant"],
                    ["answer", "linear_no_bias", "shared", "C"],
                ],
                returns={"x": "primary", "v": "shared", "response": "answer"},
            )
        },
        schedule=["update"],
    )
    model, batch = network(spec), inputs(5)
    assert len(model._terminal_vector.fields) == 1
    assert model.recipe_plan["blocks"]["update"]["terminal_vector"] == {
        "inputs": ("shared",),
        "operations": ("answer",),
    }
    torch.compiler.reset()
    try:
        compiled = torch.compile(model, backend="aot_eager")
        expected = step(model, batch)
        actual = step(compiled, batch)
        torch.testing.assert_close(actual, expected)
        assert model.blocks[0].fn.op_answer.weight.grad is None
        assert model.blocks[0].fn.op_strength.weight.grad.norm() > 0
    finally:
        torch.compiler.reset()


def test_flow_versions_and_private_results():
    a = Op(("a",), "first", ("x",))
    b = Op(("a",), "second", ("a",))
    c = Op(("y",), "third", ("a",))
    flow = Dataflow([a, b, c], ("y",))
    assert flow.private("a") is b
    assert flow.reads == [(None,), (0,), (1,)]
    assert flow.conflict(0, 2) == "a"
    assert Dataflow([a, b, c], ("a", "y")).private("a") is None


@pytest.mark.parametrize("kind", ["linear", "linear_no_bias", "radial_mlp"])
@pytest.mark.parametrize("shared", [False, True])
def test_contracted_stack_matches_unfused_named_weights_and_mixed_gradients(spec, kind, shared):
    if not shared:
        spec["schedule"] = ["filter"]
    if kind != "radial_mlp":
        spec["blocks"]["filter"]["ops"][4] = ["profile", kind, "pair", "C"]
    plain = network(spec, False)
    fast = network(spec)
    fast.load_state_dict(plain.state_dict(), strict=True)
    assert list(dict(fast.named_parameters())) == list(dict(plain.named_parameters()))
    plan = fast.recipe_plan["blocks"]["filter"]
    assert plan["cache_radial"] == shared
    assert plan["rewrites"] == [
        "species_projection profile",
        "gather_weighted_sum received",
        "factor_sum correction",
    ]
    data = inputs()
    reference = step(plain, data)
    torch.testing.assert_close(step(fast, data), reference, rtol=1.0e-9, atol=1.0e-10)
    owner = fast.blocks[0].radial if shared else fast.blocks[0].fn
    observed = []
    with owner.op_element_j.register_forward_hook(lambda m, args, out: observed.append(out.shape)):
        torch.testing.assert_close(step(fast, data), reference, rtol=1.0e-9, atol=1.0e-10)
    assert observed == [(182, 8)]


def test_other_consumers_are_barriers(spec):
    block = spec["blocks"]["filter"]
    block["ops"].extend(
        [
            ["inspect_element", "sum_receiver", "element_j"],
            ["inspect_center", "sum_sender", "center"],
            ["external", "add", "inspect_element", "inspect_center"],
            ["result", "add", "updated", "external"],
        ]
    )
    block["returns"] = ["result"]
    assert build_recipe(spec).recipe_plan["blocks"]["filter"]["rewrites"] == ["gather_weighted_sum received"]


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("factor", [False, True])
@pytest.mark.parametrize("width", [1, 8])
def test_weighted_sum_vector_derivatives_and_empty_edges(device, factor, width):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA")
    for edges in (0, 5000):
        i = torch.randint(11, (edges,), device=device)
        j = i if factor else torch.randint(11, (edges,), device=device)
        features = torch.randn((11, 3, 8), dtype=torch.double, device=device, requires_grad=True)
        weights = torch.randn((edges, width), dtype=torch.double, device=device, requires_grad=True)

        def compute(enabled):
            value = _gated_sum(weights, features, i, j, 11, factor, enabled)
            if not edges:
                assert not value.requires_grad
                return value
            first = torch.autograd.grad(value.square().sum(), (weights, features), create_graph=True)
            mixed = torch.autograd.grad(
                sum(g.square().mean() if g.numel() else g.sum() for g in first), (weights, features)
            )
            return value, first, mixed

        torch.testing.assert_close(compute(True), compute(False), rtol=1.0e-9, atol=1.0e-9)


def test_sender_and_triplet_domains(spec):
    spec["blocks"]["filter"]["ops"] = [
        ["r", "linear", "rbf", "C"],
        ["ri", "incoming", "r"],
        ["ro", "outgoing", "r"],
        ["product", "mul", "ri", "ro"],
        ["sum", "sum_triplets", "product"],
        ["dest", "receiver", "x"],
        ["m", "mul", "sum", "dest"],
        ["result", "sum_sender", "m"],
    ]
    spec["blocks"]["filter"]["returns"] = ["result"]
    spec["schedule"] = ["filter"]
    fast, plain = network(spec), network(spec, False)
    fast.load_state_dict(plain.state_dict())
    assert fast.recipe_plan["blocks"]["filter"]["rewrites"] == ["factor_sum sum", "gather_weighted_sum result"]
    data = inputs(6)
    torch.testing.assert_close(step(fast, data), step(plain, data), rtol=1e-9, atol=1e-9)


def test_table_preprojection_and_its_guards():
    rbf = torch.randn(100, 5, dtype=torch.double, requires_grad=True)
    table = torch.nn.Embedding(8, 4).double()
    z = torch.randint(8, (100,))
    layer = torch.nn.Linear(9, 5).double()
    result = species_projection(rbf, [table], [z], layer, [1, 0])
    native = layer(torch.cat([table(z), rbf], dim=1))
    torch.testing.assert_close(result, native)
    with layer.register_forward_pre_hook(lambda m, a: (a[0] * 0,)):
        value = species_projection(rbf, [table], [z], layer, [1, 0])
        torch.testing.assert_close(value, layer.bias.expand_as(value))
    table.scale_grad_by_freq = True
    expected = layer(torch.cat([table(z), rbf], dim=1))
    observed = species_projection(rbf, [table], [z], layer, [1, 0])
    for x, y in zip(
        torch.autograd.grad(expected.sum(), table.weight), torch.autograd.grad(observed.sum(), table.weight)
    ):
        torch.testing.assert_close(x, y)


def test_policy_trials_are_exclusive_and_account_for_startup(spec):
    net = network(spec)
    assert explain_layers(net)["calibration_candidates"]["blocks.0"] == "recipe_contractions"
    data = inputs()
    report = calibrate_layers(net, data, repeats=3)
    assert not report["skipped"]
    assert len(report["records"]) == 7
    # Give the full group a larger eventual saving but greater startup.
    for i, record in enumerate(report["records"]):
        assert record["errors"]["gradients_elementwise"] < 1e-8
        record.pop("confirmation", None)
        record.update(plain_ms=[11] * 3, candidate_ms=[1 + i] * 3, first_ms=81 if i == 0 else 2 + i)

    def replay(calls):
        compile_layers(net, policy=FusionPolicy(report, expected_calls=calls))
        with trace_fusions() as events:
            result = step(net, data)
        assert len(events) == 7
        (selected,) = [e for e in events if e["selected"]]
        return selected["workload"]["operations"], result

    fast, result = replay(10)
    assert fast == ["species_projection"]
    combined, other = replay(1000)
    assert len(combined) == 3
    torch.testing.assert_close(result, other)
    pair = ["species_projection", "factor_sum"]
    row = next(r for r in report["records"] if r["workload"]["operations"] == pair)
    row.update(candidate_ms=[0.5] * 3, first_ms=0.5)
    chosen, subset = replay(1000)
    assert chosen == pair
    torch.testing.assert_close(result, subset)
    with trace_fusions() as events:
        step(net, inputs(15))
    assert all(not r["selected"] and r["reason"] == "unmeasured workload" for r in events)
    compile_layers(net, policy=FusionPolicy(dict(format=FORMAT, records=[])))
    torch.testing.assert_close(step(net, data), result)
    report["skipped"] = [dict(row, reason="validation failed") for row in report["records"]]
    report["records"] = []
    compile_layers(net, policy=FusionPolicy(report, expected_calls=1000))
    with trace_fusions() as events:
        step(net, data)
    assert len(events) == 7 and all(event["reason"] == "validation failed" for event in events)


def test_calibration_sees_a_small_entry_in_a_large_table():
    x = ({}, {"species": torch.tensor([1e5, 0.02])})
    y = ({}, {"species": torch.tensor([1e5, 0.03])})
    assert _compare(x, y, 1e-4)[0]
    assert not _compare(x, y, 1e-4, elementwise=True)[0]


def test_serialization_and_compile(spec, tmp_path):
    net = network(spec)
    data = inputs(11)
    expected = step(net, data)
    path = tmp_path / "recipe.pt"
    torch.save((net.state_dict(), net.blocks[0].fn, net.blocks[0].radial), path)
    loaded = network(spec)
    state, loaded.blocks[0].fn, loaded.blocks[0].radial = torch.load(path, weights_only=False)
    loaded.load_state_dict(state, strict=True)
    torch.testing.assert_close(step(loaded, data), expected)
    loaded.pre_sequence[0].train_only = True  # An active conditional prefix must retain the guard.
    with torch._dynamo.config.patch(capture_dynamic_output_shape_ops=True):
        traced = torch.compile(loaded, backend="eager", fullgraph=True)
        torch.testing.assert_close(step(traced, data), expected)
        # The input shapes can stay fixed while the last neighbor
        # disappears. A single dynamic adjoint cannot switch to grad=None.
        empty = dict(data, Ra=torch.arange(33, dtype=torch.float64).reshape(11, 3) * 6.)
        with pytest.raises(RuntimeError, match="empty short-range"):
            step(traced, empty)
        torch.testing.assert_close(step(traced, data), expected)


def test_other_receiver_rows_survive_lowering_and_never_update_unused_weights(tmp_path):
    from enerzyme.models.mp.recipe import analyze_rewrites, check_recipe, require_rewrites
    from enerzyme.models.mp.recipe.lower import lower

    spec = dict(schema=2, edge_convention="receiver_i", vectors=False, schedule=["send"], blocks={
        "send": dict(ops=[["weight", "linear", "rbf", "C"], ["others", "sum_other_receiver", "weight"],
                          ["result", "add", "x", "others"]], returns=["result"])})
    net = network(spec)
    require_rewrites(analyze_rewrites(net))
    assert net.blocks[0].fn.meta["enerzyme_extra_inputs"] == ()
    pruned = lower(check_recipe(net.recipe_spec)[1]["send"], (), True, prune_inputs=True)
    args = dict(rbf=torch.randn(4, 5), x=torch.randn(2, 8), i=torch.tensor([0, 0, 1, 1]),
                j=torch.tensor([0, 1, 1, 0]), n=2)
    torch.testing.assert_close(pruned(**args), pruned(**args, nonself_rows=torch.tensor([1, 3])))

    data = inputs(3)
    data["idx_i"], data["idx_j"] = torch.where(torch.ones(3, 3, dtype=torch.bool))
    isolated = dict(data, Ra=torch.arange(9, dtype=torch.double).reshape(3, 3) * 10)
    expected = step(net, isolated)
    assert expected[2]["blocks.0.fn.op_weight.weight"] is None
    path = tmp_path / "neighbors.pt"
    torch.save(net, path)
    restored = torch.load(path, weights_only=False)
    compiled = torch.compile(restored, backend="eager")
    torch.testing.assert_close(step(compiled, data), step(net, data))
    torch.testing.assert_close(step(compiled, isolated), expected)


def test_training_skips_unused_parameters_after_last_neighbor_leaves(spec):
    net = network(spec)
    model = torch.compile(net, backend="eager")
    optimizer = torch.optim.AdamW(net.parameters(), lr=.02, weight_decay=.2)
    data = inputs(11)
    step(model, data)
    optimizer.step()  # Nonzero moments would also move a parameter with zero grad.
    empty = dict(data, Ra=torch.arange(33, dtype=torch.float64).reshape(11, 3) * 6.)
    expected = step(net, empty)
    unused = {k: v.detach().clone() for k, v in net.named_parameters() if v.grad is None}
    assert "blocks.0.fn.op_projected.weight" in unused
    torch.testing.assert_close(step(model, empty), expected)
    optimizer.step()
    for key, value in unused.items():
        assert torch.equal(net.get_parameter(key), value)
