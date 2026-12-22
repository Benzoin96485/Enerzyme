"""Cross-architecture receiver moments and their opt-in replay paths."""

from pathlib import Path

import pytest
import torch

from enerzyme.models.mp.fusion import compile_layers
from enerzyme.models.mp.fusion_cost import FORMAT, FusionPolicy, trace_fusions
from enerzyme.models.mp.recipe import build_recipe, explain_rewrites
from enerzyme.diagnostics.harness import build, forward, make_batch, random_molecules, recipe_pipeline


CONFIG = Path(__file__).resolve().parents[2] / "enerzyme" / "config"


def _step(model, batch, dtype, policy):
    compile_layers(model, policy=policy)
    model.zero_grad(set_to_none=True)
    with trace_fusions() as events:
        out = forward(model, batch, dtype, train=True)
        (out["E"].square().mean() + (out["Fa"] - batch["Ra"].cos()).square().mean()).backward()
    outputs = {key: out[key].detach() for key in ("atom_feature", "E", "Fa")}
    return (outputs, {k: p.grad for k, p in model.named_parameters()}), events


@pytest.mark.parametrize("device,dtype", [("cpu", torch.double), ("cuda", torch.float32)])
@pytest.mark.parametrize(
    "name",
    [
        "mace",
        "botnet",
        "nequip",
        "nequix",
        "eqnorm",
        "tace",
        "tece",
        "cace",
        "cace_ethanol",
        "grace",
        "grace_fs",
        "reann",
        "equireann",
        "camp",
        "dpa4c",
    ],
)
def test_moment_replay(name, device, dtype):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(43)
        model = build("recipe", *recipe_pipeline(CONFIG / f"recipe_{name}.yaml")).to(device=device, dtype=dtype)
        if name.endswith("reann") or name == "dpa4c":
            # Open the zero-initialized paths and distinguish every shell and step.
            with torch.no_grad():
                for p in model.blocks.parameters():
                    p.add_(torch.randn(p.shape, dtype=dtype).to(device) * 0.02)
    operations = ["scalar_tp_sum"]
    if name == "mace":
        operations += ["indexed_contraction"] * 2
    elif name.startswith("cace"):
        operations = ["density_sum"] * 2
    elif name.startswith("grace"):
        operations = ["degree_modulate_sum"]
    elif name.endswith("reann"):
        operations = ["power_density"] * (2 if name == "reann" else 3)
    elif name == "camp":
        operations = ["dyad_sum"]
    elif name == "dpa4c":
        operations = ["packed_moment_sum"]
    empty = name in ("mace", "cace", "grace", "grace_fs", "reann", "equireann", "camp", "dpa4c")
    for sizes in ([5, 4, 1], [1]) if empty else ([5, 4, 1],):
        raw = make_batch(random_molecules(15, sizes), dtype)
        batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in raw.items()}
        expected, events = _step(model, batch, dtype, FusionPolicy(algebra=True))
        variants = [operations]
        if name.startswith("grace"):
            for cg in (["exchange_cg"], ["shared_cg"], ["exchange_cg", "shared_cg"]):
                variants.extend([cg, [*cg, *operations]])
        if name.startswith("cace"):
            variants.extend([["gate_before_density"], ["gate_before_density", "density_sum"]])
        if name.endswith("reann"):
            variants.extend([["symmetric_powers"], ["symmetric_powers", *operations]])
        for choice in variants:
            row = next(r for r in events if sorted(r["workload"]["operations"]) == sorted(choice))
            if name == "cace":
                # Each split reduction adds a node moment. Each alternative
                # materializes a radial basis and the gated one adds shell scales.
                elements = choice.count("density_sum") * sum(sizes) * 6 * 20 * 9
                elements += len(batch["idx_i"]) * (len(choice) * 6 * 20 + 36)
                assert row["workspace_bytes"] == elements * batch["Ra"].element_size()
            elif name in ("camp", "dpa4c"):
                # CAMP reuses d1 for both powers. Only two C=4 scalars
                # need new storage. DPA4C packs the 3+5 harmonics.
                width = 2 * model.recipe_spec["channels"] if name == "camp" else 3 + 5
                edges = row["workload"]["layout"][-1][0]
                assert row["workspace_bytes"] == width * edges * batch["Ra"].element_size()
            record = dict(row, verified=True, plain_ms=[2.0] * 3, candidate_ms=[1.0] * 3, first_ms=1.0)
            policy = FusionPolicy(dict(format=FORMAT, records=[record], algebra=True))
            actual, trace = _step(model, batch, dtype, policy)
            assert any(r["selected"] and r["workload"] == row["workload"] for r in trace)
            tol = 1e-10 if dtype == torch.double else 1e-4
            torch.testing.assert_close(actual, expected, atol=tol, rtol=tol)
            if len(sizes) > 1:
                assert actual[0]["Fa"].norm() > 0


def test_dyad_workspace_charges_a_power_from_a_different_edge_field():
    layers, params = recipe_pipeline(CONFIG / "recipe_camp.yaml")
    ops = params["recipe"]["blocks"]["refine"]["ops"]
    i = next(i for i, op in enumerate(ops) if isinstance(op, list) and op[0] == "c12")
    ops[i:i + 1] = [
        ["other", "add", "bond_vector", "bond_vector"],
        ["other_d2", "cartesian_dyad", "other", 2],
        ["c12", "cartesian_contract", "s1", "other_d2"],
    ]
    model = build("recipe", layers, params).double()
    batch = make_batch(random_molecules(15, [5]), torch.double)
    _, events = _step(model, batch, torch.double, FusionPolicy(algebra=True))
    row = next(r for r in events if r["workload"]["operations"] == ["dyad_sum"])
    width = 2 * model.recipe_spec["channels"] + 3
    assert row["workspace_bytes"] == width * len(batch["idx_i"]) * batch["Ra"].element_size()


@pytest.mark.parametrize("name,rule", [("camp", "dyad_sum"), ("dpa4c", "packed_moment_sum")])
def test_moment_rewrite_requires_private_products_and_common_gate(name, rule):
    _, params = recipe_pipeline(CONFIG / f"recipe_{name}.yaml")
    spec = dict(params["recipe"], channels=params["dim_embedding"], num_rbf=params["num_rbf"],
                cutoff=params["cutoff_sr"])

    def candidates():
        rewrites = explain_rewrites(build_recipe(spec), algebra=True)
        return {kind for row in rewrites["candidates"] for kind in row["operations"]}

    assert rule in candidates()
    if name == "camp":
        ops = spec["blocks"]["refine"]["ops"]
        row = next(op for op in ops if isinstance(op, list) and op[0] == "a12")
        i = ops.index(row)
        ops[i:i + 1] = [
            ["left", "sum_receiver", "e12"], ["right", "sum_sender", "e12"], ["a12", "add", "left", "right"]
        ]
    else:
        ops = spec["blocks"]["moments"]["ops"]
        next(op for op in ops if op[0] == "msg2")[2] = "prefix"
    assert rule not in candidates()


def test_selected_degrees_in_layout_order_and_private_product():
    from enerzyme.models.mp.ops.moments import scalar_tp_sum

    ops = [
        ["xj", "sender", "x"],
        ["sh", "irreps_harmonics", 3],
        ["product", "irreps_tp", "xj", "sh", "rbf", ["2e", "0e"]],
        ["pooled", "sum_receiver", "product"],
        [["s", "d"], "irreps_unpack", "pooled"],
        ["length", "norm", "d", 1e-6],
        ["out", "add", "length", "s"],
    ]
    spec = dict(
        schema=2,
        channels=2,
        num_rbf=4,
        cutoff=5.0,
        vectors=False,
        edge_convention="receiver_i",
        blocks={"update": dict(ops=ops, returns={"x": "out"})},
        schedule=["update"],
    )
    model = build_recipe(spec).double()
    assert not explain_rewrites(model)["candidates"]
    assert not explain_rewrites(build_recipe(spec, fuse_edges=False), algebra=True)["candidates"]
    assert explain_rewrites(model, algebra=True)["candidates"][0]["operations"] == ["scalar_tp_sum"]
    gen = torch.Generator().manual_seed(39)
    x, sh, w = (torch.randn(7, n, generator=gen, dtype=torch.double, requires_grad=True) for n in (2, 16, 4))
    idx = torch.tensor([0, 1, 2, 0, 0, 1, 0])
    expected = x.new_zeros(4, 12).index_add(0, idx, model.blocks[0].fn.op_product(x, sh, w))
    actual = scalar_tp_sum(x, sh, w, idx, 4, (0, 2))
    torch.testing.assert_close(actual, expected)
    gradients = [torch.autograd.grad(y.square().sum(), (x, sh, w)) for y in (expected, actual)]
    torch.testing.assert_close(*gradients)
    ops[4][2] = "both"
    ops[4:4] = [["other", "sum_sender", "product"], ["both", "add", "pooled", "other"]]
    assert not explain_rewrites(build_recipe(spec), algebra=True)["candidates"]


def test_edge_pipeline_infers_readout_and_checks_input_width():
    layers, params = recipe_pipeline(CONFIG / "recipe_allegro.yaml")
    model = build("recipe", build_params=params).double()
    batch = make_batch(random_molecules(12, [4, 1]))
    out = forward(model, batch, torch.double, train=True)
    assert out["edge_feature"].shape == (len(batch["idx_i"]), 192)
    assert out["E"].shape == (2,) and out["Fa"].norm() > 0
    with pytest.raises(ValueError, match="edge_embedding width"):
        build("recipe", layers, dict(params, dim_edge=32))


def test_cartesian_power_rewrite_boundaries():
    from enerzyme.models.mp.recipe.ir import check_recipe
    from enerzyme.models.mp.recipe.rules import matches

    ops = [
        ["basis", "cartesian_powers", "bond_vector", "window", 4],
        ["pair", "mul", "rbf", "basis"],
        ["moments", "sum_receiver", "pair"],
        ["filters", "power_filter", "moments", {"width": 3, "count": 1}],
        ["mixed", "power_mix", "moments", "filters", 0],
        ["density", "power_norm", "mixed"],
    ]
    spec = dict(
        schema=2,
        channels=3,
        num_rbf=2,
        cutoff=4.0,
        vectors=False,
        edge_convention="receiver_i",
        blocks={"step": dict(ops=ops, returns={"x": "density"})},
        schedule=["step"],
    )

    def options():
        graph = check_recipe(spec)[1]["step"]
        return {r.name: edit.apply(graph) for r, edit in matches(graph, True, algebra=True)}

    choices = options()
    assert set(choices) == {"power_density", "symmetric_powers"}
    graph = choices["symmetric_powers"]
    assert graph.ports["moments"].shape == (35, 2)
    assert graph.ports["mixed"].shape == (35, 3)
    assert graph.ports["density"].shape == (3,)
    assert not explain_rewrites(build_recipe(spec), algebra=False)["candidates"]

    # A shared projection cannot be absorbed into just one of its consumers.
    ops.extend([["second", "power_norm", "mixed"], ["both", "add", "density", "second"]])
    spec["blocks"]["step"]["returns"]["x"] = "both"
    assert set(options()) == {"symmetric_powers"}

    # Compression of just one source would invalidate this sum's layout.
    ops[2][2] = "total"
    ops[2:2] = [
        ["different", "cartesian_powers", "direction", "window", 4],
        ["other", "mul", "rbf", "different"],
        ["total", "add", "pair", "other"],
    ]
    assert not options()


def test_degree_modulation_with_shared_edge_message():
    layers, params = recipe_pipeline(CONFIG / "recipe_grace.yaml")
    product = params["recipe"]["blocks"]["products"]["ops"]
    first = next(i for i, op in enumerate(product) if op[0] == "atomic")
    product[first][2] = "total"
    product[first:first] = [["other", "sum_sender", "message"], ["total", "add", "pooled", "other"]]
    candidates = explain_rewrites(build("recipe", layers, params), algebra=True)["candidates"]
    assert all("degree_modulate_sum" not in row["operations"] for row in candidates)
    assert any("exchange_cg" in row["operations"] for row in candidates)


def test_unpack_fifth_degree_harmonics():
    from enerzyme.models.mp.recipe.ir import check_recipe

    ops = [
        ["sh", "irreps_harmonics", 5],
        [["a", "b", "c", "d", "e", "f"], "irreps_unpack", "sh"],
        ["length", "norm", "f", 1e-8],
        ["node", "sum_receiver", "length"],
    ]
    spec = dict(
        schema=2,
        channels=1,
        num_rbf=2,
        cutoff=5.0,
        vectors=False,
        edge_convention="receiver_i",
        blocks={"step": dict(ops=ops, returns={"x": "node"})},
        schedule=["step"],
    )
    assert check_recipe(spec)[1]["step"].ports["f"].shape == (11, 1)
    core = build_recipe(spec).double()
    inputs = dict(
        atom_embedding=torch.ones(2, 1, dtype=torch.double),
        idx_i_sr=torch.tensor([0, 0]),
        idx_j_sr=torch.tensor([1, 1]),
        vij_sr=torch.tensor([[1.0, 0.0, 0.0], [-0.1, 0.2, -0.9]], dtype=torch.double),
        rbf=torch.ones(2, 2, dtype=torch.double),
    )
    result = core.get_output(**inputs)["atom_feature"]
    torch.testing.assert_close(result, result.new_tensor([[2 * (11 + 1e-8) ** 0.5], [0.0]]))
