"""Mathematical decomposition and algebraic alternatives for angular products."""

from pathlib import Path

import pytest
import torch
from e3nn import o3

from enerzyme.models.mp.dataflow import Op
from enerzyme.models.mp.equivariant.cartesian_rank import InterEinsum
from enerzyme.models.mp.equivariant.cg import exchange_groups, pair_groups
from enerzyme.models.mp.equivariant.product_ladder import SparseCGProduct
from enerzyme.models.mp.fusion import compile_layers
from enerzyme.models.mp.fusion_cost import FORMAT, FusionPolicy, trace_fusions
from enerzyme.models.mp.ops.contraction import contract
from enerzyme.models.mp.recipe import (
    build_recipe,
    check_recipe,
    explain_contractions,
    load_recipe,
)
from enerzyme.models.mp.recipe.cartesian_moments import _port, pack_rank
from enerzyme.models.mp.recipe.contractions import check
from enerzyme.models.mp.recipe.ir import Program
from enerzyme.models.mp.recipe.products import composite, coupling, symmetric_equation
from enerzyme.models.mp.recipe.rules import matches
from enerzyme.diagnostics.harness import build, make_batch, random_molecules, recipe_pipeline

RECIPES = Path(__file__).parents[1] / "enerzyme/config/recipes"


@pytest.fixture(autouse=True)
def seed():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(17)
        yield


@pytest.mark.parametrize("rows", [0, 4])
def test_exchange_uses_both_coefficient_banks_and_weights(rows):
    layer = SparseCGProduct(3, 2, 2, 2).double()
    groups = exchange_groups(layer.paths)
    assert len(groups) < len(layer.paths)
    with torch.no_grad():
        layer.path_weight.normal_()
        # An exchanged bank loaded from a checkpoint need not be the transpose.
        for _, partner in groups:
            if partner is not None:
                getattr(layer, f"cg_{partner}").normal_()
    x = [
        torch.randn(rows, 3, k, dtype=torch.double, requires_grad=True)
        for k in (1, 3, 5)
    ]
    variables = [*x, layer.path_weight]

    def evaluate(fold, share=False):
        result = layer(x, x, fold, share)
        loss = sum(t.square().sum() for t in result)
        first = torch.autograd.grad(loss, variables, create_graph=True)
        second = torch.autograd.grad(sum(v.square().sum() for v in first), variables)
        return result, first, second

    reference = evaluate(False)
    for args in ((True,), (False, True), (True, True)):
        torch.testing.assert_close(evaluate(*args), reference, atol=1e-9, rtol=1e-10)
    with pytest.raises(ValueError, match="shared input"):
        layer(x, [v.clone() for v in x], True)
    # Equal output types in two concatenated slots cannot be merged.
    assert exchange_groups([(0, 1, 0), (1, 0, 1)]) == ((0, None), (1, None))


@pytest.mark.parametrize(
    "a,b,k", [(0, 1, 0), (2, 1, 1), (2, 3, 1), (3, 3, 3), (2, 2, 0)]
)
def test_cartesian_report_reproduces_scaled_native_product(a, b, k):
    out = a + b - 2 * k
    ports = dict(
        lhs=_port("node", a, 2), rhs=_port("node", b, 1), result=_port("node", out, 2)
    )
    op = Op(("result",), "cartesian_couple", ("lhs", "rhs"), out)
    (row,) = composite(op, Program(ports, [op], ("result",), None))
    x = torch.randn(4, 2, *(3,) * a, dtype=torch.double)
    y = torch.randn(4, 1, *(3,) * b, dtype=torch.double)
    ref = pack_rank(InterEinsum((a, b, out, k))(x, y))
    formula = check([ports["lhs"], ports["rhs"]], dict(equation=row["equation"]))
    actual = contract([pack_rank(x), pack_rank(y)], *formula.layout()) * row["scale"]
    torch.testing.assert_close(actual, ref)


@pytest.mark.parametrize("output", ["0e", "1o"])
def test_symmetric_terms_reconstruct_recursive_contraction(output):
    from enerzyme.models.mp.equivariant.e3nn.symmetric_contraction import Contraction

    layer = Contraction(
        o3.Irreps("2x0e+2x1o"), o3.Irreps(output), 3, num_elements=3
    ).double()
    x = torch.randn(3, 2, 4, dtype=torch.double, requires_grad=True)
    species = torch.tensor([1, 2, 1])
    attrs = torch.nn.functional.one_hot(species, 3).double()
    rows = []
    for value, element in zip(x, attrs):
        terms = []
        for order, weight in zip((3, 2, 1), (layer.weights_max, *layer.weights)):
            expr = symmetric_equation(order, output == "0e")
            terms.append(
                torch.einsum(
                    expr, layer.U_tensors(order), weight, element, *[value] * order
                )
            )
        rows.append(sum(terms).flatten())
    expected = torch.stack(rows)
    variables = (x, *layer.parameters())
    grad = torch.autograd.grad(expected.square().sum(), variables)
    for labels in (None, species):
        actual = layer(x, attrs, labels)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(
            torch.autograd.grad(actual.square().sum(), variables), grad
        )


def replay(spec, rule):
    layers, params = recipe_pipeline(RECIPES / "indexed_attention.yaml")
    params.update(recipe=spec, dim_embedding=spec["channels"], num_rbf=spec["num_rbf"])
    model = build("recipe", layers, params).double()
    data = make_batch(random_molecules(37, [7, 4]))

    def evaluate():
        model.zero_grad(set_to_none=True)
        with trace_fusions() as trace:
            out = model(dict(data, Ra=data["Ra"].clone().requires_grad_()))
            (out["E"].square().mean() + out["Fa"].square().mean()).backward()
        return (
            out["E"],
            out["Fa"],
            {k: p.grad for k, p in model.named_parameters()},
        ), trace

    compile_layers(model, policy=FusionPolicy(algebra=True, max_variants=32))
    ref, events = evaluate()
    event = next(e for e in events if e["workload"]["operations"] == [rule])
    rec = dict(
        event, verified=True, plain_ms=[2.0] * 3, candidate_ms=[1.0] * 3, first_ms=1.0
    )
    compile_layers(
        model,
        policy=FusionPolicy(
            dict(format=FORMAT, records=[rec], max_variants=32, algebra=True)
        ),
    )
    actual, trace = evaluate()
    assert [e["workload"] for e in trace if e["selected"]] == [event["workload"]]
    assert ref[1].norm() > 1e-8
    torch.testing.assert_close(actual, ref, atol=1e-9, rtol=1e-8)
    return event


def test_reordered_filter_weights_follow_paths_not_output_order():
    spec = load_recipe(RECIPES / "indexed_attention.yaml")
    spec.update(channels=4, schedule=["update"])
    spec["blocks"]["update"]["ops"] = [
        ["atoms", "sender", "x"],
        ["sh", "irreps_harmonics", 2],
        [
            "msg",
            "irreps_channelwise",
            "atoms",
            "sh",
            "rbf",
            dict(out="Cx2e + Cx0e", mode="uvu"),
        ],
        ["sum", "sum_receiver", "msg"],
        [["d", "s"], "irreps_unpack", "sum"],
        ["length", "norm", "d", 1e-5],
        ["out", "add", "s", "length"],
    ]
    _, programs = check_recipe(spec)
    p = programs["update"]
    product = coupling(p.ops[2], p.ports)
    assert product.scalar_harmonics() == ((2, 1), (0, 0))
    assert list(product.weights()) == [
        dict(offset=0, shape=(4, 1)),
        dict(offset=4, shape=(4, 1)),
    ]
    assert not replay(spec, "scalar_tp_sum")["node_local"]


def test_dyad_sharing_respects_matrix_orientation_and_late_producers():
    spec = load_recipe(RECIPES / "indexed_attention.yaml")
    spec["schedule"] = ["update"]
    ops = spec["blocks"]["update"]["ops"] = [
        ["radial", "linear", "rbf", "C"],
        ["ray", "mul", "radial", "direction"],
        ["first", "sum_receiver", "ray"],
        ["other", "mul", "window", "direction"],
        ["second", "sum_receiver", "other"],
        ["one", "sum_receiver", "direction"],
        ["matrix", "contract", "one", "second", dict(equation="ic,jc->ijc")],
        ["p", "contract", "first", "matrix", "second", dict(equation="ic,ijc,jc->c")],
        ["late", "contract", "second", "one", dict(equation="ic,jc->ijc")],
        ["q", "contract", "late", "second", "first", dict(equation="ijc,jc,ic->c")],
        ["result", "add", "p", "q"],
        ["out", "add", "result", "x"],
    ]
    event = replay(spec, "share_outer")
    assert event["node_local"]
    assert event["workspace_bytes"] >= 11 * 9 * 16 * 8
    # Mix independent edge and node dyads in a single block. An edge
    # producer inserted first must not hide the node-only alternative.
    original = ops[:]
    ops[3:3] = [
        ["a", "contract", "direction", "direction", dict(equation="ic,jc->ijc")],
        ["b", "contract", "direction", "ray", dict(equation="ic,jc->ijc")],
        ["pa", "contract", "ray", "a", "direction", dict(equation="ic,ijc,jc->c")],
        ["pb", "contract", "ray", "b", "direction", dict(equation="ic,ijc,jc->c")],
        ["both", "add", "pa", "pb"],
        ["pool", "sum_receiver", "both"],
    ]
    ops[-1:] = [["total", "add", "result", "pool"], ["out", "add", "total", "x"]]
    local = replay(spec, "share_outer")
    assert local["node_local"]
    assert local["workspace_bytes"] == event["workspace_bytes"]
    ops[:] = original
    ops[9][-1] = dict(equation="ijc,ic,jc->c")
    _, programs = check_recipe(spec)
    assert all(
        r.name != "share_outer"
        for r, _ in matches(programs["update"], True, algebra=True)
    )


def test_coupling_report_agrees_with_native_instruction_slots():
    model = build_recipe(load_recipe(RECIPES / "cluster_correlation.yaml"))
    rows = {r["output"]: r for r in explain_contractions(model)["correlation"]}
    owner = model.blocks[0].fn
    for key in ("messages", "square", "third"):
        layer = getattr(owner, "op_" + key)
        tp = getattr(layer, "tp", layer)
        report = rows[key]
        assert report["layouts"] == [
            str(x) for x in (tp.irreps_in1, tp.irreps_in2, tp.irreps_out)
        ]
        assert [p["terms"] for p in report["paths"]] == [
            (i.i_in1, i.i_in2, i.i_out) for i in tp.instructions
        ]
        assert not report["exchange_pairs"]
    assert rows["third"]["mode"] == "uuu"


def test_widening_sparse_cg_restores_canonical_banks_and_keeps_custom_tables():
    layer = SparseCGProduct(2, 2, 2, 2).float()
    with torch.no_grad():
        layer.cg_0.fill_(0.25)
    layer.double()
    assert torch.all(layer.cg_0 == 0.25)
    for index, path in enumerate(layer.paths[1:], 1):
        expected = o3.wigner_3j(*path, dtype=torch.double)
        torch.testing.assert_close(getattr(layer, f"cg_{index}"), expected, rtol=0, atol=0)


def test_pair_sharing_uses_ordered_slots_and_live_banks():
    layer = SparseCGProduct(2, 2, 3, 4).double()
    x, y = [
        [
            torch.randn(3, 2 * degree + 1, 2, dtype=torch.double)
            .transpose(1, 2)
            .requires_grad_()
            for degree in range(limit + 1)
        ]
        for limit in (2, 3)
    ]
    with torch.no_grad():
        layer.path_weight.normal_()
        layer.path_norm.normal_()
        for i in range(len(layer.paths)):
            getattr(layer, f"cg_{i}").normal_()
    keys = tuple(layer.state_dict())
    groups = pair_groups(layer.paths)
    assert len(groups) == 3 * 4 < len(layer.paths)
    assert all(len({layer.paths[i][:2] for i, _ in g}) == 1 for g in groups)
    assert pair_groups(((1, 2, 0), (2, 1, 0), (1, 2, 1))) == (
        ((0, None), (2, None)),
        ((1, None),),
    )

    def evaluate(shared):
        values = layer(x, y, share_pairs=shared)
        # Include a partial readout. Grouping must not make disconnected
        # degrees participate in the backward pass.
        inputs = (*x, *y, layer.path_weight)
        grad = torch.autograd.grad(values[0].square().sum(), inputs, allow_unused=True)
        return values, grad

    torch.testing.assert_close(evaluate(True), evaluate(False), atol=1e-10, rtol=1e-10)
    assert keys == tuple(layer.state_dict())


def test_product_report_shows_cross_output_sharing_separately_from_exchange():
    model = build("recipe", *recipe_pipeline(RECIPES.parent / "recipe_grace.yaml"))
    rows = {
        r["output"]: r
        for r in explain_contractions(model)["products"]
        if r["family"] == "cg"
    }
    pair = rows["pair"]
    assert len(pair["paths"]) == 42
    assert len(pair["exchange_pairs"]) == 15
    assert sum(len(g) - 1 for g in pair["shared_pairs"]) == 42 - 25
    assert [(2, 2, degree) for degree in (0, 2, 4)] in [
        [pair["paths"][i]["terms"] for i in group] for group in pair["shared_pairs"]
    ]
    assert not rows["triple"]["shared_pairs"] and not rows["quad"]["shared_pairs"]


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_shared_projection_full_graph_reads_updated_buffers(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    layer = SparseCGProduct(3, 2, 2, 3).double().to(device).eval()
    inputs = [
        torch.randn(4, 3, k, dtype=torch.double, device=device, requires_grad=True)
        for k in (1, 3, 5)
    ]
    compiled = torch.compile(layer, backend="eager", fullgraph=True)

    def evaluate(fn, *options):
        values = fn(inputs, inputs, *options)
        loss = sum(t.square().sum() for t in values)
        return values, torch.autograd.grad(loss, (*inputs, layer.path_weight))

    for iteration in range(2):
        if iteration:
            # Loading new values after capture must affect both sides of
            # the exchange, including a path within a grouped projection.
            index = layer.paths.index((2, 1, 1))
            state = {k: v.clone() for k, v in layer.state_dict().items()}
            state[f"cg_{index}"].neg_()
            state["path_weight"][index] = 0.125
            layer.load_state_dict(state, strict=True)
        torch.testing.assert_close(
            evaluate(compiled, True, True), evaluate(layer), atol=1e-10, rtol=1e-10
        )
