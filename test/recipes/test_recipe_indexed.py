"""Indexed contractions, row-map rewrites and force training through the public schema."""

import json
from pathlib import Path

import pytest
import torch

from enerzyme.models.mp.dataflow import Op
from enerzyme.models.mp.fusion import compile_layers
from enerzyme.models.mp.fusion_cost import FORMAT, FusionPolicy, trace_fusions
from enerzyme.models.mp.ops import contraction
from enerzyme.models.mp.recipe import (
    build_recipe,
    check_recipe,
    explain_contractions,
    explain_rewrites,
    freeze_recipe,
    load_recipe,
)
from enerzyme.models.mp.recipe.contractions import check, from_op
from enerzyme.models.mp.recipe.ir import Port, Program
from enerzyme.models.mp.recipe.rules import matches
from enerzyme.diagnostics.harness import build, make_batch, random_molecules, recipe_pipeline

EXAMPLES = Path(__file__).parents[2] / "enerzyme/config/recipes"
VECTOR = Port("edge", "1o", 4)
MATRIX = Port("edge", "cartesian:2", 1, 9)
ORDER = Port("edge", "order:1", 4, 2)


@pytest.fixture(autouse=True)
def seed():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(678)
        yield


def example(name, optimize=True):
    layers, params = recipe_pipeline(EXAMPLES / (name + ".yaml"))
    return build("recipe", layers, dict(params, optimize=optimize)).double()


def evaluate(model, data):
    model.zero_grad(set_to_none=True)
    out = model(dict(data, Ra=data["Ra"].clone().requires_grad_()))
    loss = out["E"].square().mean() + out["Fa"].square().mean()
    loss.backward()
    return out["E"], out["Fa"], {k: p.grad for k, p in model.named_parameters()}


@pytest.mark.parametrize("name", ["indexed_attention", "order_attention"])
def test_physical_model_and_force_loss(name):
    ordinary = example(name, optimize=False)
    planned = example(name)
    planned.load_state_dict(ordinary.state_dict(), strict=True)
    data = make_batch(random_molecules(107, [5, 3]))
    expected = evaluate(ordinary, data)
    assert expected[1].norm() > 1e-8
    actual = evaluate(planned, data)
    torch.testing.assert_close(actual, expected, atol=1e-9, rtol=1e-8)
    rotation = torch.tensor(
        [[0.0, -0.8, 0.6], [0.0, -0.6, -0.8], [1.0, 0.0, 0.0]], dtype=torch.double
    )
    rotated = evaluate(planned, dict(data, Ra=data["Ra"] @ rotation))
    torch.testing.assert_close(
        rotated,
        (expected[0], expected[1] @ rotation, expected[2]),
        atol=2e-8,
        rtol=1e-7,
    )
    operations = next(iter(planned.recipe_plan["blocks"].values()))["rewrites"]
    assert any(rule.startswith("contract_kernel") for rule in operations)
    if name == "indexed_attention":
        assert {"sparse_head_dot score", "sparse_weighted_sum message"} <= set(
            operations
        )
        frozen = freeze_recipe(planned, data)
        out = frozen(dict(data, Ra=data["Ra"].clone().requires_grad_()))
        torch.testing.assert_close((out["E"], out["Fa"]), expected[:2])
        assert "head_dot" in dict(frozen.blocks[0].fn.fixed_ops)


def test_equations_inspect_legacy_and_explicit_operators(monkeypatch, capsys):
    from enerzyme.models.mp.recipe.__main__ import main

    sparse = build_recipe(load_recipe(EXAMPLES / "sparse_attention.yaml"))
    old = {r["output"]: r for r in explain_contractions(sparse)["attention"]}
    monkeypatch.setattr(
        "sys.argv",
        ["recipe", str(EXAMPLES / "indexed_attention.yaml"), "--contractions"],
    )
    main()
    rows = {r["output"]: r for r in json.loads(capsys.readouterr().out)["update"]}
    assert old["score"]["equation"] == rows["score"]["equation"] == "hd,hd->h"
    assert [r["access"] for r in rows["score"]["inputs"]] == ["sender", "receiver"]
    assert rows["weighted"]["reductions"] == [
        dict(operation="sum_receiver", output="message")
    ]
    assert len(rows["response"]["steps"]) == 2


def test_select_factored_sum_and_check_all_gradients():
    model = example("indexed_attention")
    data = make_batch(random_molecules(37, [7]))
    assert all(
        "factor_contraction" not in c["operations"]
        for c in explain_rewrites(model)["candidates"]
    )
    compile_layers(model, policy=FusionPolicy(algebra=True, max_variants=12))
    with trace_fusions() as trace:
        ref = evaluate(model, data)
    event = next(
        e for e in trace if e["workload"]["operations"] == ["factor_contraction"]
    )
    assert event["workspace_bytes"] >= 7 * 16 * 8
    record = dict(
        event, verified=True, plain_ms=[2.0] * 3, candidate_ms=[1.0] * 3, first_ms=1.0
    )
    profile = dict(format=FORMAT, records=[record], max_variants=12, algebra=True)
    compile_layers(model, policy=FusionPolicy(profile))
    with trace_fusions() as trace:
        actual = evaluate(model, data)
    assert [row["workload"] for row in trace if row["selected"]] == [event["workload"]]
    torch.testing.assert_close(actual, ref, atol=1e-9, rtol=1e-8)


@pytest.mark.parametrize(
    "ports,equation,options,reason",
    [
        ([VECTOR, VECTOR], "ic,ic->ic", {}, "once if free"),
        ([VECTOR], "ic->c", {}, "twice if summed"),
        ([MATRIX], "ijc->iic", {}, "free contract"),
        ([MATRIX], "ijc->kc", {}, "free contract"),
        ([VECTOR, Port("node", "1o", 4)], "ic,ic->c", {}, "row domain"),
        ([ORDER, Port("edge", "order:2", 4, 2)], "ic,ic->c", {}, "representations"),
        ([VECTOR, Port("edge", "1e", 4)], "ic,ic->c", {}, "representations"),
        ([VECTOR, ORDER], "ic,jc->ijc", {}, "Cartesian products"),
        ([ORDER, ORDER], "ihd,ihd->h", dict(heads=3), "divisible"),
        ([ORDER, ORDER], "ihd,ihd->h", dict(heads=True), "invalid contract heads"),
        ([ORDER, ORDER], "ihd,ihd->h", {}, "head counts"),
        ([MATRIX], "ic->ic", {}, "spatial indices"),
        ([VECTOR, VECTOR], "ic,ihd->h", {}, "cannot mix"),
        ([Port("edge", "matrix", 3, 9)], "iic->c", {}, "does not support"),
        ([VECTOR, VECTOR], "ic->ic", {}, "operand count"),
        ([VECTOR], "ic->ic", dict(extra=1), "requires an equation"),
    ],
)
def test_reject_invalid_contractions(ports, equation, options, reason):
    with pytest.raises(ValueError, match=reason):
        check(ports, dict(equation=equation, **options))


@pytest.mark.parametrize("n", [0, 5])
def test_quadratic_path_trace_and_cartesian_axes(n):
    rule = check((VECTOR, MATRIX, VECTOR), dict(equation="ac,abc,bc->c"))
    assert rule.equation == "ic,ijc,jc->c"
    assert rule.layout()[1][0][1] != (0, 2)  # avoid materializing a second dyad
    x, y = torch.randn(2, n, 3, 4, dtype=torch.double, requires_grad=True)
    matrix = torch.randn(n, 3, 3, dtype=torch.double, requires_grad=True).transpose(
        1, 2
    )
    actual = contraction.contract(
        (x, matrix.flatten(1).unsqueeze(-1), y), *rule.layout()
    )
    expected = contraction.quadratic_form(x, matrix, y)
    torch.testing.assert_close(actual, expected)
    if n:
        args = (x, y, matrix)
        torch.testing.assert_close(
            torch.autograd.grad(actual.sum(), args),
            torch.autograd.grad(expected.sum(), args),
        )
    trace = check([MATRIX], dict(equation="iic->c"))
    torch.testing.assert_close(
        contraction.contract([matrix], *trace.layout()),
        matrix.diagonal(dim1=1, dim2=2).sum(-1, keepdim=True),
    )
    transpose = check([MATRIX], dict(equation="ijc->jic"))
    torch.testing.assert_close(
        contraction.contract([matrix], *transpose.layout()),
        matrix.transpose(1, 2).reshape(n, 9, 1),
    )


def test_reject_mixed_orders_inside_a_real_program():
    spec = load_recipe(EXAMPLES / "order_attention.yaml")
    ops = spec["blocks"]["angular"]["ops"]
    ops.insert(
        ops.index(next(o for o in ops if o[0] == "power1")),
        ["short", "linear_no_bias", "m1", "C"],
    )
    next(o for o in ops if o[0] == "power2")[3] = "short"
    with pytest.raises(ValueError, match="mismatched representations"):
        check_recipe(spec)


def test_order_norm_is_invariant_under_roll():
    norm = check((ORDER, ORDER), dict(equation="ihd,ihd->h", heads=2))
    x = torch.randn(9, 2, 4, dtype=torch.double)
    theta = torch.randn(9, 1, dtype=torch.double)
    a, b = x.unbind(1)
    rotated = torch.stack(
        (a * theta.cos() - b * theta.sin(), a * theta.sin() + b * theta.cos()), dim=1
    )
    expected = x.square().unflatten(-1, (2, 2)).sum((1, 3))
    torch.testing.assert_close(
        contraction.contract((rotated, rotated), *norm.layout()), expected
    )


@pytest.mark.parametrize(
    "read,reduce",
    [
        ("sender", "sum_sender"),
        ("receiver", "sum_receiver"),
        ("outgoing", "sum_triplets"),
    ],
)
def test_factoring_requires_a_matching_private_row_map(read, reduce):
    domain, rows = ("triplet", "edge") if read == "outgoing" else ("edge", "node")
    vector, gate = Port(domain, "1o", 4), Port(domain, "0e", 4)
    ports = dict(
        bank=Port(rows, "1o", 4),
        first=vector,
        other=vector,
        product=gate,
        total=Port(rows, "0e", 4),
    )
    ops = [
        Op(("first",), read, ("bank",)),
        Op(("product",), "dot", ("other", "first")),
        Op(("total",), reduce, ("product",)),
    ]
    program = Program(ports, ops, ("total",), None)

    def changes():
        return [
            e
            for r, e in matches(program, True, algebra=True)
            if r.name == "factor_contraction"
        ]

    assert len(changes()) == 1
    product = from_op(ops[1], program)
    bank = torch.randn(4, 3, 4, dtype=torch.double, requires_grad=True)
    index = torch.tensor([3, 0, 3, 1, 3])
    other = torch.randn(len(index), 3, 4, dtype=torch.double, requires_grad=True)
    out = contraction.factored_sum(bank, other, index, 4, 1, *product.layout())
    expected = torch.zeros(4, 4, dtype=torch.double).index_add(
        0, index, (other * bank[index]).sum(1)
    )
    torch.testing.assert_close(out, expected)
    empty = contraction.factored_sum(
        bank, other[:0], index[:0], 4, 1, *product.layout()
    )
    assert not empty.requires_grad and torch.count_nonzero(empty) == 0
    program.returns = ("total", "product")
    assert not changes()
    program.returns = ("total", "first")
    assert not changes()
    program.returns = ("total",)
    others = {"receiver": "sender", "sender": "receiver", "outgoing": "incoming"}
    ops[0] = Op(("first",), others[read], ("bank",))
    assert not changes()


def test_rotating_indices_cannot_turn_a_transpose_into_a_symmetric_kernel():
    # The matrix is deliberately nonsymmetric. Reordering factors must
    # respect which vector is paired with each matrix index.
    from enerzyme.models.mp.recipe.contractions import emit

    left = torch.randn(6, 3, 4)
    right = torch.randn_like(left)
    matrix = torch.randn(6, 3, 3)
    expected = (left * torch.bmm(matrix, right)).sum(1)
    for equation, args in [
        ("abc,bc,ac->c", [matrix, right, left]),
        ("bac,ac,bc->c", [matrix, right, left]),
        ("ijc,jc,ic->c", [matrix.transpose(1, 2), left, right]),
    ]:
        graph = torch.fx.Graph()
        names = ("matrix", "one", "two")
        operands = [graph.placeholder(n) for n in names]
        op = Op(("out",), "contract", names, dict(equation=equation))
        graph.output(emit(graph, op, operands, [MATRIX, VECTOR, VECTOR]))
        f = torch.fx.GraphModule({}, graph)
        assert "quadratic_form" in f.code
        torch.testing.assert_close(f(*args), expected)


def test_repeated_radial_contraction_keeps_checkpoint_ownership():
    spec = load_recipe(EXAMPLES / "indexed_attention.yaml")
    ops = spec["blocks"]["update"]["ops"]
    gate = next(o for o in ops if o[0] == "gate")
    gate[1] = "contract"
    gate.append({"equation": "c,c->c"})
    ref = build_recipe(spec, optimize=False)
    fast = build_recipe(spec)
    assert tuple(ref.state_dict()) == tuple(fast.state_dict())
    fast.load_state_dict(ref.state_dict())
    assert "op_radial" in dict(fast.blocks[0].radial.named_modules())


def test_contract_preserves_graph_roles_and_gate_reduction():
    spec = load_recipe(EXAMPLES / "indexed_attention.yaml")
    body = spec["blocks"]["update"]
    body["ops"] = [
        ["center", "receiver", "x"],
        ["neighbor", "sender", "x"],
        ["one", "contract", "center", "window", dict(equation="c,c->c")],
        ["two", "contract", "window", "neighbor", dict(equation="c,c->c")],
        ["center_sum", "sum_receiver", "one"],
        ["neighbor_sum", "sum_receiver", "two"],
        ["out", "add", "center_sum", "neighbor_sum"],
    ]
    _, programs = check_recipe(spec)
    direct = {
        e.replacement.name: r.name
        for r, e in matches(programs["update"], True)
        if r.name in ("factor_sum", "gather_weighted_sum")
    }
    assert direct == {"center_sum": "factor_sum", "neighbor_sum": "gather_weighted_sum"}


def test_bank_mismatch_and_non_tensor_cloud_state_are_rejected():
    doc = load_recipe(EXAMPLES.parent / "recipe_tucip.yaml")
    spec = dict(
        doc["Modelhub"]["internal_FFs"]["FF01"]["build_params"]["recipe"],
        channels=196,
        num_rbf=32,
        cutoff=5.5,
    )
    body = spec["blocks"]["first"]
    body["ops"].insert(0, ["unsafe", "contract", "mu", "mu", dict(equation="ic,ic->c")])
    with pytest.raises(ValueError, match="center"):
        check_recipe(spec)
    body["ops"][0][2:4] = ["x", "w"]
    with pytest.raises(ValueError, match="per-site"):
        check_recipe(spec)


@pytest.mark.parametrize("equation", ["ic,jc->jic", "ic,ijc->jc"])
def test_factoring_preserves_free_axes_and_gradients(equation):
    from enerzyme.models.mp.recipe.contractions import emit_factored

    right = VECTOR if equation.startswith("ic,jc") else MATRIX
    rule = check([VECTOR, right], {"equation": equation})
    result = rule.output
    node = Port("node", "1o", 4)
    ports = dict(
        bank=node,
        first=VECTOR,
        other=right,
        product=result,
        total=Port("node", result.irrep, result.width, result.coefficients),
    )
    program = Program(
        ports,
        [
            Op(("first",), "receiver", ("bank",)),
            Op(("product",), "contract", ("first", "other"), rule.literal()),
            Op(("total",), "sum_receiver", ("product",)),
        ],
        ("total",),
        None,
    )
    (edit,) = (
        e
        for r, e in matches(program, True, algebra=True)
        if r.name == "factor_contraction"
    )
    (op,) = edit.apply(program).ops
    graph = torch.fx.Graph()
    bank, other, index = (graph.placeholder(k) for k in ("bank", "other", "index"))
    graph.output(
        emit_factored(
            graph, op, (bank, other), (node, right), {"sum_receiver": (index, 4)}
        )
    )
    f = torch.fx.GraphModule({}, graph)

    index = torch.tensor([2, 1, 0, 2, 1])
    x = torch.randn(4, *node.shape, dtype=torch.double, requires_grad=True)
    y = torch.randn(5, *right.shape, dtype=torch.double, requires_grad=True)
    direct = contraction.contract((x[index], y), *rule.layout())
    expected = x.new_zeros((4, *result.shape)).index_add(0, index, direct)
    actual = f(x, y, index)
    torch.testing.assert_close(actual, expected)

    def grads(t):
        return torch.autograd.grad(t.square().sum(), (x, y), create_graph=True)

    a, b = grads(actual), grads(expected)
    torch.testing.assert_close(a, b)
    torch.testing.assert_close(grads(a[0]), grads(b[0]))
    empty = f(x, y[:0], index[:0])
    assert empty.shape == expected.shape and not empty.requires_grad


def test_options_must_follow_every_operand():
    js = pytest.importorskip("jsonschema")
    schema = json.loads((EXAMPLES / "recipe.schema.json").read_text())
    doc = load_recipe(EXAMPLES / "indexed_attention.yaml")
    line = next(o for o in doc["blocks"]["update"]["ops"] if o[0] == "response")
    line[-1], line[-2] = line[-2], line[-1]
    assert not js.Draft202012Validator(schema).is_valid(doc)
    with pytest.raises(ValueError):
        check_recipe(doc)


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="dense FP32 force comparison on CUDA"
)
def test_dense_indexed_attention_force_roundoff():
    layers, params = recipe_pipeline(EXAMPLES / "indexed_attention.yaml")
    torch.manual_seed(142)
    data = make_batch(random_molecules(107, [384], density=0.12), torch.float32)
    batch = {k: v.cuda() if torch.is_tensor(v) else v for k, v in data.items()}

    def model(optimize):
        m = (
            build("recipe", layers, dict(params, optimize=optimize))
            .cuda()
            .eval()
            .requires_grad_(False)
        )
        compile_layers(m, enabled=False)
        return m

    def run(m):
        out = m(dict(batch, Ra=batch["Ra"].detach().requires_grad_()))
        return out["E"].detach(), out["Fa"].detach()

    ref, fast = model(False), model(True)
    fast.load_state_dict(ref.state_dict())
    torch.testing.assert_close(run(fast), run(ref), atol=2e-4, rtol=2e-4)


@pytest.mark.parametrize(
    "name,expected",
    [
        (
            "indexed_attention",
            {"sparse_head_dot", "sparse_weighted_sum", "factor_contraction"},
        ),
        (
            "order_attention",
            {"gather_degree_rotate", "rotate_before_map", "so2_packed"},
        ),
    ],
)
def test_local_kernel_grouping_leaves_room_for_graph_rewrites(name, expected):
    model = build_recipe(load_recipe(EXAMPLES / (name + ".yaml")))
    report = explain_rewrites(model, max_variants=128, algebra=True)
    assert not report["truncated"]
    observed = {rule for row in report["candidates"] for rule in row["operations"]}
    assert expected | {"contract_kernel"} <= observed
