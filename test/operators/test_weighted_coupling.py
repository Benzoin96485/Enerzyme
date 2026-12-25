"""Grouped dynamic and shared angular projections across native and declarative models."""

import json

import pytest
import torch
from e3nn import o3

from enerzyme.models._e3nn_codegen import traceable_e3nn_kernels
from enerzyme.models.mp.equivariant.weighted_product import (
    _compatible,
    weighted_product,
)
from enerzyme.models.mp.fusion import compile_layers
from enerzyme.models.mp.fusion_cost import FORMAT, FusionPolicy, trace_fusions
from enerzyme.models.mp.recipe import (
    build_recipe,
    check_recipe,
    explain_contractions,
    load_recipe,
)
from enerzyme.models.mp.recipe.irreps import _tp_paths
from enerzyme.models.mp.recipe.products import Coupling
from ..helpers.recipe_line import CONFIG, binding_pair, evaluate
from enerzyme.diagnostics.harness import build, make_batch, random_molecules, recipe_pipeline
from ..recipes.test_recipe import full_model

RECIPES = CONFIG / "recipes"
EXAMPLE = RECIPES / "weighted_paths.yaml"
MIXING = RECIPES / "channel_mixing.yaml"
METHODS = ("project_uvu", "factor_uvu")


@pytest.fixture(autouse=True)
def seed():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        yield


@pytest.mark.parametrize("shared", [True, False])
@pytest.mark.parametrize("specialized", [True, False])
@pytest.mark.parametrize("rows", [0, 4])
def test_reordered_path_banks_and_second_derivatives(shared, specialized, rows):
    left, right = o3.Irreps("2x0e+2x1o"), o3.Irreps("1x0e+3x1o")
    # Distinct slots of the same type and two paths accumulating into each
    # of the first two slots. These paths use different right widths.
    out = o3.Irreps("2x0e+2x1o+2x2e+2x1o")
    paths = ((1, 1, 2), (0, 1, 3), (1, 0, 1), (0, 0, 0), (1, 1, 0), (0, 1, 1))
    tp = o3.TensorProduct(
        left,
        right,
        out,
        [(*p, "uvu", True) for p in paths],
        shared_weights=shared,
        internal_weights=shared,
        _specialized_code=specialized,
    ).double()
    product = Coupling(
        left, right, out, paths, "uvu", "shared" if shared else "row", "component"
    )
    plans = [product.projection(method) for method in METHODS]
    state = tp.state_dict()
    for name, value in state.items():
        if "_w3j_" in name:
            value.normal_()
    tp.load_state_dict(state, strict=True, assign=True)

    def sample(width):
        return torch.randn(rows, 2 * width, dtype=torch.double)[:, ::2].requires_grad_()

    x, y = sample(left.dim), sample(right.dim)
    w = tp.weight if shared else sample(tp.weight_numel)
    weights = None if shared else w

    def values(plan):
        z = (
            tp(x, y, weights)
            if plan is None
            else weighted_product(tp, x, y, weights, plan)
        )
        first = torch.autograd.grad(z.square().sum(), (x, y, w), create_graph=True)
        second = torch.autograd.grad(sum(t.square().sum() for t in first), (x, y, w))
        return z, first, second

    expected = values(None)
    for plan in plans:
        assert _compatible(tp, tp, plan)
        torch.testing.assert_close(values(plan), expected, atol=1.0e-9, rtol=1.0e-9)


@pytest.mark.parametrize("method", METHODS)
def test_weighted_projection_fullgraph(method):
    left, right, output = map(o3.Irreps, ("2x1o", "3x1o", "2x0e+2x2e"))
    paths = ((0, 0, 1), (0, 0, 0))
    with traceable_e3nn_kernels():
        tp = o3.TensorProduct(
            left,
            right,
            output,
            [(*p, "uvu", True) for p in paths],
            shared_weights=False,
            internal_weights=False,
        ).double()
    plan = Coupling(left, right, output, paths, "uvu", "row", "component").projection(
        method
    )
    inputs = tuple(
        torch.randn(4, n, dtype=torch.double, requires_grad=True)
        for n in (left.dim, right.dim, tp.weight_numel)
    )

    def apply(x, y, w):
        return weighted_product(tp, x, y, w, plan)

    def values(fn):
        z = fn(*inputs)
        return z, torch.autograd.grad(z.square().sum(), inputs)

    try:
        compiled = torch.compile(apply, backend="aot_eager", fullgraph=True)
        torch.testing.assert_close(values(compiled), values(tp), rtol=1e-10, atol=1e-10)
    finally:
        torch.compiler.reset()


def test_explicit_accumulator_needs_equal_left_channel_counts():
    with pytest.raises(ValueError, match="equal left widths"):
        _tp_paths(
            o3.Irreps("2x0e+3x1o"),
            o3.Irreps("0e+1o"),
            o3.Irreps("0e"),
            {"paths": [[0, 0, 0], [1, 1, 0]]},
        )


def test_incompatible_instruction_order_preserves_live_module():
    inputs = o3.Irreps("1o")
    output = o3.Irreps("0e+2e")
    paths = ((0, 0, 0), (0, 0, 1))
    tp = o3.TensorProduct(
        inputs,
        inputs,
        output,
        [(*p, "uvu", True) for p in reversed(paths)],
        shared_weights=False,
        internal_weights=False,
    )
    plan = Coupling(
        inputs, inputs, output, paths, "uvu", "row", "component"
    ).projection("project_uvu")
    assert not _compatible(tp, tp, plan)
    x, y, w = torch.randn(5, 3), torch.randn(5, 3), torch.randn(5, 2)
    with trace_fusions() as rows:
        rows.append(dict(workload={"rule": "recipe_contractions"}, selected=True))
        actual = weighted_product(tp, x, y, w, plan)
    assert not rows[0]["selected"] and rows[0]["reason"] == "backend declined"
    torch.testing.assert_close(actual, tp(x, y, w), atol=0, rtol=0)


def test_explicit_paths_have_independent_radial_and_output_order():
    spec = load_recipe(EXAMPLE)
    data = explain_contractions(build_recipe(spec))["update"]
    row = next(t for t in data if t["output"] == "messages")
    assert row["weight_axes"] == ("row", "u", "v")
    assert row["equation"] == "ui,vj,ijk,uv->uk"
    assert [p["weight"]["offset"] for p in row["paths"]] == [0, 16, 32, 48, 64]
    group = row["projection_groups"][0]
    assert group["inputs"] == (1, 1) and group["channels"] == (8, 2)
    assert [(p["offset"], p["output"]) for p in group["terms"]] == [(0, 2), (32, 0)]


@pytest.mark.parametrize(
    "change,error",
    [
        ({"paths": []}, "nonempty"),
        ({"paths": [[True, 1, 0]]}, "in-range"),
        ({"paths": [[2, 1, 0]]}, "in-range"),
        ({"paths": [[1, 0, 2]]}, "angular momentum"),
        ({"paths": [[1, 1, 1]]}, "parity"),
        ({"paths": [[1, 1, 0]]}, "every output"),
        ({"paths": [[1, 1, 0], [1, 1, 2], [0, 1, 1], [1, 1, 0]]}, "duplicate"),
        ({"order": "input"}, "explicit paths"),
        ({"l1l2": "<"}, "explicit paths"),
    ],
)
def test_reject_invalid_paths(change, error):
    spec = load_recipe(EXAMPLE)
    op = next(op for op in spec["blocks"]["update"]["ops"] if op[0] == "messages")
    op[-1].update(change)
    with pytest.raises(ValueError, match=error):
        check_recipe(spec)


def test_explicit_paths_json_and_radial_width():
    jsonschema = pytest.importorskip("jsonschema")
    schema = json.loads((RECIPES / "recipe.schema.json").read_text())
    spec = load_recipe(EXAMPLE)
    jsonschema.validate(spec, schema)
    ops = spec["blocks"]["update"]["ops"]
    weights = next(op for op in ops if op[0] == "radial")
    weights[-1][-1] = "5C"
    with pytest.raises(ValueError, match="80 scalar weights"):
        check_recipe(spec)
    next(op for op in ops if op[0] == "messages")[-1]["order"] = "input"
    assert not jsonschema.Draft202012Validator(schema).is_valid(spec)


def _mixing_spec(name):
    spec = load_recipe(MIXING)
    ops = spec["blocks"]["update"]["ops"]
    message = next(op for op in ops if op[0] == "message")
    if name == "mixing_implicit":
        message[-1] = message[-1]["out"]
    if name in ("mixing_shared", "mixing_window"):
        message.pop(4)
        ops[:] = [op for op in ops if op[0] not in ("radial", "weights")]
    pooled = next(op for op in ops if op[0] == "pooled")
    if name == "mixing_window":
        ops.insert(ops.index(pooled), ["scaled", "irreps_scale", "message", "window"])
        pooled[2] = "scaled"
    if name == "mixing_sender":
        pooled[1] = "sum_sender"
    if name == "mixing_triplets":
        spec["triplets"] = dict(kind="receiver", window_exponent=5)
        pos = ops.index(message)
        ops[pos:pos] = [
            ["left", "incoming", "source"],
            ["right", "outgoing", "filter"],
            ["bank", "incoming", "weights"],
        ]
        message[2:5] = ["left", "right", "bank"]
        pos = ops.index(pooled)
        ops[pos:pos] = [
            ["scaled", "irreps_scale", "message", "triplet_window"],
            ["bonds", "sum_triplets", "scaled"],
        ]
        pooled[2] = "bonds"
    return spec


def _pair(name):
    if name.startswith("mixing"):
        return None, full_model(_mixing_spec(name), True).double()
    if name == "explicit":
        return None, full_model(load_recipe(EXAMPLE), True).double()
    if name.startswith("recipe_"):
        return None, build(
            "recipe", *recipe_pipeline(CONFIG / (name + ".yaml"))
        ).double()
    if name == "equflash":
        return binding_pair(
            name,
            build_params=dict(dim_embedding=16, e3nn_codegen="dual"),
            num_layers=3,
            lmax=3,
            radial_hidden=[8],
        )
    return binding_pair(name)


@pytest.mark.parametrize(
    "name",
    [
        "explicit",
        "mixing",
        "mixing_shared",
        "mixing_implicit",
        "mixing_window",
        "mixing_sender",
        "mixing_triplets",
        "recipe_equiformer",
        "recipe_equflash",
        "equiformer",
        "equflash",
        "nequip",
        "botnet",
        "mace",
        "mace_polar",
        "tace",
    ],
)
def test_mixed_derivative_replay(name):
    native, model = _pair(name)
    if name == "equiformer":
        with torch.no_grad():
            for k, p in model.named_parameters():
                if k.endswith(".offset") or ("fctp_" in k and ".bias." in k):
                    p.normal_()
        native.load_state_dict(model.state_dict(), strict=True)
    if name in ("equiformer", "recipe_equiformer"):
        cases = {
            r["channel_mix"]
            for block in explain_contractions(model).values()
            for r in block
            if "channel_mix" in r
        }
        assert cases == ({"scalar"} if native is not None else {"unit"})
    keys = tuple(model.state_dict())
    data = make_batch(random_molecules(31, [4, 3, 1]), torch.double)
    compile_layers(model, policy=FusionPolicy(algebra=True))

    def step(net):
        torch.manual_seed(43)
        out = evaluate(net, data)
        return out, {k: p.grad for k, p in net.named_parameters()}

    with trace_fusions() as rows:
        reference = step(model)
    if native is not None:
        torch.testing.assert_close(reference, step(native), atol=1.0e-8, rtol=1.0e-8)
    # Exercise both the projection by itself and its composition with
    # existing scatter / attention and radial projection rewrites.
    companions = {
        "equflash": {"scalar_tp_sum"},
        "equiformer": {"irreps_weighted_sum", "radial_projection"},
    }
    variants = [] if name.startswith("mixing") else [{method} for method in METHODS]
    if name not in ("equiformer", "recipe_equiformer"):
        variants.append({"reduce_product"})
    if name.startswith("mixing") or name in (
        "nequip",
        "mace",
        "mace_polar",
        "botnet",
        "equiformer",
        "recipe_equiformer",
    ):
        variants.append({"project_uvw"})
    if name in companions:
        variants.extend({method} | companions[name] for method in METHODS)
    for rules in variants:
        row = next(e for e in rows if set(e["workload"]["operations"]) == rules)
        if rules == {"project_uvw"} and name in (
            "nequip",
            "mace",
            "mace_polar",
            "botnet",
            "equiformer",
            "recipe_equiformer",
        ):
            assert row["node_local"]
        else:
            assert row["workspace_bytes"] > 0 and not row["node_local"]
        record = dict(
            row, verified=True, plain_ms=[2.0] * 3, candidate_ms=[1.0] * 3, first_ms=1.0
        )
        config = dict(
            format=FORMAT, algebra=True, search_strategy="coverage", records=[record]
        )
        budget = max(1, row["workspace_bytes"])
        if name == "explicit":
            compile_layers(
                model, policy=FusionPolicy(config, workspace_bytes=budget - 1)
            )
            with trace_fusions() as declined:
                step(model)
            assert not any(e["selected"] for e in declined)
        compile_layers(model, policy=FusionPolicy(config, workspace_bytes=budget))
        with trace_fusions() as events:
            actual = step(model)
        assert [e["workload"] for e in events if e["selected"]] == [row["workload"]]
        torch.testing.assert_close(actual, reference, atol=1.0e-8, rtol=1.0e-8)
        assert tuple(model.state_dict()) == keys
        if name in ("mixing", "mixing_window", "mixing_triplets"):
            # Exercise both signs of parity and a translation on the installed graph.
            rotation = data["Ra"].new_tensor(
                [[0.6, 0.8, 0], [-0.8, 0.6, 0], [0, 0, -1]]
            )
            moved = evaluate(model, dict(data, Ra=data["Ra"] @ rotation + 0.2))
            torch.testing.assert_close(moved["E"], actual[0]["E"], atol=1e-8, rtol=1e-8)
            torch.testing.assert_close(
                moved["Fa"], actual[0]["Fa"] @ rotation, atol=1e-8, rtol=1e-8
            )
    if native is not None:
        native.load_state_dict(model.state_dict(), strict=True)


def test_uvw_path_widths_and_report():
    spec = load_recipe(MIXING)
    jsonschema = pytest.importorskip("jsonschema")
    schema = json.loads((RECIPES / "recipe.schema.json").read_text())
    jsonschema.validate(spec, schema)
    row = next(
        t
        for t in explain_contractions(build_recipe(spec))["update"]
        if t["output"] == "message"
    )
    assert row["weight_axes"] == ("row", "u", "v", "w")
    assert row["equation"] == "ui,vj,ijk,uvw->wk"
    assert [p["weight"] for p in row["paths"]] == [
        {"offset": 0, "shape": (4, 2, 2)},
        {"offset": 16, "shape": (4, 2, 3)},
        {"offset": 40, "shape": (4, 2, 3)},
    ]
    assert row["shared_pairs"] == ((0, 2),)
    shared = build_recipe(_mixing_spec("mixing_shared"))
    rec = next(
        t for t in explain_contractions(shared)["update"] if t["output"] == "message"
    )
    assert rec["weight_axes"] == ("u", "v", "w")
    assert rec["paths"] == row["paths"]
    ops = spec["blocks"]["update"]["ops"]
    radial = next(op for op in ops if op[0] == "radial")
    radial[-1][-1] = 63
    with pytest.raises(ValueError, match="64 scalar weights"):
        check_recipe(spec)
    message = next(op for op in ops if op[0] == "message")
    message[-1]["paths"].append([0, 0, 0])
    assert not jsonschema.Draft202012Validator(schema).is_valid(spec)
    with pytest.raises(ValueError, match="duplicate irreps_fc"):
        check_recipe(spec)


def test_no_pool_when_edge_value_is_observed():
    from enerzyme.models.mp.recipe.rules import matches

    spec = load_recipe(MIXING)
    ops = spec["blocks"]["update"]["ops"]
    pos = next(i for i, op in enumerate(ops) if op[0] == "pooled")
    ops[pos][0] = "first"
    ops[pos + 1 : pos + 1] = [
        ["also", "sum_sender", "message"],
        ["pooled", "add", "first", "also"],
    ]
    program = check_recipe(spec)[1]["update"]
    assert not any(
        rule.name == "reduce_product"
        for rule, _ in matches(program, True, algebra=True)
    )
    assert not any(
        rule.name == "reduce_product"
        for rule, _ in matches(
            check_recipe(load_recipe(MIXING))[1]["update"], False, algebra=True
        )
    )


@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("n", [0, 7])
@pytest.mark.parametrize("specialized", [False, True])
def test_full_product_pooling_and_mixed_derivatives(shared, n, specialized):
    from enerzyme.models.mp.ops.scatter import scatter_sum

    left, right, out = map(o3.Irreps, ("2x0e+3x1o", "2x0e+2x1o", "3x0e+2x2e+1x1o+2x3o"))
    paths = ((1, 1, 1), (0, 0, 0), (1, 0, 2), (0, 1, 2), (1, 1, 0))
    with traceable_e3nn_kernels():
        layer = o3.TensorProduct(
            left,
            right,
            out,
            [(*p, "uvw", True) for p in paths],
            shared_weights=shared,
            internal_weights=shared,
            _specialized_code=specialized,
        ).double()
    product = Coupling(
        left, right, out, paths, "uvw", "shared" if shared else "row", "component"
    )

    def sample(width):
        return torch.randn(n, width * 2, dtype=torch.double)[:, ::2].requires_grad_()

    x, y = sample(left.dim), sample(right.dim)
    index = torch.arange(n) % 3
    weights = None if shared else sample(layer.weight_numel)
    variables = (x, y, layer.weight if shared else weights)

    def run(plan):
        if plan is None:
            z = scatter_sum(layer(x, y, weights), index, 4)
        else:
            assert _compatible(layer, layer, plan)
            z = weighted_product(layer, x, y, weights, plan, index=index, size=4)
        assert not torch.count_nonzero(z[:, -14:])
        assert not torch.count_nonzero(z[3])
        if n == 0:
            assert not z.requires_grad
            return z
        first = torch.autograd.grad(z.square().sum(), variables, create_graph=True)
        second = torch.autograd.grad(sum(t.square().sum() for t in first), variables)
        return z, first, second

    torch.testing.assert_close(
        run(product.projection("reduce_uvw")), run(None), atol=1e-9, rtol=1e-9
    )


@pytest.mark.parametrize("mode,shared", [("uvu", False), ("uvw", False), ("uvw", True)])
def test_pool_fullgraph_and_packing(mode, shared, monkeypatch):
    from enerzyme.models.mp.equivariant import weighted_product as implementation
    from enerzyme.models.mp.ops.scatter import scatter_sum

    left, right, out = map(o3.Irreps, ("3x0e+3x1o", "2x0e+2x1o", "3x0e+3x1o+3x2e"))
    paths = ((1, 1, 2), (0, 0, 0), (1, 1, 0), (0, 1, 1))
    with traceable_e3nn_kernels():
        layer = o3.TensorProduct(
            left,
            right,
            out,
            [(*p, mode, True) for p in paths],
            shared_weights=shared,
            internal_weights=shared,
        ).double()
    plan = Coupling(
        left, right, out, paths, mode, "shared" if shared else "row", "component"
    ).projection("reduce_" + mode)
    index = torch.tensor([0, 2, 2, 0, 3])
    inputs = tuple(
        torch.randn(5, n, dtype=torch.double, requires_grad=True)
        for n in (left.dim, right.dim, 1 if shared else layer.weight_numel)
    )

    def apply(x, y, w):
        if shared:
            return weighted_product(
                layer, x, y, None, plan, index=index, size=5, window=w
            )
        return weighted_product(layer, x, y, w, plan, index=index, size=5)

    def check(z):
        variables = (*inputs, layer.weight) if shared else inputs
        return z, torch.autograd.grad(z.square().sum(), variables)

    edges = layer(*inputs[:2]) * inputs[2] if shared else layer(*inputs)
    expected = check(scatter_sum(edges, index, 5))
    calls = []

    def capture(src, *args):
        calls.append(src.shape[-1])
        return scatter_sum(src, *args)

    with monkeypatch.context() as patch:
        patch.setattr(implementation, "scatter_sum", capture)
        torch.testing.assert_close(check(apply(*inputs)), expected)
    # Shared banks pool the angular columns before channel mixing.
    assert calls == ([1, 3, 6] if shared else [12, 18])
    try:
        compiled = torch.compile(apply, backend="aot_eager", fullgraph=True)
        torch.testing.assert_close(check(compiled(*inputs)), expected)
    finally:
        torch.compiler.reset()


@pytest.mark.parametrize("conditioning", ["species", "dense", "unit", "scalar"])
def test_scalar_conditioning_keeps_learned_attributes_differentiable(conditioning):
    left = o3.Irreps("2x0e+3x1o")
    right = o3.Irreps("1x0e" if conditioning in ("unit", "scalar") else "4x0e")
    out = o3.Irreps("3x0e+2x1o")
    tp = o3.FullyConnectedTensorProduct(left, right, out).double()
    plan = Coupling(
        left, right, out, ((0, 0, 0), (1, 0, 1)), "uvw", "shared", "component"
    ).projection("project_uvw", conditioning=conditioning)
    labels = torch.tensor([1, 3, 1, 0])
    x = torch.randn(4, left.dim, dtype=torch.double, requires_grad=True)
    if conditioning == "unit":
        y = x.new_ones(4, 1)
    elif conditioning == "species":
        y = torch.nn.functional.one_hot(labels, right.dim).double()
    else:
        y = torch.randn(4, right.dim, dtype=torch.double, requires_grad=True)

    def derivatives(z):
        args = (x, tp.weight, y) if y.requires_grad else (x, tp.weight)
        first = torch.autograd.grad(z.square().sum(), args, create_graph=True)
        second = torch.autograd.grad(sum(t.square().sum() for t in first), args)
        return z, first, second

    def run(selected):
        with trace_fusions() as rows:
            rows.append(dict(workload={"rule": "recipe_contractions"}, selected=True))
            z = weighted_product(tp, x, y, None, plan, species=labels)
        assert rows[0]["selected"] is selected
        torch.testing.assert_close(
            derivatives(z), derivatives(tp(x, y)), atol=1e-10, rtol=1e-10
        )

    run(True)
    if conditioning in ("unit", "species"):
        # A caller explicitly requesting gradients through a previously
        # constant port must get the full tensor product.
        y.requires_grad_()
        run(False)


@pytest.mark.parametrize("shared", [True, False])
def test_only_shared_attributes_need_a_species_index(shared):
    spec = load_recipe(MIXING)
    spec["element_types"] = 4
    message = ["maps", "irreps_fc", "x", "attributes", "Cx0e"]
    ops = [message, [["updated"], "irreps_unpack", "maps"]]
    if not shared:
        ops.insert(0, ["bank", "linear", "x", 64])
        message.insert(-1, "bank")
    spec["blocks"]["update"]["ops"] = ops
    program = check_recipe(spec)[1]["update"]
    assert ("_atomic_numbers" in program.fixed_inputs) == shared
    rows = explain_contractions(build_recipe(spec))["update"]
    product = next(r for r in rows if r["output"] == "maps")
    assert product["channel_mix"] == ("species" if shared else "row")
