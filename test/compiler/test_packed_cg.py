"""Live row-independent channel banks and measured CPU replay."""

from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import yaml

from enerzyme.models.mp.equivariant import _packed_cg as packed
from enerzyme.models.mp.equivariant.e3nn.channel_product import ChannelTensorProduct
from enerzyme.models.mp.equivariant.product_ladder import SparseCGProduct
from enerzyme.models.mp.equivariant.product_sum import RetryProducts, channel_product
from enerzyme.models.mp.fusion import compile_layers
from enerzyme.models.mp.fusion_cost import FusionPolicy, trace_fusions
from enerzyme.models.mp.nn.md_kernels import channel_product_kernels
from scripts.benchmarks.architectures.bench_references import _require_dispatch
from ..helpers.recipe_line import evaluate
from ..bindings.test_recipe_allegro_binding import _pair as allegro
from ..bindings.test_recipe_grace_binding import _pair as grace
from enerzyme.diagnostics.harness import make_batch, random_molecules


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
@pytest.mark.parametrize("mode", ["tower", "scalar", "channel", "shared"])
def test_live_coupling_table_values_derivatives_and_reload(mode, dtype):
    torch.manual_seed(123)
    n, u = 6, 3

    def rows(*dims):
        return torch.randn(*dims, 2, dtype=dtype)[..., 1].requires_grad_()

    if mode in ("tower", "scalar"):
        layer = SparseCGProduct(u, 2, 2, 0 if mode == "scalar" else 2)
        left = [rows(n, u, d) for d in (1, 3, 5)]
        right = left if mode == "scalar" else [rows(n, u, d) for d in (1, 3, 5)]
        xs = left if left is right else left + right
    else:
        layer = ChannelTensorProduct("0e+1o+2e", "0e+1o+2e", "0e+1e+1o+2e", u, mode == "channel")
        left, right = rows(n, layer.pair_width), rows(n, layer.environment_width)
        xs = [left, right]
    layer.to(dtype=dtype)
    directions = [torch.randn_like(x) for x in xs]

    def check(output):
        if isinstance(output, list):
            output = torch.cat(output, -1)
        gradients = torch.autograd.grad(output.square().sum(), xs, create_graph=True)
        loss = sum((g * d).sum() for g, d in zip(gradients, directions, strict=True))
        return output, gradients, torch.autograd.grad(loss, (*xs, *layer.parameters()))

    with torch.inference_mode():
        assert packed._project(layer, left, right, None) is not None
    for reload in (False, True):
        if reload:
            # Deliberately noncanonical coefficients, even on exchange partners.
            layer.load_state_dict({k: torch.randn_like(v) for k, v in layer.state_dict().items()})
        expected = check(layer(left, right))
        actual = check(packed.packed_cg(layer, left, right, budget=1 << 26))
        tol = 1.e-10 if dtype == torch.float64 else 1.e-4
        torch.testing.assert_close(actual, expected, rtol=tol, atol=tol)


def test_refuse_unsafe_tables_hooks_partial_inputs_and_over_budget():
    m = SparseCGProduct(2, 2, 2, 2)
    x = [torch.ones(4, 2, d) for d in (1, 3, 5)]
    with patch.object(packed, "backend_workspace") as recorded:
        packed.packed_cg(m, x, x, budget=1 << 24)
    size = recorded.call_args.args[1]
    assert size > 0
    with patch.object(packed, "_slots", side_effect=AssertionError), pytest.raises(RetryProducts):
        packed.packed_cg(m, x, x, budget=size - 1)
    for bad in ([], x[:-1], x[:2] + [x[2].double()]):
        with pytest.raises(RetryProducts):
            packed.packed_cg(m, bad, x, budget=size)
    with m.register_forward_hook(lambda *_: None), pytest.raises(RetryProducts):
        packed.packed_cg(m, x, x, budget=size)
    with torch.autocast("cpu"), pytest.raises(RetryProducts):
        packed.packed_cg(m, x, x, budget=size)
    m.cg_0.requires_grad_()
    with pytest.raises(RetryProducts):
        packed.packed_cg(m, x, x, budget=size)


def test_range_guards_include_intermediates_and_the_bank_adjoint():
    m = SparseCGProduct(1, 2, 2, 2).float()

    def inputs(value):
        return [torch.full((1, 1, 1), value), torch.zeros(1, 1, 3), torch.zeros(1, 1, 5)]

    with torch.no_grad():
        m.path_weight.fill_(1.e-18)
        assert packed._project(m, inputs(1.e-29), inputs(1.e35), None) is None
        m.cg_0.fill_(1.e-10)
        m.path_weight.fill_(1.e-36)
        assert packed._project(m, inputs(1.e17), inputs(1.e17), None) is None
    # Forming the full bank would overflow a component with a zero CG
    # coefficient, giving 0 * infinity in the weight derivative.
    x, y = torch.zeros(512, 5), torch.zeros(512, 5)
    x[:, 0] = y[:, 1] = 1.e18
    layer = ChannelTensorProduct("2e", "2e", "0e", 1).float()
    assert packed._project(layer, x, y, None) is None
    with channel_product_kernels("grouped") as events:
        z = channel_product(layer, x, y)
    assert not events["executed"]
    assert not torch.autograd.grad(z.sum(), layer.tp.weight)[0].any()


def test_manual_schedule_checks_each_angular_projection():
    _, model = allegro(l_max=3)
    batch = make_batch(random_molecules(41, [5, 3]))
    compile_layers(model)
    expected = evaluate(model, batch)
    with channel_product_kernels("grouped") as events:
        actual = evaluate(model, batch)
    _require_dispatch("grouped", events, "allegro")
    assert events["packed_cg"] == len(model.blocks)
    torch.testing.assert_close(actual, expected, atol=1.e-10, rtol=1.e-10)
    with pytest.raises(ValueError, match="packed coupling"):
        _require_dispatch("grouped", dict(events, packed_cg=1), "allegro")


@pytest.mark.parametrize("name", ["allegro", "grace"])
def test_matched_programs_use_the_same_candidate_for_force_loss(name):
    _, model = allegro(l_max=2) if name == "allegro" else grace("1L")
    batch = make_batch(random_molecules(63, [6, 4]))
    policy = FusionPolicy(algebra=True, max_variants=1)
    compile_layers(model, policy=policy)
    with trace_fusions() as report:
        expected = evaluate(model, batch)
    gradients = [p.grad for p in model.parameters()]
    key, = [r["workload"] for r in report if r["workload"].get("operations") == ["packed_cg"]]
    policy._trial = key
    with trace_fusions() as trial:
        actual = evaluate(model, batch)
    row, = [r for r in trial if r["workload"] == key]
    assert row["selected"] and 0 < row["backend_workspace_bytes"] <= policy.workspace_bytes
    torch.testing.assert_close(actual, expected, atol=1.e-10, rtol=1.e-10)
    torch.testing.assert_close([p.grad for p in model.parameters()], gradients, atol=1.e-9, rtol=1.e-9)


@pytest.mark.parametrize("channels", [True, False])
@pytest.mark.parametrize("kind", ["regular", "scalar", "split", "permuted", "padded", "padded_split"])
def test_shared_endpoint_preserves_rows_and_second_derivatives(kind, channels):
    torch.manual_seed(41)
    layer = ChannelTensorProduct("1o+2e", "0e+1o+2e", "0e" if kind == "scalar" else "0e+1o+2e", 3, channels).double()
    nodes = 11
    index = torch.arange(nodes).repeat_interleave(5)
    if kind == "split":
        # One long row, short rows and empty rows.
        index = torch.tensor([2] * 44 + [3, 10] * 4)
    if kind == "padded":
        index = torch.arange(nodes).repeat_interleave(17)[:-3]
    if kind == "padded_split":
        index = torch.tensor([0] * 57 + list(range(1, 9)) * 4)
    if kind != "regular":
        index = index[torch.randperm(len(index))].to(torch.int32)
        index[::2] -= nodes
    x = torch.randn(len(index), layer.pair_width, 2, dtype=torch.double)[..., 1].requires_grad_()
    y = torch.randn(nodes, layer.environment_width, 2, dtype=torch.double)[..., 0].requires_grad_()
    dx, dy = torch.randn_like(x), torch.randn_like(y)

    def check(z):
        gx, gy = torch.autograd.grad(z.square().sum(), (x, y), create_graph=True)
        loss = (gx * dx).sum() + (gy * dy).sum()
        return z, gx, gy, torch.autograd.grad(loss, (x, y, *layer.parameters()))

    pad = kind.startswith("padded")
    if pad:
        args = (index, True, nodes, len(index), 8, 9, None)
        exact, wide = packed._indexed_rows(*args), packed._indexed_rows(*args, pad=True)
        assert exact.rows * exact.width < wide.rows * wide.width <= 2 * len(index)
        assert (wide.blocks is None) == (kind == "padded")
    opts = dict(right_index=index, indexed=True, python_index=kind != "regular", pad=pad)
    with patch.object(packed, "backend_workspace") as workspace:
        actual = check(packed.packed_cg(layer, x, y, budget=1 << 27, **opts))
    torch.testing.assert_close(actual, check(layer(x, y[index])), atol=1.e-10, rtol=1.e-10)
    with pytest.raises(RetryProducts):
        packed.packed_cg(layer, x, y, budget=workspace.call_args.args[1] - 1, **opts)
    with torch.no_grad():
        for p in layer.parameters():
            p.mul_(.4)
        for b in layer.buffers():
            if b.is_floating_point():
                b.mul_(.7)
    torch.testing.assert_close(check(packed.packed_cg(layer, x, y, budget=1 << 27, **opts)),
                               check(layer(x, y[index])), atol=1.e-10, rtol=1.e-10)


@pytest.mark.parametrize("out", ["0e", "0e+2e"])
def test_indexed_adjoint_range_before_endpoint_reduction(out):
    layer = ChannelTensorProduct("0e+2e", "0e+2e", out, 1).float()
    with torch.no_grad():
        layer.tp.weight.fill_(.5)
    x = torch.zeros(800, layer.pair_width, dtype=torch.float32)
    y = torch.zeros(1, layer.environment_width, dtype=torch.float32)
    x[:, 0], y[:, 0] = 1.e18, .5
    idx = torch.zeros(len(x), dtype=torch.long)
    inputs = x.requires_grad_(), y.requires_grad_(), layer.tp.weight
    loss = layer(x, y[idx]).square().sum()
    assert loss.isfinite() and all(t.isfinite().all() for t in torch.autograd.grad(loss, inputs))
    with pytest.raises(RetryProducts):
        packed.packed_cg(layer, x, y, right_index=idx, indexed=True, budget=32 << 20)


@pytest.mark.parametrize("indexed", [True, False])
def test_orthogonal_inputs_do_not_overflow_a_zero_coefficient_adjoint(indexed):
    layer = ChannelTensorProduct("0e+2e", "0e+2e", "0e", 1).float()
    with torch.no_grad():
        layer.tp.weight.fill_(1.)
    x = torch.zeros(8, layer.pair_width, dtype=torch.float32)
    y = torch.zeros(1, layer.environment_width, dtype=torch.float32)
    x[:, 0] = y[:, 0] = 1.e8
    x[:, 1], y[:, 2] = 5.e11, 1.e12
    idx = torch.zeros(len(x), dtype=torch.long)
    # The large components never multiply in the scalar dot product.
    loss = layer(x, y[idx]).square().sum()
    grad, = torch.autograd.grad(loss, layer.tp.weight)
    assert loss.isfinite() and grad.isfinite().all() and grad[1] == 0
    with pytest.raises(RetryProducts):
        packed.packed_cg(layer, x, y, right_index=idx, indexed=indexed, budget=32 << 20)
    with torch.no_grad():
        value = packed.packed_cg(layer, x, y, right_index=idx, indexed=indexed, budget=32 << 20)
        torch.testing.assert_close(value, layer(x, y[idx]))


def test_indexed_coupling_guards_fail_before_gather_or_histogram():
    layer = ChannelTensorProduct("0e+1o+2e", "0e+1o+2e", "0e+2e", 2).float()
    x, y = torch.randn(4, layer.pair_width), torch.randn(3, layer.environment_width)
    valid = torch.tensor([0, 1, 1, 2])

    def call(idx=valid, **kw):
        return packed.packed_cg(layer, x, y, right_index=idx, indexed=True, **kw)

    with patch.object(torch, "bincount", side_effect=AssertionError):
        for bad in (None, valid[:-1], valid.float(), valid.view(2, 2), valid - 1, valid + 2**55):
            with pytest.raises(RetryProducts):
                call(bad, budget=1 << 25)
        with pytest.raises(RetryProducts):
            call(valid - 4, python_index=True, budget=1 << 25)
        with pytest.raises(RetryProducts):
            call(budget=16)
    with layer.register_forward_hook(lambda *_: None), pytest.raises(RetryProducts):
        call(budget=1 << 25)
    with torch.autocast("cpu"), pytest.raises(RetryProducts):
        call(budget=1 << 25)
    assert torch.isfinite(call(budget=1 << 25)).all()


def test_private_gather_is_an_independent_measured_choice():
    _, net = allegro(l_max=2)
    data = make_batch(random_molecules(46, [4, 6]))
    policy = FusionPolicy(algebra=True)
    compile_layers(net, policy=policy)
    with trace_fusions() as events:
        expected = evaluate(net, data)
    before = [p.grad for p in net.parameters()]
    trials = {tuple(row["workload"].get("operations", [])): row["workload"] for row in events}
    selected = trials["indexed_cg",]
    assert selected["graph_id"] != trials["packed_cg",]["graph_id"]
    assert {e for _, e, *_ in selected["indexed_endpoints"]} == {"receiver"} and selected["indexed_layout"]
    policy._trial = selected
    with trace_fusions() as hits:
        observed = evaluate(net, data)
    row, = [r for r in hits if r["workload"] == selected]
    assert row["selected"] and 0 < row["backend_workspace_bytes"] <= policy.workspace_bytes
    torch.testing.assert_close(observed, expected, atol=1.e-10, rtol=1.e-10)
    torch.testing.assert_close([p.grad for p in net.parameters()], before, atol=1.e-9, rtol=1.e-9)
    with patch.object(packed, "_indexed_rows", return_value=None), trace_fusions() as misses:
        reference = evaluate(net, data)
    torch.testing.assert_close(reference, expected, rtol=0., atol=0.)
    assert not any(r["selected"] for r in misses if r["workload"] == selected)


def test_self_coupling_keeps_shared_gather_and_optimizes_next_endpoint():
    from enerzyme.certification import load_model
    from .test_recipe_search import batch, measured, step

    path = Path(__file__).resolve().parents[2] / "example/compiler/indexed_channels.yaml"
    spec = yaml.safe_load(path.read_text())
    mixed = next(op for op in spec["blocks"]["update"]["ops"] if op[0] == "mixed")
    mixed[2] = mixed[3]  # Both operands are the same sender gather.
    net = load_model(spec, dtype=torch.double, init_seed=43).train()
    data = batch(5)
    expected, _ = step(net, data)
    compile_layers(net, policy=FusionPolicy(algebra=True))
    _, events = step(net, data)
    trial, = [t for t in events if t["workload"].get("operations") == ["indexed_cg"]]
    assert trial["workload"]["indexed_endpoints"] == [[0, "receiver", 9, 1]]
    compile_layers(net, policy=FusionPolicy(dict(measured(trial), algebra=True)))
    actual, replay = step(net, data)
    assert [t["workload"] for t in replay if t["selected"]] == [trial["workload"]]
    torch.testing.assert_close(actual, expected, atol=1.e-9, rtol=1.e-9)


def test_indexed_example_replay_needs_both_endpoint_layouts():
    from enerzyme.certification import load_model
    from .test_recipe_search import batch, measured, step

    path = Path(__file__).resolve().parents[2] / "example/compiler/indexed_channels.yaml"
    model = load_model(path, dtype=torch.double, init_seed=43).train()
    compile_layers(model, policy=FusionPolicy(algebra=True))
    data = batch(6)
    # Two incoming and outgoing edges per center, grouped by receiver.
    data.update(idx_i=torch.arange(6).repeat_interleave(2),
                idx_j=torch.tensor([1, 5, 0, 2, 1, 3, 2, 4, 3, 5, 0, 4]))
    expected, trials = step(model, data)
    trial, = [t for t in trials if t["workload"].get("operations") == ["indexed_cg"]]
    key = trial["workload"]
    assert key["indexed_endpoints"] == [[0, "receiver", 9, 1], [0, "sender", 9, 9]]
    assert len(key["sites"]) == 2 and len(key["indexed_layout"]) == 2
    profile = dict(measured(trial), algebra=True)
    compile_layers(model, policy=FusionPolicy(profile))
    actual, replay = step(model, data)
    assert [t["workload"] for t in replay if t["selected"]] == [key]
    torch.testing.assert_close(actual, expected, atol=1.e-9, rtol=1.e-9)

    shuffled = {k: data[k].flip(0) for k in ("idx_i", "idx_j")}
    changed = data["idx_j"].clone()
    changed[0] = 2
    for diff in (shuffled, dict(idx_j=changed)):
        _, skipped = step(model, dict(data, **diff))
        assert not any(t["selected"] for t in skipped)
    compile_layers(model, policy=FusionPolicy(profile, workspace_bytes=1))
    with patch.object(torch, "bincount", side_effect=AssertionError):
        _, skipped = step(model, data)
    assert not any(t["selected"] for t in skipped)


def test_indexed_layout_after_block_cutoff():
    from enerzyme.certification import load_model
    from .test_recipe_search import batch, measured, step

    path = Path(__file__).resolve().parents[2] / "example/compiler/indexed_channels.yaml"
    spec = yaml.safe_load(path.read_text())
    spec["blocks"]["update"]["cutoff"] = 1.3
    model = load_model(spec, dtype=torch.double, init_seed=43).train()
    compile_layers(model, policy=FusionPolicy(algebra=True))
    # Both graphs have 12 parent edges and 6 local edges. Only the
    # degree histogram distinguishes a chain from a three-armed star.
    chain = batch(4)
    chain["Ra"] = torch.zeros(4, 3, dtype=torch.double)
    chain["Ra"][:, 0] = torch.arange(4)
    star = dict(chain, Ra=torch.cat((torch.zeros(1, 3), torch.eye(3))).double())
    _, events = step(model, chain)
    row, = [t for t in events if t["workload"].get("operations") == ["indexed_cg"]]
    compile_layers(model, policy=FusionPolicy(dict(measured(row), algebra=True)))
    _, hits = step(model, chain)
    _, misses = step(model, star)
    assert any(t["selected"] for t in hits)
    assert not any(t["selected"] for t in misses)


def test_indexed_span_keeps_each_site_shape_and_requires_two_qualified_ends():
    from enerzyme.certification import load_model
    from enerzyme.models.mp.fusion_cost import FORMAT
    from .test_recipe_node_replay import measured
    from .test_recipe_search import batch, step

    path = Path(__file__).resolve().parents[2] / "example/compiler/indexed_channels.yaml"
    model = load_model(path, dtype=torch.double, init_seed=43).train()
    base = batch(6)

    def graph(edges):
        ids = torch.arange(edges)
        i = ids % 6
        j = (i + 1 + ids // 6) % 6
        order = i.argsort(stable=True)
        return dict(base, idx_i=i[order], idx_j=j[order])

    def run(data, **kw):
        profile = dict(format=FORMAT, algebra=True, interpolate_edges=True, records=[])
        compile_layers(model, policy=FusionPolicy({**profile, **kw}))
        result, trace = step(model, data)
        row, = [t for t in trace if t["workload"].get("operations") == ["indexed_cg"]]
        return result, row

    lo, hi = [measured(run(graph(n))[1]) for n in (13, 17)]
    middle = graph(15)
    ref, event = run(middle)
    assert lo["edge_kernel"] and hi["edge_kernel"] and event["edge_kernel"]
    assert lo["workload"]["indexed_histograms"] != hi["workload"]["indexed_histograms"]
    assert lo["workload"]["indexed_layout"] == hi["workload"]["indexed_layout"]
    actual, chosen = run(middle, records=[lo, hi])
    assert chosen["selected"] and chosen["source_edges"] == [13, 17]
    torch.testing.assert_close(actual, ref, atol=1.e-9, rtol=1.e-9)
    assert not run(middle, records=[lo])[1]["selected"]
    assert not run(middle, records=[lo, hi], interpolate_edges=False)[1]["selected"]
    assert not run(middle, records=[lo, dict(hi, verified=False)])[1]["selected"]
    # Same number of edges, different sender degree and hence matrix width.
    other = graph(15)
    other["idx_j"][0] = 4
    _, different = run(other, records=[lo, hi])
    assert different["workload"]["indexed_layout"] != event["workload"]["indexed_layout"]
    assert not different["selected"]


def test_indexed_padding_keeps_packed_rows_and_respects_both_slot_limits():
    def plan(degrees):
        index = torch.arange(len(degrees)).repeat_interleave(torch.tensor(degrees))
        return packed._indexed_rows(index, False, len(degrees), len(index), 9, 9, None, pad=True)

    assert plan([17, 17]).width == 17  # Never change a fully occupied layout.
    assert plan([17, 16]).width == 18
    # No more than 2 E slots even if the next bucket is close.
    assert plan([17, 0]).width == 17


def test_paired_frozen_indexed_plan_round_trip():
    from enerzyme.certification import load_model
    from enerzyme.models.mp.calibration import calibrate_layers
    from .test_fusion_cost import step
    from .test_recipe_node_replay import measured
    from .test_recipe_search import batch

    path = Path(__file__).resolve().parents[2] / "example/compiler/indexed_channels.yaml"
    model = load_model(path, dtype=torch.double, init_seed=43).eval().requires_grad_(False)
    base = batch(20)

    def graph(edges):
        ids = torch.arange(edges)
        i = ids % 20
        j = (i + 1 + ids // 20) % 20
        order = i.argsort(stable=True)
        return dict(base, idx_i=i[order], idx_j=j[order])

    lo, mid, hi = graph(321), graph(341), graph(359)
    options = dict(repeats=3, algebra=True, max_variants=2)
    report = calibrate_layers(model, lo, edge_batch=hi, **options)
    assert report["indexed_padding"]
    model = compile_layers(model, policy=FusionPolicy(report))
    # Force favorable timings only after real direct checks on both ends.
    ends = []
    for data in lo, hi:
        _, calls = step(model, data)
        event, = [e for e in calls if e["workload"].get("indexed_padding")]
        assert any(r["workload"] == event["workload"] and r["verified"] for r in report["records"])
        ends.append(measured(event))
    assert ends[0]["workload"]["indexed_layout"] == ends[1]["workload"]["indexed_layout"]
    assert ends[0]["workload"]["indexed_layout"][1][1] == 18
    report["records"] = ends
    ref, _ = step(compile_layers(model, enabled=False), mid)
    candidate, calls = step(compile_layers(model, policy=FusionPolicy(report)), mid)
    event, = [e for e in calls if e["selected"]]
    assert event["source_edges"] == [321, 359]
    torch.testing.assert_close(candidate, ref, atol=1.e-10, rtol=1.e-10)
    # A profile for the previous layout cannot borrow a padded timing.
    report.pop("indexed_padding")
    _, calls = step(compile_layers(model, policy=FusionPolicy(report)), mid)
    assert not any(e["selected"] for e in calls)
    assert not calibrate_layers(model, lo, **options).get("indexed_padding")
    assert not calibrate_layers(model.train(), lo, edge_batch=hi, **options).get("indexed_padding")
