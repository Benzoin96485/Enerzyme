"""Exercise channel contraction independently of any preset or published weights."""

from types import SimpleNamespace
from unittest.mock import patch

from e3nn import o3
import pytest
import torch

from enerzyme.models.mp.dataflow import Op
from enerzyme.models.mp.equivariant import product_sum as ops
from enerzyme.models.mp.nn.md_kernels import channel_product_kernels, md_inference_kernels, stage_md_tables
from enerzyme.models.mp.ops.scatter import scatter_sum
from enerzyme.models.mp.recipe.lower import _product_sums

CUDA = pytest.mark.skipif(not torch.cuda.is_available() or not torch.version.cuda, reason="CUDA")


@pytest.mark.parametrize("per_channel", [True, False])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=CUDA)])
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_shared_product_uses_live_scalar_paths_and_vector_cross(per_channel, device, dtype):
    from enerzyme.models.mp.equivariant.e3nn.channel_product import ChannelTensorProduct

    # The order and parity differ between inputs. Include two paths
    # into the scalar, an axial vector and a rank-two scalar contraction.
    for left, right, result in [
        ("1o + 0e", "0e + 1o", "1e + 0e + 1o"),
        ("2e + 0o", "0o + 2e", "2o + 0e"),
    ]:
        layer = ChannelTensorProduct(left, right, result, 5, path_channel_coupling=per_channel).to(device, dtype)
        weight = layer.tp.weight if per_channel else layer.path_weight
        x, y = [torch.randn(6, d + 2, dtype=dtype, device=device)[:, 1:-1].requires_grad_()
                for d in (layer.pair_width, layer.environment_width)]
        delta = tuple(torch.randn_like(v) for v in (x, y, weight))
        probe = torch.randn(6, layer.output_width, dtype=dtype, device=device)

        def check(out):
            d = torch.autograd.grad((out * probe).square().mean(), (x, y, weight), create_graph=True)
            return out, d, torch.autograd.grad(d, (x, y, weight), delta)

        for scale in (1., -.7):
            with torch.no_grad():
                weight.mul_(scale)
            with channel_product_kernels() as events:
                got = check(ops.channel_product(layer, x, y))
            assert events["executed"] == events["attempts"] == 1 and events["launches"] == 0
            torch.testing.assert_close(got, check(layer(x, y)), rtol=2.e-5 if dtype == torch.float32 else 1.e-12,
                                       atol=2.e-5 if dtype == torch.float32 else 1.e-12)


def test_shared_product_declines_unhandled_paths_and_preserves_hooks_and_opt_out():
    from enerzyme.models.mp.equivariant.e3nn.channel_product import ChannelTensorProduct

    x = torch.randn(5, 12)
    layer = ChannelTensorProduct("1o", "1o", "0e", 4)

    def fallback(module, **kwargs):
        with channel_product_kernels() as events:
            actual = ops.channel_product(module, x, x, **kwargs)
        assert events["executed"] == 0
        torch.testing.assert_close(actual, module(x, x))

    fallback(ChannelTensorProduct("1o", "1o", "2e", 4))
    fallback(layer, budget=1)
    with md_inference_kernels(False):
        fallback(layer)
    with layer.tp.register_forward_hook(lambda module, args, out: out + 1):
        fallback(layer)
    with layer.register_forward_pre_hook(lambda module, args: (x + 1., x)):
        fallback(layer)
    with channel_product_kernels() as events:
        assert ops.channel_product(layer, x[:0], x[:0]).shape == (0, 4)
        assert events["executed"] == 0


@pytest.mark.parametrize("shared", [True, False])
def test_analytic_path_with_unequal_multiplicities_and_distinct_row_weights(shared):
    layout = "2x1o + 3x0e + 3x1o"
    paths = [(2, 2, 1), (0, 0, 0), (1, 2, 2), (1, 1, 1)]
    tp = o3.TensorProduct(layout, layout, "2x1e + 3x0e + 3x1o",
                          [(*p, "uuu", True) for p in paths], shared_weights=shared, internal_weights=shared).double()
    x, y, w = (t.detach().double().requires_grad_() for t in _inputs(tp, 7, "cpu"))
    args = () if shared else (w,)
    variables = (x, y, tp.weight if shared else w)

    def check(out):
        (dx,) = torch.autograd.grad(out.square().sum(), x, create_graph=True)
        return out, dx, torch.autograd.grad(dx.sin().sum(), variables)

    expected = check(tp(x, y, *args))
    with channel_product_kernels() as dispatch:
        observed = check(ops.channel_product(tp, x, y, *args))
    assert dispatch["executed"] == 1
    torch.testing.assert_close(observed, expected, atol=1.e-10, rtol=1.e-10)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=CUDA)])
def test_two_hop_dynamic_gate_in_a_force_loss(device):
    from pathlib import Path

    from enerzyme import assess
    from enerzyme.certification import load_model
    from enerzyme.diagnostics.harness import force_step
    from enerzyme.models.mp.fusion import compile_layers
    from enerzyme.models.mp.fusion_cost import FusionPolicy

    if device == "cuda":
        pytest.importorskip("triton")
    spec = Path(__file__).resolve().parents[2] / "example/compiler/two_hop_channels.yaml"
    if device == "cpu":
        assert assess(spec)["status"] == "pass"
    dtype = torch.float32 if device == "cuda" else torch.float64
    net = load_model(spec, init_seed=71, device=device, dtype=dtype).train()
    x = torch.tensor([[0., 0., 0.], [.9, 0., 0.], [-.5, .8, .7], [.2, -.6, 1.]], device=device, dtype=dtype)
    i, j = torch.where(~torch.eye(4, dtype=torch.bool, device=device))
    data = dict(Ra=x, Za=i.new_tensor([6, 8, 1, 7]), idx_i=i, idx_j=j, batch_seg=i.new_zeros(4), N=[4])

    def step():
        value = force_step(net, data)
        return value, {k: p.grad for k, p in net.named_parameters() if p.grad is not None}

    expected = step()
    assert expected[0][1].norm() > 0 and expected[1]
    compile_layers(net, policy=FusionPolicy(algebra=True))
    with channel_product_kernels("direct" if device == "cuda" else "joint") as counts:
        result = step()
    assert counts["executed"] == 1
    assert counts["launches"] == int(device == "cuda")
    torch.testing.assert_close(result, expected, **({"rtol": 1e-4, "atol": 1e-5} if device == "cuda" else {}))

    # Recreate the private geometry in double precision. A selected
    # execution must still reach the backend inside functional_call.
    from enerzyme.models.mp.fusion_cost import trace_fusions
    from enerzyme.models.mp.precision_core import bind_precision_spans

    compile_layers(net, enabled=False)
    net.float()
    data["Ra"] = x.float()
    bind_precision_spans(net, [["pre_sequence.0.distance", "pre_sequence.1.cutoff", "pre_sequence.2.rbf", "steps.0"]])
    wide = step()
    compile_layers(net, policy=FusionPolicy(algebra=True))
    with trace_fusions() as choices:
        step()
    rule = "direct_channel_products" if device == "cuda" else "channel_products"
    trial, = [r["workload"] for r in choices if r["workload"].get("operations") == [rule]]
    assert trial["wide_steps"] == [1, 1]
    net.layer_plan.policy._trial = trial
    with trace_fusions() as choices, channel_product_kernels() as counts:
        actual = step()
    assert any(r["workload"] == trial and r["selected"] for r in choices)
    assert counts["executed"] == counts["attempts"] == 1
    assert counts["launches"] == int(device == "cuda")
    torch.testing.assert_close(actual, wide, rtol=1.e-5, atol=1.e-5)


@CUDA
@pytest.mark.parametrize("weight", ["path", "shared", "row"])
@pytest.mark.parametrize("endpoint", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_direct_product_and_transposed_programs(weight, endpoint, dtype):
    from enerzyme.models.mp.equivariant.e3nn.channel_product import ChannelTensorProduct

    pytest.importorskip("triton")
    torch.manual_seed(19)
    layer = ChannelTensorProduct("0e + 1o", "1o + 0e", "1e + 0e + 1o", 8,
                                 path_channel_coupling=weight != "path").to(device="cuda", dtype=dtype)
    if weight == "row":
        src = layer.tp
        layer = o3.TensorProduct(src.irreps_in1, src.irreps_in2, src.irreps_out,
                                 [ins[:5] for ins in src.instructions], shared_weights=False).to(device="cuda", dtype=dtype)
        args = (torch.randn(37, layer.weight_numel, device="cuda", dtype=dtype, requires_grad=True),)
        w, = args
    else:
        args = ()
        w = layer.path_weight if weight == "path" else layer.tp.weight
    x = torch.randn(37, 34, device="cuda", dtype=dtype)[:, 1:-1].requires_grad_()
    y = torch.randn(7 if endpoint else 37, 32, device="cuda", dtype=dtype, requires_grad=True)
    j = torch.randint(-7, 7, (37,), device="cuda") if endpoint else None
    inputs = x, y, w
    directions = tuple(torch.randn_like(v) for v in inputs)

    def check(z):
        gradients = torch.autograd.grad(z.sin().square().sum(), inputs, create_graph=True)
        return z, gradients, torch.autograd.grad(gradients, inputs, directions)

    expected = check(layer(x, y[j] if endpoint else y, *args))
    with channel_product_kernels("direct") as dispatch:
        z = ops.channel_product(layer, x, y, *args, right_index=j, python_index=True)
    assert dispatch["executed"] == dispatch["launches"] == 1
    # The transpose must still run after leaving the execution context.
    tol = 2.e-4 if dtype == torch.float32 else 1.e-11
    torch.testing.assert_close(check(z), expected, atol=tol, rtol=tol / 2)


@CUDA
def test_direct_product_preserves_endpoint_and_unused_input_gradients():
    pytest.importorskip("triton")
    tp = o3.TensorProduct("4x2e + 4x1o", "4x2e", "4x0e", [(0, 0, 0, "uuu", True)]).cuda()
    x = torch.randn(43, 32, device="cuda", requires_grad=True)
    y = torch.randn(7, 20, device="cuda", requires_grad=True)
    index = torch.randint(0, 5, (43,), device="cuda", dtype=torch.int32)

    def values(out):
        return out, torch.autograd.grad(out.sum(), (x, y, tp.weight))

    expected = values(tp(x, y.index_select(0, index)))
    with channel_product_kernels("direct") as dispatch:
        actual = values(ops.channel_product(tp, x, y, right_index=index))
    assert dispatch["executed"] == 1
    torch.testing.assert_close(actual, expected, atol=1.e-5, rtol=1.e-5)
    assert not actual[1][0][:, 20:].count_nonzero()
    assert not actual[1][1][5:].count_nonzero()
    with channel_product_kernels("direct") as dispatch:
        with tp.register_forward_hook(lambda module, args, out: out + 1):
            declined = ops.channel_product(tp, x, y, right_index=index)
        torch.testing.assert_close(declined, expected[0] + 1)
    assert not dispatch["executed"]


def _product(mode, channels, specialized=True):
    u = channels
    v = 1 if mode == "uvu" else u
    # A reordered output, two paths to one slot, two copies of 1o, an
    # unused output and a genuine angular coupling.
    left = o3.Irreps(f"{u}x0e + {u}x1o + {u}x2e")
    right = o3.Irreps(f"{v}x2e + {v}x0e + {v}x1o")
    out = o3.Irreps(f"{u}x0e + {u}x1o + {u}x2e + {u}x1o + {u}x3o")
    paths = ((1, 2, 2), (0, 2, 3), (1, 1, 1), (2, 0, 0), (1, 2, 0), (1, 0, 1), (2, 0, 2))
    return o3.TensorProduct(left, right, out, [(*path, mode, True) for path in paths],
                            _specialized_code=specialized, shared_weights=False, internal_weights=False).eval()


def _inputs(tp, n, device, gather=False):
    def operand(d, rows=n):
        return torch.randn(rows, d + 1, device=device)[:, 1:].requires_grad_()

    return operand(tp.irreps_in1.dim, 5 if gather else n), operand(tp.irreps_in2.dim), operand(tp.weight_numel)


@pytest.mark.parametrize("mode", ["uvu", "uuu"])
@pytest.mark.parametrize("specialized", [False, True])
def test_packed_coefficients_read_live_tables(mode, specialized):
    torch.manual_seed(75)
    tp = _product(mode, 3, specialized)
    x, y, w = _inputs(tp, 7, "cpu")
    plan = ops._layout(tp.irreps_in1, tp.irreps_in2, tp.irreps_out, tuple(tp.instructions),
                       specialized, x.device)
    assert plan.channels == 3 and plan.tables
    for mutate in (False, True):
        if mutate:
            tensors = tp.state_dict()
            for k in tensors:
                if "_w3j_" in k:
                    tensors[k] = torch.randn_like(tensors[k])
            tp.load_state_dict(tensors, assign=True)
        bank = ops._coefficients(plan, tp._compiled_main_left_right)
        if mode == "uvu":
            h = (y @ bank)[:, None, :]
        else:
            rows = y.index_select(1, plan.order)
            torch.testing.assert_close(rows.index_select(1, plan.inverse), y)
            h = rows.view(7, 3, -1) @ bank
        z = torch.zeros(7, tp.irreps_out.dim)
        for p, (xs, hs, zs, a, c, *_) in enumerate(plan.paths):
            left = x[:, xs:xs + 3 * a].view(7, 3, a)
            right = h[:, :, hs:hs + a * c].unflatten(-1, (a, c))
            term = torch.einsum("nui,nuik,nu->nuk", left, right, w[:, 3 * p:3 * p + 3])
            z[:, zs:zs + 3 * c] += term.flatten(1)
        torch.testing.assert_close(z, tp(x, y, w), atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("end", ["sender", "receiver"])
def test_only_private_products_and_gathers_can_move(end):
    program = SimpleNamespace(returns=("z",), ops=[
        Op(("left",), end, ("x",)), Op(("m",), "irreps_tp", ("left", "y", "w")),
        Op(("z",), "sum_" + end, ("m",)),
    ])
    assert _product_sums(program) == ({"m": "sum_" + end}, {"left": end})
    program.returns += ("left",)
    assert _product_sums(program) == ({"m": "sum_" + end}, {})
    program.returns += ("m",)
    assert _product_sums(program) == ({}, {})


def test_literal_sum_preserves_empty_gradients_and_index_conventions():
    tp = _product("uvu", 3)
    x, y, w = _inputs(tp, 4, "cpu", gather=True)
    empty = torch.empty(0, dtype=torch.long)
    assert not ops.product_sum(tp, x, y[:0], w[:0], empty, 3, empty).requires_grad
    i = torch.tensor([1, 1, 1, 0])
    j = torch.tensor([-1, 2, -3, 4])
    with md_inference_kernels():
        torch.testing.assert_close(ops.product_sum(tp, x, y, w, i, 4, j), scatter_sum(tp(x[j], y, w), i, 4))
        with pytest.raises((IndexError, RuntimeError)):
            ops.product_sum(tp, x, y, w, i, 4, j, python_index=False)


@CUDA
@pytest.mark.parametrize("mode,gather,channels", [("uuu", False, 7), ("uvu", False, 24), ("uvu", True, 32)])
def test_product_gpu_values_first_and_mixed_derivatives(mode, gather, channels):
    pytest.importorskip("triton")
    torch.manual_seed(52)
    tp = _product(mode, channels).cuda()
    x, y, w = _inputs(tp, 37, "cuda", gather)
    i = torch.randint(4, (37,), device="cuda")
    j = torch.randint(-5, 5, (37,), device="cuda") if gather else None

    def evaluate(enabled):
        with md_inference_kernels(enabled):
            if mode == "uuu":
                out = ops.channel_product(tp, x, y, w)
            else:
                out = ops.product_sum(tp, x, y, w, i, 6, j)
        assert ("ProductSumBackward" in type(out.grad_fn).__name__) == enabled
        loss = out.square().sum()
        ordinary = torch.autograd.grad(loss, (x, y, w), retain_graph=True)
        first = torch.autograd.grad(loss, (x, y, w), create_graph=True)
        second = torch.autograd.grad(sum(t.square().mean() for t in first), (x, y, w))
        return (out, *ordinary, *first, *second)

    for actual, expected in zip(evaluate(True), evaluate(False), strict=True):
        torch.testing.assert_close(actual, expected, rtol=3e-5, atol=6e-5)
    with md_inference_kernels(), tp.register_forward_hook(lambda layer, args, out: out * 0):
        assert not (ops.channel_product(tp, x, y, w) if mode == "uuu"
                    else ops.product_sum(tp, x, y, w, i, 6, j)).count_nonzero()


@CUDA
def test_training_opt_out_and_capture_table_lifetime():
    pytest.importorskip("triton")
    torch.manual_seed(244)
    tp = _product("uvu", 16).cuda()
    x, y, w = _inputs(tp, 18, "cuda", gather=True)
    i = torch.randint(6, (18,), device="cuda")
    j = torch.randint(5, (18,), device="cuda")

    def step():
        return ops.product_sum(tp, x, y, w, i, 6, j)

    with md_inference_kernels(), patch.object(ops, "_backend", side_effect=AssertionError):
        tp.train()
        step()
        tp.eval()
        with md_inference_kernels(False):
            step()
        with torch.autocast("cuda"):
            step()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with md_inference_kernels(), stage_md_tables() as tables:
        with torch.cuda.stream(stream):
            for _ in range(3):
                step()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            captured = step()
        assert tables and "ProductSumBackward" in type(captured.grad_fn).__name__
    ops._layout.cache_clear()
    with torch.no_grad():
        x.add_(1)
        getattr(tp._compiled_main_left_right, "_w3j_1_1_2").mul_(.5)
    graph.replay()
    torch.testing.assert_close(captured, step(), rtol=3e-5, atol=2e-5)


@CUDA
@pytest.mark.parametrize("mode,gather", [("uvu", True), ("uvu", False), ("uuu", False)])
def test_training_contraction_including_higher_derivatives(mode, gather):
    pytest.importorskip("triton")
    torch.manual_seed(283)
    tp = _product(mode, 7).train().cuda()
    x, y, w = _inputs(tp, 19, "cuda", gather)
    i = torch.randint(6, (19,), device="cuda")
    j = torch.randint(5, (19,), device="cuda") if gather else None

    def compute():
        if mode == "uuu":
            return ops.channel_product(tp, x, y, w)
        return ops.product_sum(tp, x, y, w, i, 6, j)

    def derivatives(fused):
        out = compute()
        assert ("ProductSumBackward" in type(out.grad_fn).__name__) == fused
        # Include the derivative wrt the incoming adjoint. A single mixed
        # derivative may request only one of the three output gradients.
        loss = out.sin().mean()
        first = torch.autograd.grad(loss, x, create_graph=True)[0]
        second = torch.autograd.grad(first.square().sum(), (x, y, w), create_graph=True)
        third = torch.autograd.grad(sum(t.sin().sum() for t in second), (x, y, w))
        return out, first, *second, *third

    with channel_product_kernels():
        actual = derivatives(True)
        with md_inference_kernels(False):
            assert "ProductSumBackward" not in type(compute().grad_fn).__name__
    expected = derivatives(False)
    for a, b in zip(actual, expected, strict=True):
        torch.testing.assert_close(a, b, atol=3.e-5, rtol=3.e-4)


def _mixed():
    return o3.TensorProduct(
        "23x1o + 5x0e + 7x2e", "2x1o + 1x0e + 3x2e", "5x1o + 23x1o + 7x1o + 5x2e + 23x0e",
        [(0, 1, 1, "uvu", True), (1, 0, 0, "uvu", True), (2, 0, 2, "uvu", True),
         (1, 2, 3, "uvu", True), (0, 0, 4, "uvu", True), (0, 2, 1, "uvu", True)],
        shared_weights=False, internal_weights=False,
    )


def test_mixed_width_schedule_preserves_each_weight_and_path():
    tp = _mixed()
    plan = ops._layout(tp.irreps_in1, tp.irreps_in2, tp.irreps_out, tuple(tp.instructions),
                       tp._specialized_code, torch.device("cpu"))
    assert plan.channels == 23 and len(plan.paths) == 13
    used = [p.weight + i * p.stride for p in plan.paths for i in range(p.channels)]
    assert sorted(used) == list(range(tp.weight_numel))
    packed, splits = ops._launches(plan.paths, plan.channels, plan.columns, "grouped")
    assert len(splits) > 1 and sorted(packed) == sorted(plan.paths)
    assert [i for start, end, _, _ in splits for i in range(start, end)] == list(range(len(packed)))
    assert all(p.channels <= c and p.c <= k for start, end, c, k in splits for p in packed[start:end])
    plan = ops._layout(tp.irreps_in1, tp.irreps_in2, tp.irreps_out, tuple(tp.instructions),
                       tp._specialized_code, torch.device("cpu"), schedule="channels_last")
    for order, inverse in ((plan.x_order, plan.x_inverse), (plan.z_order, plan.z_inverse)):
        assert torch.equal(order[inverse], torch.arange(len(order)))
    for start, end, c, k in plan.launches:
        for p in plan.offsets[start:end]:
            assert int(p[4]) == k and int(p[5]) <= c
    segments = ops._layout(tp.irreps_in1, tp.irreps_in2, tp.irreps_out, tuple(tp.instructions),
                           tp._specialized_code, torch.device("cpu"), schedule="segmented")
    assert segments.segmented and not plan.segmented
    assert segments.launches == plan.launches and torch.equal(segments.offsets, plan.offsets)
    with pytest.raises(ValueError, match="channels_last"):
        with channel_product_kernels("bad"):
            pass


@CUDA
@pytest.mark.parametrize("schedule", ["joint", "grouped", "channels_last", "segmented"])
def test_unequal_channel_widths_and_multiple_right_channels(schedule):
    pytest.importorskip("triton")
    torch.manual_seed(152)
    tp = _mixed().train().cuda()
    x, y, w = _inputs(tp, 61, "cuda", gather=True)
    i, j = torch.randint(7, (61,), device="cuda"), torch.randint(5, (61,), device="cuda")
    p = torch.randn(7, tp.irreps_out.dim, device="cuda").requires_grad_()
    args = x, y, w

    def derivatives(higher):
        out = ops.product_sum(tp, x, y, w, i, 7, j)
        first = torch.autograd.grad(out, args, p, create_graph=True)
        obj = sum(t.square().mean() for t in first)
        second = torch.autograd.grad(obj, (*args, p), create_graph=higher)
        return out, *first, *second

    expected = derivatives(False)
    with channel_product_kernels(schedule) as counts:
        for higher in (True, False):
            actual = derivatives(higher)
            assert "ProductSumBackward" in type(actual[0].grad_fn).__name__
            for a, b in zip(actual, expected, strict=True):
                torch.testing.assert_close(a, b, atol=3.e-5, rtol=2.e-4)
    assert counts["attempts"] == counts["executed"] == 2
    assert (counts["launches"] > 2) == (schedule != "joint")
    assert counts["reordered"] == 2 * int(schedule in ("channels_last", "segmented"))
    assert counts["segmented"] == 2 * int(schedule == "segmented")


@CUDA
@pytest.mark.parametrize("index_type", [torch.int32, torch.int64])
def test_segmented_replay_flushes_every_run_even_after_edge_changes(index_type):
    pytest.importorskip("triton")
    torch.manual_seed(89)
    tp = _product("uvu", 17).cuda().eval()
    x, y, w = _inputs(tp, 11, "cuda", gather=True)
    # Both runs cross tile boundaries. The last tile is partial.
    i = torch.tensor([2] * 5 + [0] * 6, dtype=index_type, device="cuda")
    j = torch.randint(-5, 5, i.shape, device="cuda", dtype=index_type)

    def step():
        return ops.product_sum(tp, x, y, w, i, 4, j)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream), stage_md_tables(), channel_product_kernels("segmented") as dispatch:
        step()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            out = step()
        assert dispatch["segmented"] == 2
    torch.cuda.current_stream().wait_stream(stream)
    for rows in [i.clone(), i.new_tensor([0, 2, 0, 2, 0, 0, 2, 1, 0, 1, 0]), i.new_zeros(len(i))]:
        i.copy_(rows)
        graph.replay()
        torch.testing.assert_close(out, step(), atol=3e-5, rtol=1e-4)
    # No source gather means the extra layout would just copy edge data.
    with channel_product_kernels("segmented") as dispatch:
        ops.product_sum(tp, x[j.long()], y, w, i, 4)
        assert dispatch["executed"] == 1 and dispatch["segmented"] == 0


@CUDA
def test_segmented_wide_output_across_warps():
    pytest.importorskip("triton")
    torch.manual_seed(5)
    # A 16 by 256 padded tile. Both the angular and channel axes have tails.
    tp = o3.TensorProduct("129x1o", "1x3o", "129x4e", [(0, 0, 0, "uvu", True)],
                          internal_weights=False, shared_weights=False).train().cuda()
    x, y, w = _inputs(tp, 17, "cuda", gather=True)
    i = torch.arange(17, device="cuda") // 6
    j = torch.randint(5, (17,), device="cuda")
    expected = scatter_sum(tp(x[j], y, w), i, 3)
    with channel_product_kernels("segmented") as counts:
        out = ops.product_sum(tp, x, y, w, i, 3, j)
    assert counts["segmented"] == 1
    torch.testing.assert_close(out, expected, atol=3.e-5, rtol=1.e-4)
    grad = torch.randn_like(out)
    for a, b in zip(torch.autograd.grad(out, (x, y, w), grad),
                    torch.autograd.grad(expected, (x, y, w), grad), strict=True):
        torch.testing.assert_close(a, b, atol=3.e-5, rtol=1.e-4)


@CUDA
def test_calibration_requires_actual_dispatch_and_honors_workload_and_workspace():
    pytest.importorskip("triton")
    from pathlib import Path

    from enerzyme.certification import load_model
    from enerzyme.diagnostics.harness import force_step
    from enerzyme.models.mp.calibration import calibrate_layers
    from enerzyme.models.mp.fusion import compile_layers
    from enerzyme.models.mp.fusion_cost import FusionPolicy, trace_fusions

    spec = Path(__file__).resolve().parents[2] / "enerzyme/config/recipes/weighted_paths.yaml"
    net = load_model(spec, device="cuda", dtype=torch.float32, init_seed=28).train()
    x = torch.tensor([[.1, .4, .3], [.9, 0., 0.], [-.5, .8, .7]], device="cuda")
    i, j = torch.where(~torch.eye(3, dtype=torch.bool, device="cuda"))
    data = dict(Ra=x, Za=i.new_tensor([8, 1, 1]), idx_i=i, idx_j=j, batch_seg=i.new_zeros(3), N=[3])

    def trial(budget, segmented=False):
        variants = 4 if segmented else 1
        compile_layers(net, policy=FusionPolicy(max_variants=variants, workspace_bytes=budget, algebra=True))
        with trace_fusions() as rows:
            ref = force_step(net, data)
        rule = "segmented_channel_products" if segmented else "channel_products"
        active, = [r for r in rows if r["workload"].get("operations") == [rule]]
        assert not active["selected"]
        # Override scheduling cost only. Validate real values and gradients below.
        net.layer_plan.policy._trial = active["workload"]
        with trace_fusions() as run:
            current = force_step(net, data)
        torch.testing.assert_close(ref, current, atol=2.e-4, rtol=2.e-4)
        return next(r for r in run if r["workload"] == active["workload"])

    assert trial(1)["reason"] == "backend declined"
    assert trial(2**25)["selected"]
    with channel_product_kernels("joint") as counts:
        assert trial(2**25, segmented=True)["selected"]
        assert counts["segmented"] == 1
    with md_inference_kernels(False):
        assert trial(2**25)["reason"] == "backend declined"
    net.layer_plan.policy._trial = None
    report = calibrate_layers(net, data, repeats=3, algebra=True, max_variants=1, tolerance=2.e-3)
    record, = [r for r in report["records"] if r["workload"].get("operations") == ["channel_products"]]
    assert record["workload"]["training"] and record["verified"]
    assert record["backend_workspace_bytes"] > 1
    assert record["errors"]["gradients"] > 0


@CUDA
def test_channel_products_reuse_an_interval_only_inside_the_same_graph_family():
    pytest.importorskip("triton")
    from pathlib import Path

    from enerzyme.certification import load_model
    from enerzyme.diagnostics.harness import force_step
    from enerzyme.models.mp.calibration import calibrate_layers
    from enerzyme.models.mp.fusion import compile_layers
    from enerzyme.models.mp.fusion_cost import FusionPolicy, trace_fusions

    spec = Path(__file__).resolve().parents[2] / "enerzyme/config/recipes/weighted_paths.yaml"
    net = load_model(spec, device="cuda", dtype=torch.float32, init_seed=28).eval().requires_grad_(False)
    x = torch.tensor([[.1, .4, .3], [.9, 0., 0.], [-.5, .8, .7], [.4, .3, 1.]], device="cuda")
    i, j = torch.triu_indices(4, 4, offset=1, device="cuda")

    def inputs(pairs):
        return dict(Ra=x, Za=i.new_tensor([8, 1, 1, 6]), batch_seg=i.new_zeros(4), N=[4],
                    idx_i=torch.cat([i[:pairs], j[:pairs]]), idx_j=torch.cat([j[:pairs], i[:pairs]]))

    report = calibrate_layers(net, inputs(3), repeats=3, algebra=True, max_variants=1, edge_batch=inputs(5))
    assert report["interpolate_edges"] and len(report["records"]) == 2
    for row in report["records"]:
        assert row["edge_kernel"] and row["verified"]
        # Ignore timing noise on a four-atom input. Use real guard checks.
        timings = dict(plain_ms=[4.] * 8, candidate_ms=[3.] * 8)
        row.update(**timings, confirmation=timings, first_ms=2.)
    ref = force_step(net, inputs(4))
    compile_layers(net, policy=FusionPolicy(report, expected_calls=10000))
    with trace_fusions() as rows:
        actual = force_step(net, inputs(4))
        force_step(net, inputs(6))
    torch.testing.assert_close(actual, ref, atol=1.e-5, rtol=1.e-5)
    assert [r["selected"] for r in rows] == [True, False]
    assert rows[0]["source_edges"] == [6, 10]
    assert rows[1]["reason"] == "outside measured edge range"
