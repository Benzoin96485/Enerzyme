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
    assert _product_sums(program) == ({"m": "sum_" + end}, {"left": end}, {})
    program.returns += ("left",)
    assert _product_sums(program) == ({"m": "sum_" + end}, {}, {})
    program.returns += ("m",)
    assert _product_sums(program) == ({}, {}, {})


def test_literal_sum_preserves_empty_gradients_and_index_conventions():
    tp = _product("uvu", 3)
    x, y, w = _inputs(tp, 4, "cpu", gather=True)
    empty = torch.empty(0, dtype=torch.long)
    assert not ops.product_sum(tp, x, y[:0], w[:0], empty, 3, empty).requires_grad
    connected = ops.product_sum(tp, x, y[:0], w[:0], empty, 3, empty, index_add=True)
    for grad in torch.autograd.grad(connected.sum(), (x, y, w)):
        assert not grad.any()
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


@pytest.mark.parametrize("gather", [True, False])
@pytest.mark.parametrize("padded", [True, False])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_receiver_bmm_keeps_angular_paths_and_mixed_derivatives(gather, padded, dtype):
    torch.manual_seed(319)
    tp = _mixed().to(dtype).train()
    i = (torch.tensor([0, 3, 1, 0, 1, 1, 3], dtype=torch.int32) if padded
         else torch.arange(4).repeat_interleave(3))
    n = len(i)
    j = torch.arange(n) % 5 - 2 if gather else None
    args = [v.to(dtype) for v in _inputs(tp, n, "cpu", gather=gather)]
    q = torch.randn(4, tp.irreps_out.dim, dtype=dtype, requires_grad=True)

    def evaluate():
        z = ops.product_sum(tp, *args, i, 4, j)
        g = torch.autograd.grad(z, args, q, create_graph=True)
        gg = torch.autograd.grad(sum(t.square().mean() for t in g), (*args, q))
        return z, g, gg

    for update in (False, True):
        if update:
            for name, table in tp.named_buffers():
                if "_w3j_" in name:
                    table.normal_()
        expected = evaluate()
        with channel_product_kernels("bmm") as events:
            actual = evaluate()
        assert events["executed"] == events["attempts"] == 1
        tol = 4.e-5 if dtype == torch.float32 else 1.e-11
        torch.testing.assert_close(actual, expected, atol=tol, rtol=tol)
        if padded:
            assert actual[0][2].count_nonzero() == 0


def test_private_scalar_gate_must_dominate_product_and_apply_to_every_channel():
    from enerzyme.models.mp.recipe.ir import Port

    features = Op(("left",), "sender", ("x",))
    product = Op(("message",), "irreps_tp", ("left", "y", "w"))
    gate = Op(("g",), "linear", ("radial",))
    scale = Op(("s",), "irreps_scale", ("message", "g"))
    reduce = Op(("z",), "sum_receiver", ("s",))
    program = SimpleNamespace(returns=("z",), ops=[features, gate, product, scale, reduce],
                              ports={"s": Port("edge", "irreps:3x1o", 9), "g": Port("edge", "0e", 1)})
    assert _product_sums(program) == (
        {"message": "sum_receiver", "s": "sum_receiver"}, {"left": "sender"}, {"message": "g"},
    )
    for extra in ("message", "s"):
        program.returns = ("z", extra)
        assert _product_sums(program) == ({}, {}, {})
    program.returns = ("z",)
    program.ops = [features, product, gate, scale, reduce]
    assert _product_sums(program) == ({}, {}, {})
    program.ops = [features, gate, product, scale, reduce]
    program.ports["g"] = Port("edge", "0e", 3)
    assert _product_sums(program) == ({}, {}, {})


def test_bound_scalar_gate_shared_by_spherical_gate_and_two_reductions():
    from enerzyme.models.mp.recipe.ir import Port, Program
    from enerzyme.models.mp.recipe.lower import lower

    # One window is both the radial weight and the post-scale. A separate
    # spherical gate and two products all read it through the same FX node.
    scalar = Port("edge", "0e", 1)
    packed = Port("edge", "irreps:1x0e", 1)
    spherical = Port("edge", "sphc", 3)
    ports = dict(x=Port("node", packed.irrep, 1), rbf=scalar, window=scalar, source=packed,
                 sphc=spherical, gated=spherical)
    rows = [Op(("gated",), "sphc_gate", ("sphc", "window"), (1,)), Op(("source",), "sender", ("x",))]
    bindings = {"gated": "repeats"}
    for endpoint in ("sender", "receiver"):
        name, scale = "tp_" + endpoint, "scaled_" + endpoint
        rows.extend([Op((name,), "irreps_tp", ("source", "rbf", "window"), "1x0e"),
                     Op((scale,), "irreps_scale", (name, "window")), Op((endpoint,), "sum_" + endpoint, (scale,))])
        ports[name] = ports[scale] = packed
        ports[endpoint] = ports["x"]
        bindings[name] = "tp"
    program = Program(ports, rows, ("gated", "sender", "receiver"), 5.)
    tp = o3.TensorProduct("0e", "0e", "0e", [(0, 0, 0, "uvu", True)], shared_weights=False).double()
    owner = SimpleNamespace(tp=tp, repeats=torch.tensor([3]))
    window = torch.tensor([[0.], [.5], [-1.], [2.]], dtype=torch.double, requires_grad=True)
    i, j = torch.tensor([0, 1, 0, 1]), torch.tensor([2, 1, 1, 2])

    def run(optimize):
        fn = lower(program, ("sphc",), optimize, bindings=bindings)
        out = fn(owner, window + 1, window, window[:3], (window.expand(-1, 3),), i, j, 3)
        grad, = torch.autograd.grad(sum(t.square().sum() for t in out), window, create_graph=True)
        return out, grad, torch.autograd.grad(grad.sum(), window)

    expected = run(False)
    with channel_product_kernels("bmm") as counts:
        actual = run(True)
    assert counts["executed"] == counts["attempts"] == 2
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("device,schedule", [("cpu", "bmm"), pytest.param("cuda", "joint", marks=CUDA)])
def test_scalar_gate_on_output_is_differentiable_at_zero_and_literal_on_refusal(device, schedule):
    torch.manual_seed(419)
    dtype = torch.double if device == "cpu" else torch.float32
    tp = _mixed().to(device, dtype).train()
    x, y, w = [a.to(dtype) for a in _inputs(tp, 6, device, gather=True)]
    g = torch.tensor([0., -.25, 1., 2., 0., .5], dtype=dtype, device=device)[:, None].requires_grad_()
    i = torch.tensor([0, 1, 0, 2, 1, 0], device=device)
    j = torch.tensor([1, 3, 3, 1, 2, 0], device=device)
    delta = torch.randn(3, tp.irreps_out.dim, device=device, dtype=dtype, requires_grad=True)

    def check(out):
        grad = torch.autograd.grad(out, (x, y, w, g), delta, create_graph=True)
        h = torch.autograd.grad(sum(r.square().mean() for r in grad), (x, y, w, g, delta))
        return out, grad, h

    literal = scatter_sum(tp(x[j], y, w) * g, i, 3)
    ref = check(literal)
    assert ref[1][-1][0].abs() > 0

    def call():
        return ops.product_sum(tp, x, y, w, i, 3, j, post_scale=g)

    if device == "cpu":
        with channel_product_kernels("joint") as declined:
            torch.testing.assert_close(call(), literal, atol=0., rtol=0.)
        assert declined["attempts"] == 1 and declined["executed"] == 0
    with channel_product_kernels(schedule) as counts:
        actual = check(call())
        assert counts["executed"] == counts["attempts"] == 1
        with tp.register_forward_hook(lambda m, args, out: out + 1):
            torch.testing.assert_close(call(), scatter_sum(tp(x[j], y, w) * g, i, 3))
        assert counts["executed"] == 1
    tol = 1.e-10 if device == "cpu" else 1.e-4
    torch.testing.assert_close(actual, ref, atol=tol, rtol=tol)


def test_receiver_bmm_declines_padding_hooks_and_override():
    tp = _mixed().eval()
    args = _inputs(tp, 6, "cpu")
    i = torch.arange(3).repeat_interleave(2)
    hub = torch.zeros_like(i)
    reference = ops.product_sum(tp, *args, i, 3)
    with channel_product_kernels("bmm") as hits:
        with tp.register_forward_hook(lambda module, args, out: out + 1):
            torch.testing.assert_close(ops.product_sum(tp, *args, i, 3), reference + 2)
        torch.testing.assert_close(ops.product_sum(tp, *args, hub, 13), scatter_sum(tp(*args), hub, 13))
        with md_inference_kernels(False):
            torch.testing.assert_close(ops.product_sum(tp, *args, i, 3), reference)
        assert not hits["executed"]
        empty = ops.product_sum(tp, *(a[:0] for a in args), i[:0], 3)
        assert not empty.requires_grad and not empty.count_nonzero()
        assert not hits["executed"]


def test_shared_and_paired_row_kernels_cannot_bypass_a_receiver_sum():
    i = torch.tensor([1, 0, 0, 1])
    for shared, schedule in ((True, "joint"), (False, "bmm")):
        tp = o3.TensorProduct("0e", "0e", "0e", [(0, 0, 0, "uuu", True)], shared_weights=shared)
        x, y, w = _inputs(tp, 4, "cpu")
        if shared:
            w = None
        with patch.object(ops, "_layout", side_effect=AssertionError), channel_product_kernels(schedule) as hits:
            z = ops.product_sum(tp, x, y, w, i, 2)
        assert hits["attempts"] == 1 and hits["executed"] == 0
        torch.testing.assert_close(z, scatter_sum(tp(x, y, w), i, 2))


def test_receiver_bmm_padding_never_reads_a_nonfinite_unused_source():
    tp = o3.TensorProduct("0e", "0e", "0e", [(0, 0, 0, "uvu", True)], shared_weights=False)
    x = torch.tensor([[float("nan")], [1.], [2.]], requires_grad=True)
    i, j = torch.tensor([0, 1, 0, 1, 0]), torch.tensor([1, 2, 1, 2, 1])
    y = torch.ones(5, 1)
    with channel_product_kernels("bmm") as hits:
        out = ops.product_sum(tp, x, y, y, i, 3, j, post_scale=y)
    assert hits["attempts"] == 1 and hits["executed"] == 0
    torch.testing.assert_close(out, x.new_tensor([[3.], [4.], [0.]]))
    grad, = torch.autograd.grad(out.sum(), x)
    torch.testing.assert_close(grad, x.new_tensor([[0.], [3.], [2.]]))


def test_gated_bmm_accounts_for_workspace_and_reads_live_angular_coefficients():
    torch.manual_seed(182)
    tp = _mixed().double()
    x, y, w = [a.double() for a in _inputs(tp, 6, "cpu")]
    g = torch.randn(6, 1, dtype=y.dtype, requires_grad=True)
    i = torch.tensor([1, 1, 0, 1, 0, 0])
    table = next(v for k, v in tp.named_buffers() if "_w3j_" in k)

    def run(gate, budget):
        return ops.product_sum(tp, x, y, w, i, 2, post_scale=gate, budget=budget, schedule="bmm")

    with channel_product_kernels("bmm") as hits, patch("enerzyme.models.mp.fusion_cost.backend_workspace") as record:
        run(None, 2**24)
        plain = record.call_args.args[1]
        table.normal_()
        literal = scatter_sum(tp(x, y, w) * g, i, 2)
        torch.testing.assert_close(run(g, plain), literal, atol=0., rtol=0.)
        gated = record.call_args.args[1]
        assert gated == plain + 3 * y.numel() * y.element_size()
        assert hits["executed"] == 1
        torch.testing.assert_close(run(g, gated), literal, atol=1.e-11, rtol=1.e-11)
        assert hits["executed"] == 2
        # A learned angular coefficient must not be detached or frozen by
        # the layout cache. Its mixed derivative with the gate is observable.
        table.requires_grad_()
        out = run(g, gated)
        assert hits["executed"] == 2
        grad, = torch.autograd.grad(out.sum(), table, create_graph=True)
        mixed, = torch.autograd.grad(grad.square().sum(), g)
        assert torch.isfinite(mixed).all() and mixed.abs().sum() > 0


@pytest.mark.parametrize("pattern", [[32] * 8, [4097, 0, 1, 0, 0, 3, 2, 0]])
def test_receiver_bmm_large_plans_preserve_width_and_only_retain_the_winning_split(pattern):
    # Repeating a degree histogram multiplies every cost by the same factor.
    counts = torch.tensor(pattern)
    copies = 8192
    width, blocks = ops._bmm_rows(counts, 64, 256)
    large = counts.repeat(copies)
    chosen, split = ops._bmm_rows(large, 64, 256)
    assert chosen == width
    if blocks is None:
        assert split is None and chosen == 32
    else:
        assert torch.equal(split, blocks.repeat(copies))
        assert split.untyped_storage().nbytes() == large.numel() * large.element_size()


def test_receiver_bmm_splits_hubs_without_dropping_edges_or_isolated_rows():
    torch.manual_seed(51)
    counts = torch.tensor([37, 0, 3, 0, 7, 2])
    degree, blocks = ops._bmm_rows(counts, 64, 256)
    assert blocks is not None and degree < 37 and int(blocks.sum()) * degree <= 2 * counts.sum()
    index = torch.arange(len(counts)).repeat_interleave(counts)
    perm = torch.randperm(len(index))
    index = index[perm]
    tp = _mixed().double()
    args = [v.double() for v in _inputs(tp, len(index), "cpu", gather=True)]
    j = perm % 5

    def derivatives():
        z = ops.product_sum(tp, *args, index, len(counts), j)
        g = torch.autograd.grad(z.square().sum(), args, create_graph=True)
        return z, g, torch.autograd.grad(sum(v.square().mean() for v in g), args)

    expected = derivatives()
    with channel_product_kernels("bmm") as hits:
        actual = derivatives()
    assert hits["executed"] == 1
    assert not actual[0][counts == 0].count_nonzero()
    torch.testing.assert_close(actual, expected, atol=1.e-10, rtol=1.e-10)


def test_receiver_bmm_unused_output_and_edge_permutation():
    torch.manual_seed(891)
    tp = _product("uvu", 4)
    args = _inputs(tp, 12, "cpu", gather=True)
    j = torch.arange(12) % 5
    for order in (torch.arange(12), torch.randperm(12)):
        index = order % 3
        ref = ops.product_sum(tp, *args, index, 3, j, python_index=False)
        with channel_product_kernels("bmm") as hits:
            actual = ops.product_sum(tp, *args, index, 3, j, python_index=False)
        assert hits["executed"] == 1
        assert not actual[:, -28:].count_nonzero()
        torch.testing.assert_close(actual, ref)


def test_receiver_bmm_calibration_checks_live_workspace():
    from pathlib import Path

    from enerzyme.certification import load_model
    from enerzyme.diagnostics.harness import force_step
    from enerzyme.models.mp.fusion import compile_layers
    from enerzyme.models.mp.fusion_cost import FusionPolicy, trace_fusions

    spec = Path(__file__).resolve().parents[2] / "enerzyme/config/recipes/weighted_paths.yaml"
    net = load_model(spec, device="cpu", dtype=torch.float32, init_seed=28).train()
    x = torch.tensor([[.1, .4, .3], [.9, 0., 0.], [-.5, .8, .7]])
    i, j = torch.where(~torch.eye(3, dtype=torch.bool))
    data = dict(Ra=x, Za=i.new_tensor([8, 1, 1]), idx_i=i, idx_j=j, batch_seg=i.new_zeros(3), N=[3])
    for budget in (1, 2**25):
        compile_layers(net, policy=FusionPolicy(workspace_bytes=budget, algebra=True))
        with trace_fusions() as rows:
            ref = force_step(net, data)
        row, = [r for r in rows if r["workload"].get("operations") == ["bmm_channel_products"]]
        net.layer_plan.policy._trial = row["workload"]
        with trace_fusions() as trial:
            current = force_step(net, data)
        torch.testing.assert_close(ref, current, atol=2.e-4, rtol=2.e-4)
        active, = [r for r in trial if r["workload"] == row["workload"]]
        assert active["selected"] == (budget > 1)
        assert active["backend_workspace_bytes"] > 1

    from enerzyme.models.mp.calibration import calibrate_layers

    report = calibrate_layers(net, data, workspace_bytes=1, repeats=3, algebra=True, max_variants=1)
    assert not report["records"]
    failed, = report["skipped"]
    assert failed["reason"] == "workspace budget"
    assert failed["workspace_bytes"] <= 1 < failed["backend_workspace_bytes"]


@CUDA
@pytest.mark.parametrize("schedule", ["joint", "grouped", "channels_last", "segmented"])
@pytest.mark.parametrize("signed", [False, True])
def test_unequal_channel_widths_and_multiple_right_channels(schedule, signed):
    pytest.importorskip("triton")
    torch.manual_seed(152)
    tp = _mixed().train().cuda()
    x, y, w = _inputs(tp, 61, "cuda", gather=True)
    i, j = torch.randint(7, (61,), device="cuda"), torch.randint(5, (61,), device="cuda")
    p = torch.randn(7, tp.irreps_out.dim, device="cuda").requires_grad_()
    if signed:
        x, w, p = (t._neg_view() for t in (x, w, p))
        i, j = (-i)._neg_view(), (-j)._neg_view()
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


@pytest.mark.parametrize("channels,degree,accepted", [(64, 4, True), (65, 4, False), (512, 3, True), (513, 3, False)])
def test_segmented_double_workgroup_bounds(channels, degree, accepted):
    h = o3.Irrep(degree, (-1)**degree)
    x = o3.Irreps([(channels, o3.Irrep("0e"))])
    y = o3.Irreps([(1, h)])
    z = o3.Irreps([(channels, h)])
    tp = o3.TensorProduct(x, y, z, [(0, 0, 0, "uvu", True)], internal_weights=False, shared_weights=False)
    args = x, y, z, tuple(tp.instructions), tp._specialized_code, torch.device("cpu")
    plan = ops._layout(*args, schedule="segmented", dtype=torch.float64)
    assert (plan is not None) == accepted
    if channels > 256:
        assert ops._layout(*args, schedule="segmented", dtype=torch.float32) is None


@CUDA
@pytest.mark.parametrize("channels,right,out,dtype", [
    (129, "3o", "4e", torch.float32),
    (257, "2e", "3o", torch.float64),
    (512, "2e", "3o", torch.float64),
])
def test_segmented_wide_output_across_warps(channels, right, out, dtype):
    pytest.importorskip("triton")
    torch.manual_seed(5)
    tp = o3.TensorProduct(f"{channels}x1o", f"1x{right}", f"{channels}x{out}", [(0, 0, 0, "uvu", True)],
                          internal_weights=False, shared_weights=False).train().to(device="cuda", dtype=dtype)
    x, y, w = [t.to(dtype) for t in _inputs(tp, 17, "cuda", gather=True)]
    i = torch.arange(17, device="cuda") // 6
    j = torch.randint(5, (17,), device="cuda")
    expected = scatter_sum(tp(x[j], y, w), i, 3)
    with channel_product_kernels("segmented") as counts:
        out = ops.product_sum(tp, x, y, w, i, 3, j)
    assert counts["segmented"] == 1
    tol = dict(atol=3.e-5, rtol=1.e-4) if dtype == torch.float32 else dict(atol=1.e-11, rtol=1.e-11)
    torch.testing.assert_close(out, expected, **tol)
    grad = torch.randn_like(out)
    for a, b in zip(torch.autograd.grad(out, (x, y, w), grad),
                    torch.autograd.grad(expected, (x, y, w), grad), strict=True):
        torch.testing.assert_close(a, b, **tol)


@CUDA
@pytest.mark.parametrize("scalar", [False, True])
def test_segmented_double_checkpoint_and_batched_force_derivatives(scalar):
    pytest.importorskip("triton")
    from enerzyme.models.mace.polar_1s import recompute

    torch.manual_seed(97)
    if scalar:
        # One output slot with two independent right-channel weights.
        tp = o3.TensorProduct("17x0e", "2x0e", "17x0e", [(0, 0, 0, "uvu", True)],
                              shared_weights=False, internal_weights=False)
    else:
        tp = _product("uvu", 17)
    tp.cuda().train()
    tensors = _inputs(tp, 11, "cuda", gather=True)
    i = torch.tensor([2] * 5 + [0, 1, 0, 1, 1, 0], device="cuda")
    j = torch.randint(-5, 5, i.shape, device="cuda")

    def op(x, y, w):
        return ops.product_sum(tp, x, y, w, i, 4, j, index_add=True)

    with stage_md_tables(), channel_product_kernels("segmented") as actual:
        op(*tensors)
        tp.double()
        args = tuple(t.double().detach().requires_grad_() for t in tensors)
        y = recompute(op, *args)
        assert actual["segmented"] == 2  # distinct FP32 and FP64 tables
    # Replay outside the original context must retain its kernel choice.
    probes = torch.randn(2, *y.shape, dtype=y.dtype, device=y.device)

    def derivatives(out):
        first = torch.autograd.grad(out, args, probes, is_grads_batched=True, retain_graph=True)
        force, = torch.autograd.grad(out.sin().mean(), args[0], create_graph=True)
        v = probes.new_ones(2, *force.shape)
        v[1, 1::2].neg_()
        batched = torch.autograd.grad(force, args, v, is_grads_batched=True, retain_graph=True)
        mixed = torch.autograd.grad(force.square().sum(), args)
        return out, *first, force, *batched, *mixed

    got = derivatives(y)
    assert actual["segmented"] > 2
    with channel_product_kernels("joint") as refused:
        expected = derivatives(op(*args))
    assert not refused["executed"]
    for a, b in zip(got, expected, strict=True):
        torch.testing.assert_close(a, b, atol=5e-11, rtol=5e-11)


@CUDA
def test_frozen_segmented_checkpoint_counts_completed_replays():
    pytest.importorskip("triton")
    from enerzyme.models.mp.nn.recompute import tile_checkpoint

    tp = o3.TensorProduct("4x0e", "0e", "4x0e", [(0, 0, 0, "uvu", True)],
                          shared_weights=False, internal_weights=False).double().cuda().eval()
    args = tuple(t.detach().double().requires_grad_() for t in _inputs(tp, 4, "cuda", gather=True))
    i = torch.tensor([0, 0, 1, 1], device="cuda")
    j = torch.tensor([1, 2, 0, 3], device="cuda")

    def run(budget):
        def body(values):
            return ops.product_sum(tp, *values, i, 2, j, python_index=False, budget=budget, schedule="segmented")

        with channel_product_kernels("segmented") as events:
            result = tile_checkpoint(body, tp)(args)
        grads = torch.autograd.grad(result.sum(), args)
        assert events["attempts"] == 2
        assert events["segmented"] == events["executed"] == events["launches"] == (2 if budget is None else 0)
        return result, grads

    torch.testing.assert_close(run(None), run(1), atol=1e-12, rtol=1e-12)


def test_mixed_product_rebuild_in_inference_mode():
    pytest.importorskip("triton")
    from enerzyme.models.mp.equivariant import _product_sum_cuda as kernels

    layout = SimpleNamespace(order=None, inverse=None, paths=((0, 0, 0, 1, 1, 1, 0, 1),))
    x, y, w, g = (torch.full((1, 1), v, dtype=torch.double, requires_grad=True) for v in (1., 2., 3., 4.))
    args = x, y, w, g

    counts = {}

    def vjp(x, y, w, g):
        trial = kernels.BackendTrial(None, counts=counts)
        return kernels._VJP.apply(x, y, w, None, layout, x.new_ones(1, 1), None, g, trial)

    with patch.object(kernels, "_launch", side_effect=FileNotFoundError("ptxas")):
        assert torch.autograd.gradcheck(vjp, args, fast_mode=True)
        counts.clear()
        dx, dy, dw = vjp(*args)
        loss = (dx + dy + dw).sum()
        reference = torch.autograd.grad(((y * w + x * w + x * y) * g).sum(), args)
        with torch.inference_mode():
            actual = torch.autograd.grad(loss, args)
        assert counts["backward_fallback"] == 2
    torch.testing.assert_close(actual, reference)


@CUDA
def test_segmented_double_sparse_adjoints_and_aliases():
    pytest.importorskip("triton")
    from enerzyme.models.mp.equivariant import _product_sum_cuda as kernels

    tp = o3.TensorProduct("0e", "0e", "0e", [(0, 0, 0, "uvu", True)],
                          shared_weights=False, internal_weights=False).double().cuda()
    i = torch.tensor([0, 0, 2], device="cuda")
    j = torch.tensor([1, 2, 2], device="cuda")
    x, y, w = [torch.randn(3, 1, dtype=torch.double, device="cuda", requires_grad=True) for _ in range(3)]
    probes = torch.randn(2, 3, 1, device="cuda", dtype=torch.double)

    def fused(a, b, c):
        with channel_product_kernels("segmented") as hits:
            out = ops.product_sum(tp, a, b, c, i, 3, j)
        assert hits["segmented"] == 1
        return out

    for live in range(3):
        args = [v if k == live else v.detach() for k, v in enumerate((x, y, w))]
        grad, = torch.autograd.grad(fused(*args).sum(), args[live], create_graph=True)
        assert not grad.requires_grad

    def derivatives(out, args):
        first = torch.autograd.grad(out.sum(), args, create_graph=True, retain_graph=True)
        results = []
        for g in first:
            # A missing gradient must remain None even for a batched force loss.
            results.append(torch.autograd.grad(g.sum(), args, allow_unused=True, retain_graph=True))
            results.append(torch.autograd.grad(g, args, probes, is_grads_batched=True, allow_unused=True,
                                               retain_graph=True))
        return first, results

    for args in ((x, y, w), (x, y, x), (x, x, x)):
        a, b, c = args
        fields = tuple(dict.fromkeys(args))
        ref = scatter_sum(tp(a[j], b, c), i, 3)
        expected = derivatives(ref, fields)
        torch.testing.assert_close(derivatives(fused(*args), fields), expected, rtol=1e-11, atol=1e-11)

    # The user may switch the execution policy between derivative orders.
    out = fused(x, y, w)
    dx, = torch.autograd.grad(out.sum(), x, create_graph=True, retain_graph=True)
    previous = torch.get_deterministic_debug_mode()
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
        with patch.object(kernels, "_launch", side_effect=AssertionError):
            dx2, = torch.autograd.grad(out.sum(), x)
            pair = torch.autograd.grad(dx.sum(), (y, w))
        torch.testing.assert_close(dx, dx2)
        torch.testing.assert_close(pair, (w, y))
    finally:
        torch.set_deterministic_debug_mode(previous)


@CUDA
def test_segmented_double_charges_materialized_negative_inputs():
    pytest.importorskip("triton")
    tp = o3.TensorProduct("512x0e", "0e", "512x0e", [(0, 0, 0, "uvu", True)],
                          shared_weights=False, internal_weights=False).eval().double().cuda()
    i = torch.arange(64, device="cuda") % 2
    j = 1 - i
    x, y, w = [torch.randn(*shape, device="cuda", dtype=torch.double) for shape in [(2, 512), (64, 1), (64, 512)]]

    def run(a, b, dst, src, budget, expected):
        with patch("enerzyme.models.mp.fusion_cost.backend_workspace") as record, channel_product_kernels() as counts:
            result = ops.product_sum(tp, a, y, b, dst, 2, src, python_index=False, budget=budget, schedule="segmented")
        assert counts["segmented"] == expected
        return result, record.call_args.args[-1]

    ref, base = run(x, w, i, j, 1 << 17, 1)
    args = tuple(torch._neg_view(-v) for v in (x, w, i, j))
    size = base + sum(v.nbytes for v in args)
    assert base < 1 << 17 < size
    for extra in (0, 1):
        out, charged = run(*args, size - extra, 1 - extra)
        assert charged == size
        torch.testing.assert_close(out, ref, rtol=1e-11, atol=1e-11)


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

    net.double()
    data["Ra"] = x.double()
    report = calibrate_layers(net, data, repeats=3, algebra=True, max_variants=1, tolerance=1.e-9)
    record, = [r for r in report["records"] if r["workload"].get("operations") == ["segmented_channel_products"]]
    assert record["verified"] and record["backend_workspace_bytes"] > 1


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
