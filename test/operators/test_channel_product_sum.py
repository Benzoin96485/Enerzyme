"""Exercise channel contraction independently of any preset or published weights."""

from types import SimpleNamespace
from unittest.mock import patch

from e3nn import o3
import pytest
import torch

from enerzyme.models.mp.dataflow import Op
from enerzyme.models.mp.equivariant import product_sum as ops
from enerzyme.models.mp.nn.md_kernels import md_inference_kernels, stage_md_tables
from enerzyme.models.mp.ops.scatter import scatter_sum
from enerzyme.models.mp.recipe.lower import _product_sums

CUDA = pytest.mark.skipif(not torch.cuda.is_available() or not torch.version.cuda, reason="CUDA")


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
        for p, (xs, hs, zs, a, c) in enumerate(plan.paths):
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
