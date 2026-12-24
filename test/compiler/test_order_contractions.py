"""Per-call SO(2) contraction plans retain native weights and module semantics."""
from unittest.mock import patch

import pytest
import torch

from enerzyme.models.mp.equivariant.so2.ops import SO2Linear
from enerzyme.models.mp.equivariant.so2.program import ORDER_CONTRACTIONS, OrderLinear
from enerzyme.models.mp.fusion_cost import trace_fusions
from enerzyme.models.mp.nn.md_kernels import md_inference_kernels


DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA"))]


def test_order_benchmark_uses_the_same_dispatch_guard():
    from scripts.benchmarks.operators.bench_order_contractions import compare

    with torch.random.fork_rng(devices=range(torch.cuda.device_count())):
        row = compare(16, 2, 1, 8, 16, torch.float64, cycles=1, pack=False)
    for mode in ("frozen_input_vjp", "mixed"):
        assert set(row[mode]) == set(ORDER_CONTRACTIONS[1:])
        assert all(result["max_abs_delta"] < 1e-9 for result in row[mode].values())


def _audited(layer, x, contraction, *, selected):
    with trace_fusions() as rows:
        rows.append(dict(workload=dict(rule="recipe_contractions"), selected=True))
        result = layer(x, contraction)
    assert rows[0]["selected"] is selected
    if not selected:
        assert rows[0]["reason"] == "backend declined"
    return result


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("lmax,mmax,cin,cout,extra", [(1, 1, 3, 7, 0), (3, 2, 11, 5, 4), (4, 4, 8, 12, None)])
@pytest.mark.parametrize("grid", [False, True])
def test_contraction_mixed_gradients(device, dtype, lmax, mmax, cin, cout, extra, grid):
    torch.manual_seed(851)
    native = SO2Linear(cin, cout, lmax, mmax, extra, optimize=False).to(device=device, dtype=dtype)
    layer = OrderLinear(cin, cout, lmax, mmax, extra).to(device=device, dtype=dtype)
    layer.load_state_dict(native.state_dict(), strict=True)
    count = layer.layout.num_coefficients
    if grid:
        # The inverse grid projection stores the edge axis between rows and channels.
        x = torch.randn(count, 71, cin, dtype=dtype, device=device).transpose(0, 1).requires_grad_()
    else:
        # Edge gaps are allowed, with a nonzero storage offset and contiguous signs.
        x = torch.randn(71, count + 2, cin, dtype=dtype, device=device)[:, 1:-1].requires_grad_()
    probe = torch.randn_like(x)

    def derivatives(op, result):
        values = (result,) if extra is None else result
        variables = (x, *op.parameters())
        loss = sum(y.square().sum() for y in values)
        grads = torch.autograd.grad(loss, variables, create_graph=True)
        mixed = torch.autograd.grad(grads[0], variables, probe)
        return values, grads, mixed

    reference = derivatives(native, native(x))
    tol = 1e-4 if dtype == torch.float32 else 1e-11
    assert ORDER_CONTRACTIONS == ("auto", "separate", "packed", "gauss")
    for contraction in ORDER_CONTRACTIONS:
        result = _audited(layer, x, contraction, selected=True)
        torch.testing.assert_close(derivatives(layer, result), reference, atol=tol, rtol=tol)
    torch.testing.assert_close(layer(x), layer(x, contraction="auto"), atol=0, rtol=0)
    native.load_state_dict(layer.state_dict(), strict=True)


def test_frozen_auto_duplicates_and_shared_calls():
    layer = OrderLinear(5, 3, 3, 3, pack=True).double().requires_grad_(False)
    # Auto packs frozen pairs when E >= 3I. In the middle case only the
    # narrower orders qualify, so requesting an all-packed layer is distinct.
    for edges, different in [(10, True), (32, True), (60, False)]:
        x = torch.randn(edges, layer.layout.num_coefficients, 5, dtype=torch.double, requires_grad=True)
        ref = layer(x)
        for method in ("packed", "separate", "gauss"):
            out = _audited(layer, x, method, selected=(method != "packed" or different))
            torch.testing.assert_close(out, ref)
            grad, = torch.autograd.grad(out.square().sum(), x)
            expected, = torch.autograd.grad(ref.square().sum(), x, retain_graph=True)
            torch.testing.assert_close(grad, expected)
        torch.testing.assert_close(layer(x), ref, atol=0, rtol=0)
        assert all(m.pack for m in layer.so2_m_linear)


def test_edge_gauge_and_angular_derivative():
    torch.manual_seed(81)
    layer = OrderLinear(5, 7, 4, 3, 2).double()
    x = torch.randn(13, layer.layout.num_coefficients, 5, dtype=torch.double)
    theta = torch.randn(13, 1, 1, dtype=torch.double, requires_grad=True)

    def rotate(values):
        zero, *pairs = values.split(layer.block_sizes, dim=1)
        parts = [zero]
        for m, pair in enumerate(pairs, 1):
            real, imag = pair.chunk(2, dim=1)
            cosine, sine = (m * theta).cos(), (m * theta).sin()
            parts.extend((cosine * real - sine * imag, sine * real + cosine * imag))
        return torch.cat(parts, dim=1)

    for method in ORDER_CONTRACTIONS[1:]:
        y, scalars = layer(x, method)
        ref = rotate(y)
        tilted, extra = _audited(layer, rotate(x), method, selected=True)
        torch.testing.assert_close((tilted, extra), (ref, scalars), rtol=1e-11, atol=1e-11)
        delta, = torch.autograd.grad(tilted - ref, theta, torch.randn_like(ref))
        torch.testing.assert_close(delta, torch.zeros_like(delta), rtol=0, atol=1e-10)


def test_instrumentation_and_guarded_layouts():
    layer = OrderLinear(4, 5, 2, 2)
    x = torch.randn(13, layer.layout.num_coefficients, 4)
    order = layer.so2_m_linear[0]
    for module in (layer, layer.fc_m0, order, order.fc):
        calls = []
        with module.register_forward_hook(lambda *_: calls.append(1)):
            torch.testing.assert_close(_audited(layer, x, "gauss", selected=False), layer(x))
        assert len(calls) == 2
    with patch.object(order.fc, "forward", wraps=order.fc.forward) as call:
        _audited(layer, x, "packed", selected=False)
        assert call.call_count == 1
    with md_inference_kernels(False):
        _audited(layer, x, "separate", selected=False)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        assert _audited(layer, x, "gauss", selected=False).dtype == torch.bfloat16
    with patch.object(torch, "get_float32_matmul_precision", return_value="high"):
        _audited(layer, x, "packed", selected=False)
    with patch.object(torch, "are_deterministic_algorithms_enabled", return_value=True):
        _audited(layer, x, "separate", selected=False)
    for sample in (x[:0], x[:1].expand_as(x), torch.randn(11, 9, 8)[..., ::2]):
        torch.testing.assert_close(_audited(layer, sample, "packed", selected=False), layer(sample))
    for op in (OrderLinear(4, 5, 2, 0), OrderLinear(4, 5, 2, 2, optimize=False)):
        sample = x[:, :op.layout.num_coefficients].contiguous()
        torch.testing.assert_close(_audited(op, sample, "gauss", selected=False), op(sample))
    with pytest.raises(ValueError, match="contraction"):
        layer(x, "invalid")


def test_compilation_uses_native_projection():
    layer = OrderLinear(4, 5, 2, 2, 2).double()
    x = torch.randn(17, layer.layout.num_coefficients, 4, dtype=torch.double)
    compiled = torch.compile(layer, backend="eager", fullgraph=True)
    torch.testing.assert_close(compiled(x, "gauss"), layer(x), rtol=0, atol=0)
