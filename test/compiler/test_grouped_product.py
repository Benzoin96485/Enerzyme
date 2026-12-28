"""Independent row weights on disjoint channel outputs, including force pullbacks."""

from unittest.mock import patch

from e3nn import o3
import pytest
import torch

from enerzyme.models._e3nn_codegen import traceable_e3nn_kernels
from enerzyme.models.equflash.interaction_v2 import BiLinearGate
from enerzyme.models.mp.equivariant._grouped_product import grouped_product
from enerzyme.models.mp.equivariant.e3nn.dispatch import install_generated_kernels


def _product(specialized=True):
    # Two multiplicities, scalar and cross shortcuts, and several outputs
    # from the same ordered pair. Weights follow reverse output order.
    left = o3.Irreps("3x1o + 5x2e + 3x2e + 5x1o")
    right = o3.Irreps("3x1o + 5x1o + 5x2e + 3x0e")
    paths = [(i, j, (a.mul, ir)) for i, a in enumerate(left) for j, b in enumerate(right)
             if a.mul == b.mul for ir in a.ir * b.ir]
    instructions = [(i, j, k, "uuu", True) for k, (i, j, _) in enumerate(paths)]
    return o3.TensorProduct(left, right, o3.Irreps([out for _, _, out in paths]), instructions[::-1],
                            shared_weights=False, _specialized_code=specialized)


def _inputs(tp, dtype):
    x, y = (torch.randn(4, layout.dim + 2, dtype=dtype)[:, 1:-1].requires_grad_()
            for layout in (tp.irreps_in1, tp.irreps_in2))
    weights = torch.nn.Parameter(torch.randn(4, tp.weight_numel * 2, dtype=dtype))
    return x, y, weights


@pytest.mark.parametrize("specialized", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_grouped_product_preserves_order_values_and_mixed_derivatives(specialized, dtype):
    torch.manual_seed(220)
    tp = _product(specialized).to(dtype)
    x, y, weights = _inputs(tp, dtype)
    delta = torch.randn(4, tp.irreps_out.dim, dtype=dtype, requires_grad=True)

    def evaluate(fused):
        w = weights[:, 1::2]
        z = grouped_product(tp, x, y, w, None) if fused else tp(x, y, w)
        assert z is not None
        grad = torch.autograd.grad(z, (x, y, weights), delta, create_graph=True)
        mixed = torch.autograd.grad(sum(g.square().mean() for g in grad), (x, y, weights, delta))
        return z, grad, mixed

    # Build cached constants in inference mode and then use them in training.
    with torch.inference_mode():
        assert grouped_product(tp, x, y, weights[:, 1::2], None) is not None
    eps = 4.e-5 if dtype == torch.float32 else 1.e-11
    torch.testing.assert_close(evaluate(True), evaluate(False), atol=eps, rtol=eps)


def test_grouped_product_reads_live_tables_and_declines_observable_changes():
    torch.manual_seed(321)
    with traceable_e3nn_kernels():
        tp = BiLinearGate("4x0e + 4x1o + 4x2e + 4x3o + 4x4e").tp
    install_generated_kernels(tp)
    assert len(tp.instructions) == 26
    x, y, weights = _inputs(tp, torch.float32)
    w = weights[:, 1::2]
    kernel = tp._compiled_main_left_right
    name = next(k for k in tp.state_dict() if "_w3j_" in k)

    def run(budget=None):
        return grouped_product(tp, x, y, w, budget)

    before = run()
    for assign in (False, True):
        state = tp.state_dict()
        state[name] = torch.randn_like(state[name])
        tp.load_state_dict(state, assign=assign)
        actual = run()
        torch.testing.assert_close(actual, tp(x, y, w), rtol=4.e-5, atol=4.e-5)
        assert not torch.equal(actual, before)
        before = actual

    with patch("enerzyme.models.mp.fusion_cost.backend_workspace") as record:
        assert run(2**24) is not None
        size = record.call_args.args[1]
        assert size > 1 and run(size) is not None
        with patch.object(torch, "block_diag", side_effect=AssertionError):
            assert run(size - 1) is None
        # eval() does not disable autograd when differentiating a force.
        tp.eval()
        assert run(size - 1) is None
        with torch.no_grad():
            assert run(size - 1) is not None
        tp.train()
    with tp.register_forward_hook(lambda module, args, result: result + 1):
        assert run() is None
    with kernel.register_forward_pre_hook(lambda module, args: args):
        assert run() is None
    with patch.object(tp, "forward", lambda *args: 0):
        assert run() is None
    with patch.object(torch, "get_float32_matmul_precision", return_value="medium"):
        assert run() is None
    assert grouped_product(tp, x, y, w.double(), None) is None
    assert grouped_product(tp, x, y, w[:1], None) is None
    with torch.no_grad():
        x[0, 0] = float("nan")
        assert run() is None
        x[0, 0] = 0.
        backup = x.clone(), y.clone()
        x.fill_(torch.finfo(x.dtype).max)
        y.fill_(2.)
        assert run() is None
        x.copy_(backup[0])
        y.copy_(backup[1])
    table = tp.get_buffer(name).requires_grad_()
    assert run() is None
    assert torch.autograd.grad(tp(x, y, w).sum(), table)[0].abs().sum() > 0


@pytest.mark.parametrize("a,b,w", [(1.e17, 1.e17, 1.e-45), (1.e-30, 1.e-15, 1.e35)])
def test_grouped_product_declines_rescaling_that_can_lose_gradients(a, b, w):
    tp = o3.TensorProduct("2e", "2e", "0e + 2e + 4e",
                          [(0, 0, k, "uuu", True) for k in range(3)], shared_weights=False).float()
    x = torch.tensor([[a, 0., 0., 0., 0.]], dtype=torch.float32, requires_grad=True)
    y = x.new_tensor([[b, 0., 0., 0., 0.]])
    weights = x.new_full((1, 3), w, requires_grad=True)
    if weights[0, 0].item() == 0:
        pytest.skip("CPU flushes subnormal inputs to zero")
    assert grouped_product(tp, x, y, weights, None) is None
    gradients = torch.autograd.grad(tp(x, y, weights)[0, 0].square(), (x, weights))
    assert all(t.isfinite().all() for t in gradients)


def test_grouped_product_does_not_overflow_before_applying_a_small_weight():
    # All entries of the outer product fit. A column sum in the projection
    # exceeds float32 before the multiplication by the row weight.
    tp = o3.TensorProduct("1e + 1e", "2e", "1e + 1e",
                          [(0, 0, 0, "uuu", True), (1, 0, 1, "uuu", True)], shared_weights=False).float()
    x = 1.8e19 * torch.tensor([[1., 1., 1., 1.e-20, 1.e-20, 1.e-20]], dtype=torch.float32)
    y = 1.8e19 * x.new_tensor([[1., 0., -1., 1., 1.]])
    weights = x.new_full((1, 2), 1.e-3)
    assert torch.isfinite(x.abs().amax() * y.abs().amax())
    assert grouped_product(tp, x, y, weights, None) is None
    assert torch.isfinite(tp(x, y, weights)).all()


@pytest.mark.parametrize("shared,rights,outputs", [
    (False, [0, 1], [0, 1]), (False, [0, 0], [0, 0]), (True, [0, 0], [0, 1]), (False, [0], [1]),
])
def test_grouped_product_declines_unshared_work_or_overlapping_outputs(shared, rights, outputs):
    tp = o3.TensorProduct("2x2e + 2x2e", "2x1o + 2x1o", "2x1o + 2x1o",
                          [(i, rights[i], k, "uuu", True) for i, k in enumerate(outputs)], shared_weights=shared)
    x, y, weights = _inputs(tp, torch.float32)
    assert grouped_product(tp, x, y, weights[:, 1::2], None) is None
