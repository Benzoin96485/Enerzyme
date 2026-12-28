"""Arithmetic controls must survive both legacy and per-backend PyTorch APIs."""

import json

from e3nn import o3
import pytest
import torch

from enerzyme.models.mp.backend_precision import full_precision_matmul
from enerzyme.models.mp.equivariant.product_sum import channel_product
from enerzyme.models.mp.fusion_cost import target
from enerzyme.models.mp.nn.md_kernels import channel_product_kernels
from enerzyme.models.mp.precision_identity import backend_controls, numerical_target
from enerzyme.models.mp.replay import _RadiusReplay


@pytest.fixture
def matmul_policy():
    original = torch.get_float32_matmul_precision()
    # Legacy setters can turn an inherited default into an explicit override.
    settings = [(op, op.fp32_precision) for op in (
        getattr(torch.backends.mkldnn, "matmul", None), torch.backends.cuda.matmul
    ) if hasattr(op, "fp32_precision")]
    try:
        yield torch.set_float32_matmul_precision
    finally:
        torch.set_float32_matmul_precision(original)
        for op, value in settings:
            op.fp32_precision = value


@pytest.mark.parametrize("mode", ["highest", "high", "medium"])
def test_standard_precision_keeps_existing_target_and_replay_keys(matmul_policy, mode):
    matmul_policy(mode)
    assert full_precision_matmul() == (mode == "highest")
    assert target("cpu")["precision"] == mode
    assert _RadiusReplay._settings()[:2] == (mode, torch.backends.cudnn.allow_tf32)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required"))])
def test_so2_reduced_precision_keeps_native_orders_and_rotation(matmul_policy, device):
    from enerzyme.models.mp.equivariant.so2.radial import gather_degree_rotate
    from enerzyme.models.mp.equivariant.so2.utils import can_pack_frozen_pair, can_pack_pair, frozen_order_input

    x = torch.randn(512, 4, 32, device=device, requires_grad=True)
    pair = x[:, 1:3]
    fc = torch.nn.Linear(32, 64, bias=False, device=device).requires_grad_(False)
    matmul_policy("high")
    assert not can_pack_pair(fc, pair)
    assert not can_pack_frozen_pair(fc, pair)
    assert frozen_order_input(fc, pair) is pair
    args = (x, torch.randn(512, 2, 32, device=device), torch.randn(512, 4, 4, device=device),
            torch.tensor([0, 1, 1, 1], device=device), torch.arange(512, device=device))
    actual = gather_degree_rotate(*args)
    assert "GatherRotate" not in type(actual.grad_fn).__name__
    torch.testing.assert_close(actual, gather_degree_rotate(*args, optimize=False), atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_reduced_precision_preserves_grid_rotation_and_vector_projections(matmul_policy):
    pytest.importorskip("triton")
    from enerzyme.models.mp.equivariant.s2.grid import SO3Grid
    from enerzyme.models.mp.equivariant.s2.product import grid_product
    from enerzyme.models.mp.ops._rotated_sum_cuda import fused
    from enerzyme.models.mp.ops.cartesian_messages import polar_update, projected_update
    from enerzyme.models.mp.ops.csr import FrozenCSR

    def x(*shape):
        return torch.randn(*shape, device="cuda", requires_grad=True)

    grid = SO3Grid(2, 2, resolution_list=[8, 8], use_m_primary=True).cuda()
    matmul_policy("high")
    edges = 128
    coeffs = x(edges, 9, 64)
    out = grid_product(coeffs, grid)
    assert "ProductBackward" not in type(out.grad_fn).__name__
    torch.testing.assert_close(out, grid_product(coeffs, grid, optimize=False), rtol=0, atol=0)

    i = torch.arange(edges, device="cuda") // 2
    j = i.flip(0)
    assert fused(x(edges, 4), coeffs, x(edges, 9, 9), i, edges // 2) is None
    graph = FrozenCSR(i, j, edges // 2, triton=True)
    args = (x(edges, 3, 16), x(edges, 64), x(edges), x(edges, 3))
    v = x(edges // 2, 3, 16)
    proj = torch.nn.Linear(64, 16, bias=False, device="cuda").requires_grad_(False)
    tail = (x(edges, 3, 16), x(edges, 3, 16), proj)
    out = projected_update(graph, *args, v, v, *tail)
    assert "VectorMemory" not in type(out.grad_fn).__name__
    torch.testing.assert_close(out, polar_update(*args, v[i], v[j], *tail), rtol=0, atol=0)


@pytest.mark.skipif(not hasattr(torch.backends.mkldnn, "matmul"), reason="Requires per-op oneDNN precision")
def test_backend_override_falls_back_and_invalidates_calibration(matmul_policy):
    matmul_policy("highest")
    reference = target("cpu")
    tp = o3.TensorProduct("2x1o + 2x1o", "2x2e", "2x1o + 2x1o", shared_weights=False,
                          instructions=[(i, 0, i, "uuu", True) for i in (0, 1)])
    x, y, w = (torch.randn(3, n) for n in (12, 10, 4))
    torch.backends.mkldnn.matmul.fp32_precision = "bf16"
    assert not full_precision_matmul()
    current = numerical_target("cpu")
    assert json.loads(json.dumps(current)) == current != reference
    assert _RadiusReplay._settings()[0] == current["precision"]
    with channel_product_kernels("grouped") as events:
        actual = channel_product(tp, x, y, w)
    assert events["attempts"] == 1 and events["executed"] == 0
    torch.testing.assert_close(actual, tp(x, y, w), atol=0, rtol=0)
    torch.backends.cuda.matmul.fp32_precision = "tf32"
    assert target("cpu") != current

    # The legacy getter can still report "high" despite a oneDNN override.
    matmul_policy("high")
    torch.backends.mkldnn.matmul.fp32_precision = "ieee"
    assert target("cpu")["precision"] != "high"


@pytest.mark.skipif(not hasattr(torch.backends.mkldnn, "matmul"), reason="Requires per-op oneDNN precision")
def test_backend_modes_win_over_a_stale_highest_setting(matmul_policy, monkeypatch):
    matmul_policy("highest")
    monkeypatch.setattr(torch, "get_float32_matmul_precision", lambda: "highest")
    torch.backends.mkldnn.matmul.fp32_precision = "bf16"
    assert not full_precision_matmul() and target("cpu")["precision"] != "highest"
    torch.backends.mkldnn.matmul.fp32_precision = "ieee"
    torch.backends.cuda.matmul.fp32_precision = "tf32"
    assert not full_precision_matmul() and target("cpu")["precision"] != "highest"


@pytest.mark.skipif(not hasattr(torch.backends.mkldnn, "conv"), reason="Requires per-op oneDNN precision")
def test_cpu_convolution_only_adds_a_key_for_reduced_precision(monkeypatch):
    monkeypatch.setattr(torch.backends.mkldnn.conv, "fp32_precision", "ieee")
    monkeypatch.setattr(torch.backends.mkldnn.rnn, "fp32_precision", "ieee")
    standard = target("cpu")
    assert "mkldnn_precision" not in standard
    torch.backends.mkldnn.conv.fp32_precision = "bf16"
    assert target("cpu") == dict(standard, mkldnn_precision={"conv": "bf16"})


@pytest.mark.skipif(not hasattr(torch.backends.cudnn, "conv"), reason="Requires per-op cuDNN precision")
def test_distinct_cudnn_controls_are_replayable_without_a_gpu(monkeypatch):
    cudnn = torch.backends.cudnn
    monkeypatch.setattr(cudnn.conv, "fp32_precision", "ieee")
    monkeypatch.setattr(cudnn.rnn, "fp32_precision", "tf32")
    first = backend_controls("cuda")["cudnn_tf32"]
    assert _RadiusReplay._settings()[1] == first
    cudnn.conv.fp32_precision = "tf32"
    cudnn.rnn.fp32_precision = "ieee"
    second = backend_controls("cuda")["cudnn_tf32"]
    assert _RadiusReplay._settings()[1] == second != first


def _example(x: torch.Tensor):
    if full_precision_matmul():
        return x + 1
    return x


def test_eager_precision_guard_is_not_frozen_into_captured_graphs():
    x = torch.zeros(1)
    torch.testing.assert_close(torch.jit.script(_example)(x), x)
    torch.testing.assert_close(torch.compile(_example, backend="eager", fullgraph=True)(x), x)
