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
