"""Regressions for training precision controls."""

import pytest
import torch


def test_precision_scope_restores_on_exception():
    from enerzyme.models.mp.nn.md_kernels import channel_product_kernels, md_inference_kernels, md_kernel_settings

    settings = md_kernel_settings()
    with pytest.raises(RuntimeError, match="stop"):
        with channel_product_kernels():
            assert md_kernel_settings()["channel_products"]
            with md_inference_kernels(False):
                assert md_kernel_settings()["enabled"] is False
                raise RuntimeError("stop")
    assert md_kernel_settings() == settings


def test_feature_cast_changes_the_affine_vjp_even_with_identical_values():
    """The same affine head sees equal values but different incoming adjoints."""
    x = torch.linspace(-1., 1., 16).requires_grad_()
    w = torch.linspace(.1, .9, 16).reshape(1, -1)
    cast = x.half().float()
    outputs = {
        "fp32": w @ x,
        "values": w @ (cast.detach() + (x - x.detach())),
        "feature": w @ cast,
        "weight": w.half().float() @ x,
    }
    with torch.autocast("cpu", dtype=torch.float16):
        outputs["amp"] = torch.nn.functional.linear(x, w)
    rows = {k: (y.detach(), torch.autograd.grad(y.sum(), x)[0]) for k, y in outputs.items()}
    assert torch.equal(rows["values"][0], rows["feature"][0])
    assert torch.equal(rows["values"][1], rows["fp32"][1])
    for mode in ("feature", "amp"):
        assert torch.equal(rows[mode][1], rows["weight"][1])
        assert not torch.equal(rows[mode][1], rows["fp32"][1])
