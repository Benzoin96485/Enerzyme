"""A nested coordinate VJP should use the precision of its recorded operations."""

import pytest
import torch

from enerzyme.models.layers.gradient import ForceLayer


@pytest.mark.parametrize("device,dtype", [
    ("cpu", torch.float16), ("cpu", torch.bfloat16), ("cuda", torch.float16),
])
@pytest.mark.parametrize("training", [False, True])
@pytest.mark.parametrize("mixed", [False, True])
def test_nested_force_precision(device, dtype, training, mixed):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    rng = torch.Generator().manual_seed(321)
    x = torch.randn(5, 3, generator=rng).to(device).requires_grad_()
    w = torch.randn(3, 8, generator=rng).to(device).requires_grad_()
    layer = ForceLayer().train(training)
    with torch.autocast(device, dtype=dtype):
        with torch.autocast(device, enabled=False):
            e = (x @ w).square().sum()
        if mixed:
            e = torch.stack([e, (x @ w).square().sum()])[None]
        actual = layer.get_Fa(e, x)
        assert torch.is_autocast_enabled(device)
    expected = layer.get_Fa(e, x)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    if training:
        def derivative(force):
            return torch.autograd.grad(force.square().mean(), w, retain_graph=True)[0]
        torch.testing.assert_close(derivative(actual), derivative(expected), rtol=0, atol=0)
