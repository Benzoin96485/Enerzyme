"""Distance and learned-frequency derivatives of the shared DPA4/DPA4C basis."""

import math

import pytest
import torch

from enerzyme.models.mp.basis.hybrid import safe_sinc
from enerzyme.models.mp.basis.radial import BesselC3RadialBasis


@pytest.mark.parametrize("window", [False, True])
def test_signed_bessel_frequency_and_responses(window):
    layer = BesselC3RadialBasis(5, 3, apply_envelope=window).double()
    w = layer.freqs
    with torch.no_grad():
        w.copy_(torch.tensor([[-2., 0., 2.]]))
    r = torch.tensor([[0.001], [0.3], [1.5]], dtype=torch.double, requires_grad=True)
    expected = (w * r).sin() / r
    if window:
        expected = expected * layer.envelope(r)
    result = layer(r)
    torch.testing.assert_close(result, expected)
    seed = torch.arange(1, 10, dtype=r.dtype).reshape_as(result)
    for a, b in zip(torch.autograd.grad(result, (r, w), seed),
                    torch.autograd.grad(expected, (r, w), seed), strict=True):
        torch.testing.assert_close(a, b, atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize("window", [False, True])
@pytest.mark.parametrize("frequency", [-2., 0., 2.])
def test_removable_singularity_has_correct_curvature(window, frequency):
    layer = BesselC3RadialBasis(5, 1, apply_envelope=window).double()
    with torch.no_grad():
        layer.freqs.fill_(frequency)
    r = torch.zeros(1, 1, dtype=torch.double, requires_grad=True)
    value = layer(r)
    dr, dw = torch.autograd.grad(value, (r, layer.freqs), create_graph=True)
    drr, = torch.autograd.grad(dr, r, create_graph=True)
    drrw, = torch.autograd.grad(drr, layer.freqs)
    assert value.item() == frequency
    assert dr.item() == 0
    assert dw.item() == 1
    assert drr.item() == pytest.approx(-frequency**3 / 3)
    assert drrw.item() == pytest.approx(-frequency**2)
    assert torch.autograd.gradgradcheck(layer, (r,))


def test_inactive_series_cannot_overflow_half_backward():
    x = torch.tensor([-100., 0., 100.], dtype=torch.float16, requires_grad=True)
    y = safe_sinc(x)
    grad, = torch.autograd.grad(y.sum(), x)
    assert torch.isfinite(grad).all()
    assert grad[1] == 0
    p = math.pi * x.detach()[::2]
    torch.testing.assert_close(grad[::2], math.pi * (p.cos() - p.sin() / p) / p)
