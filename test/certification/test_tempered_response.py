"""Removable singularities in scalar activations and screened interactions."""

import math

import pytest
import torch

from enerzyme.models.layers.electrostatics import aimnet_charge_damping, coulomb_kernel
from enerzyme.models.mp.nn.activation import ShiftedSoftplus


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_shifted_softplus_zero_temperature_and_mixed_derivatives(dtype):
    m = ShiftedSoftplus(5, initial_alpha=2., initial_beta=0., learnable=True).to(dtype)
    with torch.no_grad():
        m.beta.copy_(torch.tensor([0., 1e-12, -1e-9, 0.75, -1.5], dtype=dtype))
    x = torch.tensor([[1.5, 1.5, -2., -1., 0.], [-.5, 1., 2., .2, 2.]], dtype=dtype, requires_grad=True)
    y = m(x)
    dx, db = torch.autograd.grad(y.sum(), (x, m.beta), create_graph=True)
    mixed, = torch.autograd.grad(dx.sum(), m.beta)
    prob = (m.beta * x).sigmoid()
    torch.testing.assert_close(dx, m.alpha * prob)
    torch.testing.assert_close(mixed, (m.alpha * x * prob * (1 - prob)).sum(0))
    torch.testing.assert_close(db[:3], x[:, :3].square().sum(0) / 4)
    torch.testing.assert_close(y[:, :3], x[:, :3] + m.beta[:3] * x[:, :3].square() / 4)
    assert torch.isfinite(db).all()


def test_shifted_softplus_small_argument_gradgrad():
    m = ShiftedSoftplus(initial_beta=0., learnable=True).double()
    x = torch.tensor([[-.5], [2.]], dtype=torch.double, requires_grad=True)

    def apply(x, b):
        return torch.func.functional_call(m, {"beta": b}, (x,))

    assert torch.autograd.gradgradcheck(apply, (x, m.beta))
    for beta in (0.0625 - 1e-8, 0.0625, 0.0625 + 1e-8):
        with torch.no_grad():
            m.beta.fill_(beta)
        expected = math.log1p(math.expm1(beta) / 2) / beta
        assert m(torch.ones(1, dtype=torch.double)).item() == pytest.approx(expected, abs=3e-15)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_screened_inverse_distance_short_range_response(dtype):
    r = torch.tensor([1e-8, 1e-6, 1e-4, .1, 2., 4.6, 8.], dtype=dtype, requires_grad=True)
    y = aimnet_charge_damping(r) * coulomb_kernel(r)
    slope, = torch.autograd.grad(y.sum(), r)
    values, gradients = [], []
    for d in r.tolist():
        s = min(d / 4.6, 1 - 1e-6)
        # Evaluate the damping and its analytic derivative in double precision.
        log_screen = -s*s / (1 - s*s)
        value = -math.expm1(log_screen) / d
        values.append(value)
        gradients.append(2*math.exp(log_screen) / (4.6 * (1-s*s))**2 - value/d)
    torch.testing.assert_close(y, r.new_tensor(values), atol=0, rtol=2e-6)
    torch.testing.assert_close(slope, r.new_tensor(gradients), atol=0, rtol=2e-6)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_screening_near_clamp_stays_finite(dtype):
    r = torch.tensor([0., 2., 4.6, 6.], dtype=dtype, requires_grad=True)
    y = aimnet_charge_damping(r)
    dr, = torch.autograd.grad(y.sum(), r)
    assert y.dtype == dtype and torch.isfinite(dr).all()
    assert y[0] == 0 and y[-1] == 1
