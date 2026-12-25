"""Check checkpoint layout and double backward of the E2Former scalar projections."""
import pytest
import torch

from enerzyme.models.e2former.so3_ops import SO3Linear2Scalar
from scripts.benchmarks.architectures.bench_e2former_projection import double_errors, original_projection


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA projection"
))])
@pytest.mark.parametrize("order", [0, 2, 3])
def test_projection_value_and_double_backward(device, order):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(19)
        old = SO3Linear2Scalar(7, 10, order, hidden_features=8).double()
        with torch.no_grad():
            old.bias.normal_()
        new = SO3Linear2Scalar(7, 10, order, hidden_features=8).double()
        inputs = torch.randn(2, 3, 7, (order + 1)**2, dtype=torch.double).transpose(-1, -2)
    assert set(old.state_dict()) == {
        "weight", "bias", "weight2", "expand_index", "final_linear.0.weight", "final_linear.0.bias",
        "final_linear.1.weight", "final_linear.1.bias", "final_linear.3.weight", "final_linear.3.bias",
    }
    new.load_state_dict(old.state_dict(), strict=True)

    def derivatives(module, forward):
        x = inputs.to(device).detach().requires_grad_()
        y = forward(module.to(device), x)
        args = (x, *module.parameters())
        first = torch.autograd.grad(y.square().sum(), args, create_graph=True)
        second = torch.autograd.grad(first[0].square().sum(), args)
        return y, first, second

    expected = derivatives(old, original_projection)
    observed = derivatives(new, SO3Linear2Scalar.forward)
    torch.testing.assert_close(observed, expected, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("name", ["e2former_v3", "e2former_v3_flash"])
def test_projection_in_force_training(name):
    with torch.random.fork_rng(devices=[]):
        for error in double_errors(name).values():
            assert error < 1e-10
