"""FP64 equivalence of the fused and degree-specific SO3Linear2Scalar paths."""

import pytest
import torch

from enerzyme.models.e2former.so3_ops import SO3Linear2Scalar
from scripts.benchmarks.architectures.bench_e2former_degree import packed_projection


def _derivatives(model, x, forward):
    y = forward(model, x)
    args = (x, *model.parameters())
    d1 = torch.autograd.grad(y.square().sum(), args, create_graph=True)
    d2 = torch.autograd.grad(d1[0].square().mean(), args)
    return y, d1, d2


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_degree_projection(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    torch.manual_seed(41)
    model = SO3Linear2Scalar(128, 256, 2, hidden_features=32).double().to(device)
    x = torch.randn(2, 9, 128, dtype=torch.double, device=device, requires_grad=True)
    reference = _derivatives(model, x, packed_projection)
    result = _derivatives(model, x, SO3Linear2Scalar.forward)
    torch.testing.assert_close(result, reference, rtol=1e-10, atol=1e-10)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("third", [False, True])
def test_fused_contraction_derivatives(third):
    pytest.importorskip("triton")
    from enerzyme.models.e2former._degree_cuda import fused_degree_dot

    args = dict(device="cuda", dtype=torch.double, requires_grad=True)
    z = torch.randn(9, 3, 128, **args)
    b = torch.randn(1, 1, 64, **args)
    out = fused_degree_dot(z, b)
    if out is None:
        pytest.skip("optional Triton backend unavailable")
    a, r = z.chunk(2, -1)
    expected = torch.cat(((a[0] + b[0]) * r[0], (a[1:4] * r[1:4]).sum(0), (a[4:] * r[4:]).sum(0)), -1)

    def derivatives(y):
        first = torch.autograd.grad(y.square().mean(), (z, b), create_graph=True)
        second = torch.autograd.grad(sum(v.square().sum() for v in first), (z, b), create_graph=third)
        higher = torch.autograd.grad(sum(v.square().sum() for v in second), (z, b)) if third else ()
        return y, first, second, higher

    torch.testing.assert_close(derivatives(out), derivatives(expected), rtol=1e-10, atol=1e-10)
    assert fused_degree_dot(z.transpose(1, 2), b) is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_default_v3_double_backward():
    from scripts.benchmarks.architectures.bench_e2former_degree import CUTOFF, SEED, build, default_params, double_errors, molecular_batch

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(SEED)
        params, layers = default_params("e2former_v3")
        params["cutoff_sr"] = CUTOFF
        model = build("e2former_v3", layers, params).float().cuda()
        errors = double_errors(model, molecular_batch("cuda"))
    assert max(errors.values()) < 1e-9
