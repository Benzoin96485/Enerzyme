import pytest
import torch

from enerzyme.models.mp.equivariant.body_order import rejection_inner
from enerzyme.models.mp.nn.md_kernels import md_inference_kernels
from enerzyme.models.mp.ops.rejection import vector_rejection


def test_optional_backend_errors_distinguish_missing_tools_from_execution_failures():
    from enerzyme.models.mp.ops.triton_support import toolchain_unavailable

    assert toolchain_unavailable(RuntimeError("Failed to find C compiler"))
    assert toolchain_unavailable(AssertionError("libcuda.so cannot found!"))
    assert not toolchain_unavailable(RuntimeError("CUDA out of memory"))
    assert not toolchain_unavailable(RuntimeError("illegal memory access"))


def test_rejection_fallback_with_channelwise_directions():
    from enerzyme.models.mp.ops.md_rejection import try_md_rejection_inner

    x, y, u = (torch.randn(4, 3, 5, dtype=torch.float64) for _ in range(3))
    assert try_md_rejection_inner(x, y, u) is None
    with md_inference_kernels():
        expected = (vector_rejection(x, u) * vector_rejection(y, -u)).sum(1)
        torch.testing.assert_close(rejection_inner(x, y, u), expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA kernel")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("angular,width", [(3, 37), (8, 128)])
def test_rejection_forward_forces_and_higher_derivatives(dtype, angular, width):
    pytest.importorskip("triton")
    from enerzyme.models.mp.ops.md_rejection import try_md_rejection_inner

    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(974)

    def rand(*shape):
        return torch.randn(shape, dtype=dtype, device=device, generator=gen)

    # Degree slices of polynomial harmonics can have a larger stride between edges.
    x, y = (rand(7, angular + 2, width)[:, 1:-1].requires_grad_() for _ in range(2))
    u = rand(7, angular + 2)[:, 1:-1]
    u[0].zero_()
    u.requires_grad_()
    upstream = rand(7, width)
    reference = (vector_rejection(x, u) * vector_rejection(y, -u)).sum(1)
    fast = try_md_rejection_inner(x, y, u)
    if fast is None:
        pytest.skip("rejection kernel unavailable with the installed CUDA toolchain")
    tolerance = dict(rtol=4e-5, atol=2e-4) if dtype == torch.float32 else dict(rtol=2e-12, atol=1e-11)
    torch.testing.assert_close(fast, reference, **tolerance)
    inputs = (x, y, u)
    ref_grad = torch.autograd.grad(reference, inputs, upstream, create_graph=True)
    fast_grad = torch.autograd.grad(fast, inputs, upstream)
    torch.testing.assert_close(fast_grad, ref_grad, **tolerance)
    with md_inference_kernels():
        higher = torch.autograd.grad(rejection_inner(x, y, u), inputs, upstream, create_graph=True)
    weights = [rand(*t.shape) for t in higher]
    for left, right in zip(torch.autograd.grad(higher, inputs, weights),
                           torch.autograd.grad(ref_grad, inputs, weights)):
        torch.testing.assert_close(left, right, **tolerance)
