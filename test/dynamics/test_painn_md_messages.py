import pytest
import torch

from enerzyme.models.mp.nn.md_kernels import md_inference_kernels
from enerzyme.models.mp.ops.gated_vector import gated_vector_sum
from enerzyme.models.painn.interaction import PaiNNInteraction


@pytest.mark.parametrize("repeat", [1, 256])
def test_negative_sender_and_empty_graph(repeat):
    torch.manual_seed(13)
    n, width = 3, 64
    layer = PaiNNInteraction(width).double()
    q = torch.randn(n, width, dtype=torch.float64)
    v = torch.randn(n, 3, width, dtype=torch.float64)
    weight = torch.randn(4 * repeat, 3 * width, dtype=torch.float64)
    direction = torch.randn(4 * repeat, 3, dtype=torch.float64)
    receiver = torch.tensor([2, 1, 2, 0]).repeat(repeat)
    sender = torch.tensor([1, -2, 0, -1]).repeat(repeat)
    torch.testing.assert_close(layer(q, v, weight, direction, receiver, sender, n),
                               layer(q, v, weight, direction, receiver, sender % n, n))
    torch.testing.assert_close(layer(q, v, weight[:0], direction[:0], receiver[:0], sender[:0], n),
                               (q, v))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA kernel")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("frozen_vector", [True, False])
def test_gated_vector_sum_derivatives(dtype, frozen_vector):
    pytest.importorskip("triton")
    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(23)

    def rand(*shape):
        return torch.randn(shape, device=device, generator=generator, dtype=dtype)

    # Uneven edge and feature tiles, isolated atoms, repeated and unordered endpoints.
    n, edges, width = 83, 2053, 33
    receiver, sender = torch.randint(n - 1, (2, edges), generator=generator, device=device)
    v = rand(n, 3, width).requires_grad_(not frozen_vector)
    d = rand(edges, 3).requires_grad_()
    gates = rand(edges, 3 * width).requires_grad_()
    _, a, b = gates.chunk(3, dim=-1)
    inputs = (d, gates) if frozen_vector else (v, d, gates)
    args = (v, d, a, b, receiver, sender, n)
    reference = gated_vector_sum(*args, training=True)
    with md_inference_kernels():
        fused = gated_vector_sum(*args, training=False)
    assert type(fused.grad_fn).__name__ == "_GatedVectorSumBackward"
    upstream = rand(n, width, 3).transpose(1, 2)
    tolerance = dict(rtol=5e-5, atol=1.5e-5) if dtype == torch.float32 else dict(rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(fused, reference, **tolerance)

    ref_grad = torch.autograd.grad(reference, inputs, upstream, create_graph=True)
    first = torch.autograd.grad(fused, inputs, upstream, retain_graph=True)
    torch.testing.assert_close(first, ref_grad, **tolerance)
    higher = torch.autograd.grad(fused, inputs, upstream, create_graph=True)
    probes = tuple(rand(*g.shape) for g in higher)
    torch.testing.assert_close(torch.autograd.grad(higher, inputs, probes),
                               torch.autograd.grad(ref_grad, inputs, probes), **tolerance)
