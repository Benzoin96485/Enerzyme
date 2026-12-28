"""Views consumed by the direct (non-generated) channel kernel."""

import pytest
import torch


def test_direct_column_offset_widens_before_multiplication(monkeypatch):
    pytest.importorskip("triton")
    from enerzyme.models.mp.equivariant import _analytic_cuda as backend

    # Run the kernel's offset arithmetic on host tensors without allocating
    # the 8.7 GB backing storage for a [1, 32] view with this column stride.
    monkeypatch.setattr(backend, "tl", torch)
    channel = torch.arange(32, dtype=torch.int32)
    offset = backend._column_offset.fn(channel, 70_000_000, 0, 1)
    torch.testing.assert_close(offset, channel.long() * 70_000_000)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_direct_resolves_negative_inputs_and_cotangents(monkeypatch, device):
    pytest.importorskip("triton")
    from enerzyme.models.mp.equivariant import _analytic_cuda as backend

    if device == "cuda" and not (torch.version.cuda and torch.cuda.is_available()):
        pytest.skip("CUDA")
    if device == "cpu":
        # Check the actual pointers and strides supplied to every launch.
        # Identity endpoints and one scalar path make all pullbacks products.
        class ScalarKernel:
            def __getitem__(self, grid):
                def launch(a, b, c, index, out, edges, centers, *args):
                    assert not any(v.is_neg() for v in (a, b, c, index))
                    assert args[:3] == tuple(v.stride(0) for v in (a, b, c))
                    assert args[4:7] == tuple(v.stride(-1) for v in (a, b, c))
                    out.copy_(a * b * c)

                return launch

        monkeypatch.setattr(backend, "_contract", ScalarKernel())

    def negative(value):
        return torch.full((3, 4), value * 1j, dtype=torch.complex64, device=device).conj().imag

    x = negative(2).requires_grad_()
    y = torch.full_like(x, 3., requires_grad=True)
    w = torch.full_like(x, .5, requires_grad=True)
    g = negative(7).requires_grad_()
    rows = torch._neg_view(-torch.arange(len(x), device=device))
    assert x.is_neg() and g.is_neg() and rows.is_neg()
    terms = (((0, 1), (0, 1), (0, 1), (0, 1), 1.),)
    spec = (terms, 4, (x.shape,) * 4, False, False)

    def check(out):
        first = torch.autograd.grad(out, (x, y, w), g, create_graph=True)
        second = torch.autograd.grad(first, (x, y, w, g), (negative(1),) * 3)
        return out, first, second

    result = check(backend._Triple.apply(x, y, w, rows, spec, 3))
    torch.testing.assert_close(result, check(x * y.index_select(0, rows) * w))


@pytest.mark.parametrize("stride", [0, 2])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_generated_pullback_normalizes_reloaded_endpoint(monkeypatch, stride, device):
    pytest.importorskip("triton")
    from enerzyme.models.mp.equivariant import _analytic_cuda as backend, _triton_polynomial as generated

    if device == "cuda" and not (torch.version.cuda and torch.cuda.is_available()):
        pytest.skip("CUDA")
    if device == "cpu":
        def product(data, index, sizes, target, endpoint, *args):
            assert index.is_contiguous()
            a, b, c = data
            return a * b.index_select(0, index) * c if target == 3 else a.index_select(0, index) * b * c

        monkeypatch.setattr(generated, "row_product", product)

    def unpack(t):
        if t.dtype != torch.long:
            return t
        restored = t[:1].expand_as(t) if stride == 0 else torch.stack((t, t.flip(0)), 1)[:, 0]
        assert restored.stride() == (stride,)
        return restored

    x = torch.ones(3, 4, device=device, requires_grad=True)
    y = torch.arange(12, device=device, dtype=x.dtype).view_as(x)
    rows = torch.tensor([1, 1, 1] if stride == 0 else [1, 0, 2], device=device)
    terms = (((0, 1), (0, 1), (0, 1), (0, 1), 1.),)
    with torch.autograd.graph.saved_tensors_hooks(lambda t: t.detach(), unpack):
        out = backend._Triple.apply(x, y, torch.ones_like(x), rows, (terms, 4, (x.shape,) * 4, False, True), 3)
    dx, = torch.autograd.grad(out.sum(), x)
    torch.testing.assert_close(dx, y.index_select(0, rows))


@pytest.mark.parametrize("generate", [False, True])
@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("scalar", [False, True])
def test_channel_pullbacks_without_raw_storage(monkeypatch, generate, shared, scalar):
    pytest.importorskip("triton")
    from enerzyme.models.mp.equivariant import _analytic_cuda as kernel
    from enerzyme.models.mp.fusion_cost import trace_fusions

    def tensor(*shape):
        return torch.randn(*shape, dtype=torch.double, requires_grad=True)

    x, y = tensor(5, 8), tensor(3, 8)
    w = tensor(4) if shared else tensor(5, 4)
    inputs = x, y, w
    rows = torch.tensor([0, -1, 1, -1, 0])
    # Two products contribute to one block of interleaved channels.
    terms = (((0, 2), (1, 2), (0, 1), (0, 2), 0.125), ((1, 2), (0, 2), (0, 1), (0, 2), -0.5))
    ref = (x[:, ::2] * y[rows, 1::2] * 0.125 - x[:, 1::2] * y[rows, ::2] * 0.5) * w
    expected = torch.stack((ref, torch.zeros_like(ref)), -1).reshape_as(x)
    if scalar:
        # A dot product fills every column of the scalar cotangent.
        x, y = tensor(5, 12), tensor(3, 12)
        inputs = x, y, w
        terms = tuple(((j, 3), (j, 3), (0, 1), (0, 1), 1.) for j in range(3))
        expected = (x * y[rows]).view(5, 4, 3).sum(-1) * w
    sizes = tuple(t.shape for t in (*inputs, expected))
    hidden = torch._efficientzerotensor(*w.shape, dtype=w.dtype)
    assert kernel._Triple.apply(x, y, hidden, rows, (terms, 4, sizes, True, generate), 3) is None

    # Use a known forward and exercise the actual recursive pullbacks.
    class Known:
        def __getitem__(self, grid):
            return lambda a, b, c, index, out, *args: out.copy_(expected)

    with trace_fusions() as events, monkeypatch.context() as mock:
        events.append(dict(workload=dict(rule="recipe_contractions"), selected=True))
        if generate:
            from enerzyme.models.mp.equivariant import _triton_polynomial as generated
            mock.setattr(generated, "row_product", lambda *a: expected.detach())
        else:
            mock.setattr(kernel, "_contract", Known())
        got = kernel._Triple.apply(x, y, w, rows, (terms, 4, sizes, True, generate), 3)
    assert events[0]["selected"]

    def gradients(y, g, batched, higher=False):
        return torch.autograd.grad(y, inputs, g, is_grads_batched=batched, create_graph=higher, retain_graph=True)

    zeros = torch._efficientzerotensor(*got.shape, dtype=got.dtype)
    torch.testing.assert_close(gradients(got, zeros, False), gradients(expected, zeros, False))
    assert not events[0]["selected"]
    probes = tensor(3, *got.shape)
    torch.testing.assert_close(gradients(got, probes, True), gradients(expected, probes, True))
    actual = gradients(got, probes, True, True)
    reference = gradients(expected, probes, True, True)
    torch.testing.assert_close(actual, reference)

    def mixed(first):
        return torch.autograd.grad(sum(t.square().sum() for t in first), (*inputs, probes))

    torch.testing.assert_close(mixed(actual), mixed(reference))


def test_generated_pullback_preserves_multiplication_and_sum_order():
    pytest.importorskip("triton")
    from enerzyme.models.mp.equivariant import _analytic_cuda as kernel

    # 0e x 2e -> 2e. Y * W overflows before applying the probe. Summing
    # three positive terms before the negative term also overflows.
    y = torch.tensor([[1., 1., 2., -2., 0.]]) * 1e19
    w = torch.full((1, 1), 1e20)
    g = torch.full_like(y, 0.1)
    terms = tuple(((0, 1), (j, 5), (0, 1), (j, 5), 1.) for j in range(5))
    spec = (terms, 1, (w.shape, y.shape, w.shape, g.shape), False, True)
    dx = kernel._tensor_product([y, w, g], None, spec, 0)
    torch.testing.assert_close(dx, (y.double() * w * g).sum(-1, keepdim=True).float())
