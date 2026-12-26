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
