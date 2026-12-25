import pytest
import torch

from enerzyme.models.mp.message.filtered_sender import filtered_sender
from enerzyme.models.mp.message.scalar import large_md_filter
from enerzyme.models.mp.nn.md_kernels import md_inference_kernels
from enerzyme.models.mp.ops import scatter_sum


def test_native_fallback_preserves_gather_and_indexing():
    x = torch.arange(4.0)[:, None]
    sender = torch.tensor([3, -1, 1])
    weight = torch.tensor([[2.0], [4.0], [3.0]])
    with md_inference_kernels():
        assert not large_md_filter(weight)
        torch.testing.assert_close(filtered_sender(x, weight, sender, wrap=True), x[sender] * weight)
        with pytest.raises((IndexError, RuntimeError)):
            filtered_sender(x, weight, sender)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA kernel")
@pytest.mark.parametrize("scaled", [False, True], ids=["physnet", "schnet"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_filtered_sender_outputs_and_mixed_derivatives(dtype, scaled):
    pytest.importorskip("triton")
    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(303)

    def rand(*shape):
        return torch.randn(shape, device=device, dtype=dtype, generator=generator)

    # Duplicate senders, an isolated node, partial tiles, and strided incoming gradients.
    sender = torch.tensor([1, 1, 2, 1, 3, 0, 4, 0, 2, 3, 5], device=device)
    x = rand(8, 13).requires_grad_()
    weight = rand(len(sender), 13).requires_grad_()
    receiver = None
    if scaled:
        envelope = rand(len(sender), 1).requires_grad_()
        reference = x.index_select(0, sender) * (weight * envelope)
        inputs = (x, weight, envelope)
    else:
        sender[-1] = -3
        envelope = None
        receiver = torch.tensor([5, 2, 2, 1, 1, 0, 5, 3, 4, 3, 4], device=device)
        reference = scatter_sum(weight * x[sender], receiver, x.size(0))
        inputs = (x, weight)

    fast = filtered_sender(x, weight, sender, envelope, wrap=not scaled, receiver=receiver)
    assert type(fast.grad_fn).__name__ == "_FilteredSenderBackward"
    upstream = rand(13, len(reference)).T
    tolerance = dict(rtol=5e-5, atol=1e-5) if dtype == torch.float32 else dict(rtol=1e-12, atol=1e-13)
    torch.testing.assert_close(fast, reference, **tolerance)
    ref_grad = torch.autograd.grad(reference, inputs, upstream, create_graph=True)
    grad = torch.autograd.grad(fast, inputs, upstream, retain_graph=True)
    torch.testing.assert_close(grad, ref_grad, **tolerance)

    higher = torch.autograd.grad(fast, inputs, upstream, create_graph=True)
    directions = tuple(rand(*g.shape) for g in higher)
    torch.testing.assert_close(torch.autograd.grad(higher, inputs, directions),
                               torch.autograd.grad(ref_grad, inputs, directions), **tolerance)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA dispatch")
def test_filter_dispatch_respects_deterministic_and_compiler_fallback(monkeypatch):
    from enerzyme.models.mp.message import filtered_sender as backend

    x = torch.randn(3, 5, device="cuda", requires_grad=True)
    weight = torch.randn(2, 5, device="cuda")
    sender = torch.tensor([2, 1], device="cuda")
    with monkeypatch.context() as patch:
        patch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: True)
        y = backend.filtered_sender(x, weight, sender)
        assert type(y.grad_fn).__name__ != "_FilteredSenderBackward"
        torch.testing.assert_close(y, x[sender] * weight)

    with torch.autograd.forward_ad.dual_level():
        tangent = torch.randn_like(x)
        dual = torch.autograd.forward_ad.make_dual(x, tangent)
        result = backend.filtered_sender(dual, weight, sender)
        torch.testing.assert_close(torch.autograd.forward_ad.unpack_dual(result).tangent,
                                   tangent[sender] * weight)

    # A broken optional compiler must affect only the eligible configuration.
    pytest.importorskip("triton")
    monkeypatch.setattr(backend, "_unavailable", set())

    def unavailable(*args):
        raise RuntimeError("no kernel image is available")

    monkeypatch.setattr(backend._FilteredSender, "apply", unavailable)
    y = backend.filtered_sender(x, weight, sender)
    assert (x.device, x.dtype, x.size(1)) in backend._unavailable
    torch.testing.assert_close(y, x[sender] * weight)
