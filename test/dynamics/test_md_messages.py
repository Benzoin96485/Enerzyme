"""Eager MD operator parity, including force derivatives and ordinary training."""
import pytest
import torch

from enerzyme.models.mp.nn.activation import Swish
from enerzyme.models.mp.nn.md_kernels import md_inference_kernels
from enerzyme.models.spookynet.interaction import LocalInteraction

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_md_swish_coordinate_derivatives_and_training(device, dtype):
    torch.manual_seed(29)
    act = Swish(12).to(device=device, dtype=dtype).eval()
    x = torch.randn(16, 12, device=device, dtype=dtype, requires_grad=True)
    with md_inference_kernels():
        actual = act(x)
        with md_inference_kernels(False):
            expected = act(x)
    def scale_grads(out):
        return torch.autograd.grad(out.sum(), (act.alpha, act.beta), retain_graph=True)
    torch.testing.assert_close(scale_grads(actual), scale_grads(expected))
    grad, = torch.autograd.grad(actual.sum(), x, retain_graph=True)
    dx, = torch.autograd.grad(actual.sum(), x, create_graph=True)
    dx_ref, = torch.autograd.grad(expected.sum(), x, create_graph=True)
    d2, = torch.autograd.grad(dx.sum(), x)
    d2_ref, = torch.autograd.grad(dx_ref.sum(), x)
    torch.testing.assert_close((actual, grad, dx, d2), (expected, dx_ref, dx_ref, d2_ref))
    act.train()
    with md_inference_kernels():
        grads = torch.autograd.grad(act(x).sum(), (act.alpha, act.beta))
    assert all(g.abs().sum() > 0 for g in grads)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_swish_saturation_preserves_finite_adjoints(monkeypatch, device, dtype):
    from enerzyme.models.mp.nn import md_kernels as kernels

    if device == "cpu":
        # Exercise the differentiable backward even without a CUDA compiler.
        def ordinary(x, a, b):
            return a * x * (b * x).sigmoid()

        monkeypatch.setattr(kernels, "_swish_kernels", lambda: (ordinary,))
    huge = 1e20 if dtype == torch.float32 else 1e160
    args = dict(dtype=dtype, device=device, requires_grad=True)
    x = torch.tensor([[huge, huge]], **args)
    a = torch.tensor([1., 1. / huge], **args)
    b = torch.tensor([1., huge], **args)
    first = kernels._FusedSwish.apply(x, a, b) if device == "cpu" else kernels.md_swish(x, a, b)
    expected = a * x * (b * x).sigmoid()
    reference = torch.autograd.grad(expected.sum(), (x, a, b))
    assert all(t.isfinite().all() for t in reference)
    for create_graph in (False, True):
        actual = torch.autograd.grad(first.sum(), (x, a, b), retain_graph=True, create_graph=create_graph)
        torch.testing.assert_close(actual, reference, atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA scaled Swish kernels")
def test_swish_batched_cotangents_and_input_broadcast(monkeypatch):
    from enerzyme.models.mp.nn import md_kernels as kernels

    act = Swish(16).cuda().double().eval()
    x = torch.randn(7, 16, device="cuda", dtype=torch.double, requires_grad=True)
    probes = torch.randn(3, 7, 16, device=x.device, dtype=x.dtype)
    with md_inference_kernels():
        actual = act(x)
    # A legacy batched VJP can enter well after an ordinary forward.
    def deferred(y):
        return torch.autograd.grad(y, (x, act.alpha, act.beta), probes, is_grads_batched=True)

    def unexpected():
        raise AssertionError("Jiterator cannot consume a batched gradient or reduce an expanded input")

    monkeypatch.setattr(kernels, "_swish_kernels", unexpected)
    with md_inference_kernels(False):
        torch.testing.assert_close(deferred(actual), deferred(act(x)))
        reference = act(x[:, :1])
    with md_inference_kernels():
        torch.testing.assert_close(act(x[:, :1]), reference, atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA local message kernels")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_md_sorted_messages_first_and_second_derivatives(dtype):
    pytest.importorskip("triton")
    from enerzyme.models.mp.graph import GraphContext
    from enerzyme.models.spookynet.interaction import _sorted_orbitals

    torch.manual_seed(7)
    layer = LocalInteraction(12, 5, 1, 1, 1, 1, 1).to(device="cuda", dtype=dtype).eval()
    nodes = 5
    i = torch.tensor([3, 0, 0, 4, 3], device="cuda")
    j = torch.tensor([0, 1, 3, 2, 1], device="cuda")
    vals = [torch.randn(shape, device="cuda", dtype=dtype, requires_grad=True)
            for shape in [(nodes, 12), (len(i), 5), (len(i), 3), (len(i), 5)]]
    x, rbf, pij, dij = vals
    ctx = GraphContext(i, j, nodes, rbf=rbf)
    expected = layer(x, rbf, pij, dij, i, j)
    actual = layer(x, *_sorted_orbitals(ctx, pij, dij))
    def derivatives(out, higher):
        return torch.autograd.grad(out.square().sum(), vals, retain_graph=True, create_graph=higher)
    grad = derivatives(actual, False)
    grad2 = derivatives(actual, True)
    ref = derivatives(expected, True)
    def mixed(d):
        return torch.autograd.grad(sum(item.square().sum() for item in d),
                                   (x, layer.radial_d.weight), retain_graph=True)
    atol, rtol = (4e-5, 5e-5) if dtype == torch.float32 else (1e-10, 1e-10)
    torch.testing.assert_close((actual, grad, grad2, mixed(grad2)), (expected, ref, ref, mixed(ref)),
                               atol=atol, rtol=rtol)

def test_md_radial_preserves_forward_hooks_and_checkpoint_keys():
    torch.manual_seed(11)
    layer = LocalInteraction(8, 5, 1, 1, 1, 1, 1).double().eval()
    rbf = torch.randn(14, 5, dtype=torch.float64, requires_grad=True)
    keys = tuple(layer.state_dict())
    def reference():
        return torch.cat([layer.radial_s(rbf), layer.radial_p(rbf), layer.radial_d(rbf)], dim=-1)
    torch.testing.assert_close(layer._md_radial(rbf), reference())
    handle = layer.radial_p.register_forward_hook(lambda module, args, out: out + 1)
    try:
        torch.testing.assert_close(layer._md_radial(rbf), reference())
    finally:
        handle.remove()
    assert tuple(layer.state_dict()) == keys
