"""Check which mixed Swish derivatives are actually evaluated."""
from collections import Counter

import pytest
import torch

from enerzyme.models.mp.nn import md_kernels as kernels
from enerzyme.models.mp.nn.activation import Swish

CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA scaled Swish kernels")


def _ordinary(x, a, b):
    return a * x * (b * x).sigmoid()


def _draw(*dims, device="cpu"):
    return torch.randn(*dims, device=device, dtype=torch.double, requires_grad=True)


@pytest.mark.parametrize("batch", [False, True])
@pytest.mark.parametrize("mask", range(1, 8))
def test_mixed_trainable_swish_can_rebuild_every_probe(monkeypatch, mask, batch):
    # CPU exercises the same differentiable fallback. The first adjoint
    # depends on two operands and the channel parameters are broadcast.
    torch.manual_seed(411)
    monkeypatch.setattr(kernels, "_swish_kernels", lambda: (None, None, kernels._swish_vjp))
    x, a, b = _draw(2, 6)[:, ::2], _draw(1), _draw(1)
    args = x, a, b
    probes = [_draw(2, *v.shape) if batch else _draw(*v.shape) for v in args]

    def compute(custom):
        g = x.cos() + b
        if custom:
            dx, da, db = kernels._SwishVJP.apply(g, x, a, b)
            first = dx, da.sum_to_size(a.shape), db.sum_to_size(b.shape)
        else:
            first = torch.autograd.grad(_ordinary(*args), args, g, create_graph=True)
        values, cotangents = zip(*[(v, p) for i, (v, p) in enumerate(zip(first, probes)) if mask & (1 << i)])
        mixed = torch.autograd.grad(values, args, cotangents, is_grads_batched=batch,
                                    create_graph=True, allow_unused=True)
        higher = torch.autograd.grad(sum(v.square().sum() for v in mixed if v is not None), args, allow_unused=True)
        return first, mixed, higher

    torch.testing.assert_close(compute(True), compute(False), rtol=1.e-11, atol=1.e-12)


def test_independent_swish_edges_and_absent_grads(monkeypatch):
    monkeypatch.setattr(kernels, "_swish_kernels", lambda: (None, None, kernels._swish_vjp))
    x, a = _draw(3, 2), _draw(2)
    dx, _, _ = kernels._SwishVJP.apply(x, x, a, a)
    ref, = torch.autograd.grad(_ordinary(x, a, a), x, x, create_graph=True)
    with torch.inference_mode():
        actual = torch.autograd.grad(dx, (x, a), torch.ones_like(x))
        expected = torch.autograd.grad(ref, (x, a), torch.ones_like(x))
    torch.testing.assert_close(actual, expected, atol=1.e-12, rtol=1.e-12)
    # d(da)/da is absent. Sending zeros through an unrequested branch
    # could both activate weight decay and propagate inf * 0 from it.
    a = torch.full((2,), float("inf"), dtype=x.dtype, requires_grad=True)
    b = _draw(2)
    _, da, _ = kernels._SwishVJP.apply(torch.ones_like(x), x, a, b)
    gx, ga, gb = torch.autograd.grad(da.sum(), (x, a, b), allow_unused=True)
    assert ga is None and gx.isfinite().all() and gb.isfinite().all()


@CUDA
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_swish_training_dispatch_and_force_loss(monkeypatch, dtype):
    torch.manual_seed(412)
    counts = Counter()

    def trace(i, fn):
        def measured(*args):
            counts[i] += 1
            return fn(*args)
        return measured

    ops = tuple(trace(i, fn) for i, fn in enumerate(kernels._swish_kernels()))
    monkeypatch.setattr(kernels, "_swish_kernels", lambda: ops)
    act = Swish(12).cuda().to(dtype).train()
    x = torch.randn(18, 24, device="cuda", dtype=dtype, requires_grad=True)[:, ::2]

    def loss():
        y = act(x)
        energy = y.square().sum()
        force, = torch.autograd.grad(energy, x, create_graph=True)
        grads = torch.autograd.grad(force.square().mean() + energy, (x, act.alpha, act.beta))
        return y, force, grads

    expected = loss()
    with kernels.scaled_swish_kernels() as counters:
        assert kernels.md_kernel_settings()["scaled_swish"]
        with kernels.md_inference_kernels(False):
            torch.testing.assert_close(loss(), expected)
        with torch.autocast("cuda"):
            act(x)
        assert not counts
        later = kernels.checkpoint_kernel_call(loss)
    assert "scaled_swish" not in kernels.md_kernel_settings()
    actual = later()
    torch.testing.assert_close(actual, expected)
    assert counters == dict(attempts=2, executed=1)
    assert counts == {0: 1, 2: 2, 3: 1}
    counts.clear()
    with kernels.scaled_swish_kernels():
        act.eval().requires_grad_(False)
        out = act(x)
        torch.autograd.grad(out.sum(), x)
    assert counts == {0: 1, 1: 1}


@CUDA
def test_swish_trainable_gradient_checks_and_toolchain_fallback(monkeypatch):
    torch.manual_seed(413)
    args = _draw(2, 2, device="cuda"), _draw(1, device="cuda"), _draw(1, device="cuda")
    assert torch.autograd.gradgradcheck(kernels._ForceSwish.apply, args, check_batched_grad=True, fast_mode=True)
    assert torch.autograd.gradcheck(kernels._SwishVJP.apply, (_draw(2, 2, device="cuda"), *args),
                                    check_batched_grad=True, fast_mode=True)

    def unavailable(*_):
        raise RuntimeError("NVRTC unavailable")

    kernels0 = kernels._swish_kernels()
    monkeypatch.setattr(kernels, "_nvrtc_unavailable", set())
    monkeypatch.setattr(kernels, "_swish_kernels", lambda: (*kernels0[:3], unavailable))

    def mixed(y):
        dx, = torch.autograd.grad(y.sum(), args[0], create_graph=True)
        return torch.autograd.grad(dx.sum(), args)

    torch.testing.assert_close(mixed(kernels._ForceSwish.apply(*args)), mixed(_ordinary(*args)))
    assert args[0].device in kernels._nvrtc_unavailable
