"""Dense inverse rotation, head scaling and receiver summation."""

import importlib

import pytest
import torch

from enerzyme.models.mp.ops.rotated_sum import rotated_sum


def _inputs(edges, k, device="cpu", dtype=torch.float64, heads=4, dim=16):
    torch.manual_seed(77)

    def rand(*shape):
        return (torch.randn(*shape, device=device, dtype=dtype) * 0.25).requires_grad_()

    # Views of larger layouts, including a transposed inverse.
    w = rand(edges, heads + 1)[:, :heads]
    x = rand(edges, k + 1, heads * dim)[:, 1:, :]
    a = rand(edges, k, 9).transpose(1, 2)
    i = torch.randint(0, 11, (edges,), device=device)
    return w, x, a, i, 12


def _oracle(w, x, a, i, n):
    v = x.unflatten(-1, (w.shape[1], -1))
    y = torch.einsum("erk,ekhd,eh->erhd", a, v, w).flatten(-2)
    return y.new_zeros(n, *y.shape[1:]).index_add(0, i, y)


def _compare(args, *, fused=False, optimize=True, signed=False):
    w, x, a, i, n = args
    if signed:
        w, x, a = (t._neg_view() for t in (w, x, a))
        i = (-i)._neg_view()
    y = rotated_sum(w, x, a, i, n, optimize=optimize)
    if fused:
        assert type(y.grad_fn).__name__ == "_RotatedSumBackward"
    ref = _oracle(w, x, a, i, n)
    # A non-linear loss exercises the derivative with respect to the upstream
    # gradient as well as perturbations of all three primal inputs.
    probes = [torch.randn_like(t) for t in (w, x, a)]
    if signed:
        probes = [t._neg_view() for t in probes]

    def derivatives(out):
        inputs = (w, x, a)
        d = torch.autograd.grad(out.sin().sum(), inputs, create_graph=True)
        dd = torch.autograd.grad(d, inputs, probes)
        return (out, *d, *dd)

    for actual, expected in zip(derivatives(y), derivatives(ref)):
        tol = 1e-10 if w.dtype == torch.float64 else 2e-4
        torch.testing.assert_close(actual, expected, rtol=tol, atol=tol)
    assert not torch.count_nonzero(y[-1])


@pytest.mark.parametrize("k", [9, 7, 3, 4])
@pytest.mark.parametrize("optimize", [True, False])
def test_dense_and_truncated(k, optimize):
    _compare(_inputs(19, k, heads=3, dim=5), optimize=optimize)


def test_gradcheck():
    args = _inputs(3, 2, heads=2, dim=2)
    assert torch.autograd.gradcheck(rotated_sum, args, fast_mode=True)
    assert torch.autograd.gradgradcheck(rotated_sum, args, fast_mode=True)


def test_empty_edges():
    args = _inputs(0, 9)
    torch.testing.assert_close(rotated_sum(*args), torch.zeros(12, 9, 64, dtype=torch.float64))


def test_validation():
    w, x, a, i, n = _inputs(9, 7)
    for malformed in [(w[:1], x, a, i), (w, x, a[:1], i), (w, x, a[:, :, :-1], i),
                      (w, x, a, i[:-1]), (w, x, a, i.float()), (w, x[..., :-1], a, i)]:
        with pytest.raises(ValueError):
            rotated_sum(*malformed, n)


def test_compile_reference():
    args = _inputs(7, 9)
    compiled = torch.compile(rotated_sum, backend="eager", fullgraph=True)
    torch.testing.assert_close(compiled(*args), _oracle(*args))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("k,signed", [(3, False), (7, False), (9, False), (7, True)])
def test_fused_gradients(k, signed, monkeypatch):
    pytest.importorskip("triton")
    module = importlib.import_module(rotated_sum.__module__)
    monkeypatch.setattr(module, "MIN_ROTATED_EDGES", 0)
    _compare(_inputs(413, k, "cuda", torch.float32), fused=True, signed=signed)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_fallback(monkeypatch):
    module = importlib.import_module(rotated_sum.__module__)
    monkeypatch.setattr(module, "MIN_ROTATED_EDGES", 0)
    _compare(_inputs(53, 9, "cuda", torch.float64))
    _compare(_inputs(53, 7, "cuda", torch.float32, heads=3, dim=7))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_higher_derivative_with_unused_outputs():
    pytest.importorskip("triton")
    args = _inputs(791, 7, "cuda", torch.float32)
    w, x, a, _, _ = args

    def third(op):
        y = op(*args)
        dx = torch.autograd.grad(y.sum(), x, create_graph=True)[0]
        dw = torch.autograd.grad(dx.sum(), w, create_graph=True)[0]
        return torch.autograd.grad(dw.sum(), a)[0]

    torch.testing.assert_close(third(rotated_sum), third(_oracle))
