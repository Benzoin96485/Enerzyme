"""SO(2) scalar branches, including mixed and higher derivatives."""

from importlib.util import find_spec

import pytest
import torch
from torch import nn

from enerzyme.models.mp.equivariant.s2.product import gate_merge
from enerzyme.models.mp.nn.activation import SmoothLeakyReLU
from enerzyme.models.mp.nn.md_kernels import md_inference_kernels
from enerzyme.models.mp.ops.head_score import activation_head_score

CUDA = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.cuda is None or find_spec("triton") is None,
    reason="Triton CUDA backend required",
)


def _score(x, weight, *, optimize=True):
    return activation_head_score(x, weight, SmoothLeakyReLU(0.17), optimize=optimize)


def _flat_score(x, weight, *, optimize=True):
    return activation_head_score(x.flatten(-2), weight, nn.SiLU(), optimize=optimize)


def tensors(op, device, dtype, edges=37, width=13):
    def rand(*shape):
        return torch.randn(*shape, dtype=dtype).to(device)

    x = rand(edges, 4, width)[:, :3]
    if op is gate_merge:
        y = rand(edges, 1, 4 * width)[:, :, width:]
    else:
        y = rand(3, width)
    return x.requires_grad_(), y.requires_grad_()


@pytest.mark.parametrize("op", [_score, _flat_score, gate_merge])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=CUDA)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_gradients(op, device, dtype):
    torch.manual_seed(29)
    x, w = tensors(op, device, dtype)
    a, b = torch.randn_like(x), torch.randn_like(w)
    expected = op(x, w, optimize=False)
    g = torch.randn_like(expected, requires_grad=True)

    def run(y, higher):
        dx, dw = torch.autograd.grad(y, (x, w), g, create_graph=True)
        second = torch.autograd.grad((dx, dw), (x, w, g), (a, b), create_graph=higher)
        if not higher:
            return y, dx, dw, *second
        return torch.autograd.grad(sum(p.square().mean() for p in second), (x, w, g))

    tol = 2e-5 if dtype == torch.float32 else 2e-12
    for higher in (False, True):
        actual = op(x, w)
        if x.is_cuda:
            assert type(actual.grad_fn).__name__ == ("_GateMergeBackward" if op is gate_merge else "_HeadScoreBackward")
        torch.testing.assert_close(run(actual, higher), run(op(x, w, optimize=False), higher), atol=tol, rtol=tol)


@CUDA
def test_double_score_keeps_both_activation_coefficients():
    # At zero, the gradient is alpha + (1 - alpha)/2 and the curvature
    # is (1 - alpha)/2. Neither coefficient is exactly representable in f32.
    x = torch.zeros((2, 1, 1), dtype=torch.double, device="cuda", requires_grad=True)
    weight = torch.ones((1, 1), dtype=x.dtype, device=x.device)
    y = activation_head_score(x, weight, SmoothLeakyReLU(0.2))
    assert type(y.grad_fn).__name__ == "_HeadScoreBackward"
    dx, = torch.autograd.grad(y.sum(), x, create_graph=True)
    d2x, = torch.autograd.grad(dx.sum(), x)
    torch.testing.assert_close(dx, torch.full_like(x, 0.6), atol=1e-15, rtol=0)
    torch.testing.assert_close(d2x, torch.full_like(x, 0.4), atol=1e-15, rtol=0)


@pytest.mark.parametrize("op", [_score, _flat_score, gate_merge])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=CUDA)])
def test_empty_frozen_and_compile(op, device):
    for edges in (0, 1, 241):
        x, w = tensors(op, device, torch.double, edges=edges, width=32)
        w.requires_grad_(False)

        def run(optimize):
            y = op(x, w, optimize=optimize)
            dx, = torch.autograd.grad(y.square().sum(), x, create_graph=True)
            return y, dx, *torch.autograd.grad(dx.sum(), x)

        torch.testing.assert_close(run(True), run(False))
    x, w = tensors(op, device, torch.float32)
    compiled = torch.compile(op, backend="eager", fullgraph=True)
    torch.testing.assert_close(compiled(x, w), op(x, w, optimize=False))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=CUDA)])
def test_module_callbacks_and_dropout(device):
    x, w = tensors(_score, device, torch.float32)
    x = x.flatten(-2)
    act = SmoothLeakyReLU()
    dropout = nn.Identity()
    shapes = []

    def hook(_, args, result):
        shapes.append(args[0].shape)
        return result + 1

    for module in (act, dropout):
        handle = module.register_forward_hook(hook)
        expected = activation_head_score(x, w, act, dropout=dropout, optimize=False)
        actual = activation_head_score(x, w, act, dropout=dropout)
        handle.remove()
        torch.testing.assert_close(actual, expected)
    assert shapes == [x.shape] * 4
    dropout = nn.Dropout(0.3)
    torch.manual_seed(133)
    expected = activation_head_score(x, w, act, dropout=dropout, optimize=False)
    torch.manual_seed(133)
    torch.testing.assert_close(activation_head_score(x, w, act, dropout=dropout), expected)


@CUDA
@pytest.mark.parametrize("op", [_score, gate_merge])
def test_fallback(op, monkeypatch):
    from enerzyme.models.mp.equivariant.s2 import _gate_merge_cuda
    from enerzyme.models.mp.ops import _head_score_cuda

    x, w = tensors(op, "cuda", torch.float32)
    for context in (md_inference_kernels(False), torch.autocast("cuda")):
        with context:
            actual = op(x, w)
            assert type(actual.grad_fn).__name__ not in ("_GateMergeBackward", "_HeadScoreBackward")
            torch.testing.assert_close(actual, op(x, w, optimize=False))
    backend = _gate_merge_cuda if op is gate_merge else _head_score_cuda
    output = op(x, w)
    monkeypatch.setattr(backend, "_launch", lambda *args: None)

    def diff(y):
        grad = torch.autograd.grad(y.square().sum(), (x, w), create_graph=True)
        return y, *grad, *torch.autograd.grad(sum(t.square().mean() for t in grad), (x, w))

    torch.testing.assert_close(diff(output), diff(op(x, w, optimize=False)), atol=2e-4, rtol=2e-5)
    torch.testing.assert_close(op(x, w), op(x, w, optimize=False))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=CUDA)])
@pytest.mark.parametrize("edges,mmax", [(0, 0), (5, 1), (61, 2)])
def test_grid_composition(device, edges, mmax):
    from torch.utils.checkpoint import checkpoint
    from enerzyme.models.mp.equivariant.s2.activation_v3 import get_activation

    torch.manual_seed(552)
    act = get_activation("sep-merge_gates2_swiglu", 2, mmax, [8, 8], use_m_primary=True).to(device)
    x = torch.randn(edges, act.so3_grid.n_coeff, 128, device=device, requires_grad=True)
    s = torch.randn(edges, 704, device=device)[:, 128:320].requires_grad_()

    def run(optimize):
        act.optimize_grid = optimize
        y = checkpoint(act, x, s, use_reentrant=False) if optimize else act(x, s)
        grad = torch.autograd.grad(y.square().sum(), (x, s), create_graph=True)
        mixed = torch.autograd.grad(sum(t.square().sum() for t in grad) / 100, (x, s))
        return y, *grad, *mixed

    torch.testing.assert_close(run(True), run(False), rtol=5e-5, atol=5e-5)
    for submodule in (act.scalar_act, act.gate_act, act.grid_drop):
        shapes = []

        def hook(_, args, result):
            shapes.append(result.shape)
            return result + 1

        handle = submodule.register_forward_hook(hook)
        act.optimize_grid = True
        actual = act(x, s)
        act.optimize_grid = False
        expected = act(x, s)
        handle.remove()
        assert len(shapes) == 2
        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-5)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=CUDA)])
def test_frozen_order_projection_preserves_input_hooks(device):
    from enerzyme.models.mp.equivariant.so2.ops import SO2MLinear
    from enerzyme.models.mp.equivariant.so2.utils import frozen_order_input

    layer = SO2MLinear(1, 64, 64, 2, 2).double().to(device)
    pair = torch.randn(513, 4, 128, device=device, dtype=torch.double)[:, 1:3].requires_grad_()
    assert frozen_order_input(layer.fc, pair) is pair
    layer.requires_grad_(False)
    assert frozen_order_input(layer.fc, pair).is_contiguous()

    def run(pack):
        layer.pack = pack
        y = layer(pair)
        return y, *torch.autograd.grad(y.square().sum(), pair)

    torch.testing.assert_close(run(False), run(True))
    seen = []
    layer.fc.register_forward_pre_hook(lambda _, args: seen.append(args[0].stride()))
    run(True)
    assert seen == [pair.stride()]


@CUDA
def test_frozen_double_merge_requires_compact_orders(monkeypatch):
    from enerzyme.models.mp.equivariant.s2 import activation_v3

    act = activation_v3.get_activation("sep-merge_gates2_swiglu", 2, 2, [8, 8], use_m_primary=True)
    act.double().cuda().eval()
    act.optimize_grid = True
    x = torch.randn(512, 9, 16, dtype=torch.double, device="cuda")
    s = torch.randn(512, 24, dtype=torch.double, device="cuda")
    calls = []

    def merge(coeff, scalars):
        calls.append(len(coeff))
        return gate_merge(coeff, scalars)

    monkeypatch.setattr(activation_v3, "gate_merge", merge)
    reference = act(x, s)
    act.packed_orders = True
    torch.testing.assert_close(act(x[:-1], s[:-1]), reference[:-1])
    assert not calls
    torch.testing.assert_close(act(x, s), reference)
    assert calls == [512]
