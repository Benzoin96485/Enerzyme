"""Optional frozen projection layouts must leave normal grouped dispatch and training alone."""

from copy import deepcopy
from unittest.mock import patch

import pytest
import torch
from e3nn import o3

from enerzyme.models._e3nn_codegen import traceable_e3nn_kernels
from enerzyme.models.mp.equivariant.e3nn.dispatch import install_generated_kernels
from enerzyme.models.mp.nn.md_kernels import (
    frozen_irrep_layouts,
    grouped_irrep_linears,
    md_inference_kernels,
    md_kernel_settings,
    stage_md_tables,
)


cuda = pytest.mark.skipif(not torch.cuda.is_available() or not torch.version.cuda, reason="CUDA")


def _linear(repeated):
    src = "5x0e+3x1o+4x2e"
    dst = "9x1o+3x2e+5x0e" + ("+4x1o+2x2e" if repeated else "")
    with traceable_e3nn_kernels():
        layer = o3.Linear(src, dst, biases=False)
    return install_generated_kernels(layer).eval().requires_grad_(False)


def _check(a, b):
    torch.testing.assert_close(a.double(), b.double(), atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("repeated", [False, True])
def test_irrep_layout_context_does_not_extend_cpu_grouping(repeated):
    layer = deepcopy(_linear(repeated))
    x = torch.randn(5, layer.irreps_in.dim)
    ref = layer(x)
    before = md_kernel_settings()
    with md_inference_kernels(), stage_md_tables(), grouped_irrep_linears() as grouped, frozen_irrep_layouts() as count:
        assert md_kernel_settings()["frozen_irrep_layouts"]
        _check(layer(x), ref)
        assert grouped == dict(attempts=int(repeated), executed=int(repeated))
        assert count["forward"] == 0
    assert before == md_kernel_settings()


def _eval(layer, x, g, v):
    x = x.detach().requires_grad_()
    g = g.detach().requires_grad_()
    y = layer(x)
    (dx,) = torch.autograd.grad(y, x, g, retain_graph=True)
    (high,) = torch.autograd.grad(y, x, g, create_graph=True)
    (cross,) = torch.autograd.grad(high, g, v)
    (u,) = torch.autograd.grad(y.square().sum(), x, create_graph=True)
    (hv,) = torch.autograd.grad(u, x, v)
    return y, dx, high, cross, hv


@cuda
@pytest.mark.parametrize("repeated", [False, True])
def test_irrep_layout_strides_and_higher_derivatives(repeated):
    pytest.importorskip("triton")
    torch.manual_seed(304)
    layer = _linear(repeated).cuda()
    x = torch.randn(7, 2 * layer.irreps_in.dim, device="cuda")[:, ::2]
    g = torch.randn(layer.irreps_out.dim, 7, device="cuda").T
    v = torch.randn_like(x)
    expected = _eval(layer, x, g, v)
    wide = _eval(deepcopy(layer).double(), x.double(), g.double(), v.double())
    with stage_md_tables(), md_inference_kernels(), frozen_irrep_layouts() as counts:
        actual = _eval(layer, x, g, v)
    assert counts["forward"] == 1 and counts["vjp"] == counts["higher"] == 2
    for a, b, c in zip(actual, expected, wide):
        _check(a, b)
        _check(a, c)


@cuda
def test_irrep_layout_hooks_shape_and_training():
    pytest.importorskip("triton")
    m = _linear(False).cuda()
    x = torch.randn(5, m.irreps_in.dim, device="cuda")
    ref = m(x)
    m.requires_grad_(True)
    (grad,) = torch.autograd.grad(m(x).sum(), m.weight)
    m.requires_grad_(False)
    with md_inference_kernels(), frozen_irrep_layouts() as counts:
        _check(m(x), ref)
        with stage_md_tables():
            m.train()
            _check(m(x), ref)
            m.eval().requires_grad_(True)
            _check(torch.autograd.grad(m(x).sum(), m.weight)[0], grad)
            m.requires_grad_(False)
            with m._compiled_main.register_forward_hook(lambda mod, args, y: y + 1):
                _check(m(x), ref + 1)
            _check(m(torch._neg_view(x)), -ref)
            with torch.autocast(device_type="cuda"):
                m(x)
            _check(m(x[:0]), ref[:0])
            _check(m(x[None]), ref[None])
            with pytest.raises((RuntimeError, torch.jit.Error)):
                m(x[:, :-1])
            with md_inference_kernels(False):
                _check(m(x), ref)
            with torch.inference_mode():
                _check(m(x), ref)
            assert counts["forward"] == 0
            _check(m(x), ref)
            assert counts["forward"] == 1


@cuda
def test_irrep_layout_versioning_and_reshaping():
    pytest.importorskip("triton")
    layer = _linear(True).cuda()
    other = _linear(True).cuda()
    x = torch.randn(7, layer.irreps_in.dim, device="cuda", requires_grad=True)
    a, b = layer(x), other(x)
    with md_inference_kernels(), stage_md_tables() as tables, frozen_irrep_layouts() as counts:
        _check(layer(x), a)
        _check(other(x), b)
        assert sum(k[0] == "multioutput" for k in tables) == 2
        assert sum(k[0] == "linear_layout" for k in tables) == 1
        _check(layer(x[1:]), a[1:])
        assert sum(k[0] == "linear_layout" for k in tables) == 2
        y = layer(x)
        layer.weight.mul_(2)
        _check(layer(x), 2 * a)
        assert counts["forward"] == 5
        with pytest.raises(RuntimeError, match="modified by an inplace operation"):
            torch.autograd.grad(y.sum(), x)


@cuda
def test_irrep_layout_known_launch_errors():
    pytest.importorskip("triton")
    from enerzyme.models.mp.equivariant.e3nn import _layout_cuda as op

    m = _linear(True).cuda()
    x = torch.randn(3, m.irreps_in.dim, device="cuda", requires_grad=True)
    ref = m(x)
    (dx,) = torch.autograd.grad(ref.sum(), x)
    with stage_md_tables(), md_inference_kernels():
        with frozen_irrep_layouts() as counts:
            y = m(x)
            with patch.object(op, "_permute", side_effect=FileNotFoundError("ptxas")):
                _check(torch.autograd.grad(y.sum(), x)[0], dx)
            assert counts["unavailable"]
        with frozen_irrep_layouts(), patch.object(op, "_permute", side_effect=RuntimeError("unexpected")):
            with pytest.raises(RuntimeError, match="unexpected"):
                m(x)
        with frozen_irrep_layouts(), patch.object(op, "_permute", side_effect=FileNotFoundError("ptxas")):
            _check(m(x), ref)


@cuda
def test_irrep_layout_stream_and_live_replay():
    pytest.importorskip("triton")
    layer = _linear(True).cuda()
    x = torch.randn(7, layer.irreps_in.dim, device="cuda", requires_grad=True)
    g = torch.randn(7, layer.irreps_out.dim, device="cuda")

    def step():
        y = layer(x)
        return y, torch.autograd.grad(y, x, g)[0]

    with stage_md_tables() as tables, md_inference_kernels(), frozen_irrep_layouts() as counts:
        step()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                step()
            assert sum(k[0] == "multioutput" for k in tables) == 2
            assert sum(k[0] == "linear_layout" for k in tables) == 2
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                y, dx = step()
            assert counts["captured"] == counts["captured_vjp"] == 1
            with torch.no_grad():
                x.normal_()
                g.normal_()
            graph.replay()
            with md_inference_kernels(False):
                ref, grad = step()
            _check(y, ref)
            _check(dx, grad)
        torch.cuda.current_stream().wait_stream(stream)


@cuda
def test_frozen_irrep_layouts_batched_vjp():
    pytest.importorskip("triton")
    f = _linear(True).cuda()
    x = torch.randn(3, f.irreps_in.dim, device="cuda", requires_grad=True)
    y = f(x)
    g = torch.randn(2, *y.shape, device="cuda")
    ref, = torch.autograd.grad(y, x, g, is_grads_batched=True)
    with md_inference_kernels(), stage_md_tables(), frozen_irrep_layouts() as count:
        actual, = torch.autograd.grad(f(x), x, g, is_grads_batched=True)
    _check(actual, ref)
    assert count["forward"] == 1 and count["vjp"] == 0
