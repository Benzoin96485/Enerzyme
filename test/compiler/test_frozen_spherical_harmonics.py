"""Real solid harmonics on normalized three-vectors, with native e3nn controls."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from e3nn import o3

from enerzyme.models.mp.basis.angular import spherical_harmonics
from enerzyme.models.mp.equivariant.e3nn.dispatch import _dispatch_spherical_harmonics
from enerzyme.models.mp.message.irreps import IrrepsEmbed
from enerzyme.models.mp.nn.md_kernels import (
    frozen_spherical_harmonics,
    md_inference_kernels,
    md_kernel_settings,
    stage_md_tables,
)

cuda = pytest.mark.skipif(not torch.cuda.is_available() or not torch.version.cuda, reason="CUDA")


def _sh(x, degrees=4, norm="component", normalize=True):
    return spherical_harmonics(x, degrees, layout="e3nn", normalization=norm, normalize_input=normalize)


def _check(actual, expected):
    torch.testing.assert_close(actual.double(), expected.double(), atol=1e-4, rtol=1e-4, equal_nan=True)


def test_frozen_sh_context_and_cpu_stay_native():
    x = torch.randn(6, 3)
    ref = _sh(x)
    before = md_kernel_settings()
    with md_inference_kernels(), stage_md_tables(), frozen_spherical_harmonics() as count:
        assert md_kernel_settings()["frozen_spherical_harmonics"]
        torch.testing.assert_close(_sh(x), ref, atol=0, rtol=0)
        assert count["forward"] == 0
    assert md_kernel_settings() == before


def _derivatives(x, g, probe, degree, norm):
    x = x.detach().requires_grad_()
    g = g.detach().requires_grad_()
    y = _sh(x, degree, norm)
    dx, = torch.autograd.grad(y, x, g, retain_graph=True)
    dxg, = torch.autograd.grad(y, x, g, create_graph=True)
    hv, mixed = torch.autograd.grad(dxg, (x, g), probe)
    return y, dx, dxg, hv, mixed


@cuda
@pytest.mark.parametrize("degree,norm", [
    (2, "component"), (3, "integral"), (4, "component"), ((4, 0, 2, 2, 1), "norm"),
])
def test_frozen_sh_against_double_and_native_derivatives(degree, norm):
    pytest.importorskip("triton")
    gen = torch.Generator().manual_seed(5)
    x = torch.randn(13, 5, generator=gen).cuda()[:, 1:4]
    n = _sh(x, degree, norm).shape[-1]
    g = torch.randn(n, len(x), generator=gen).cuda().T
    p = torch.randn(x.shape, generator=gen).cuda()
    native = _derivatives(x, g, p, degree, norm)
    wide = _derivatives(x.double(), g.double(), p.double(), degree, norm)
    with md_inference_kernels(), stage_md_tables(), frozen_spherical_harmonics() as counts:
        result = _derivatives(x, g, p, degree, norm)
        assert counts["forward"] == counts["vjp"] == counts["higher"] == 1
    for t, a, b in zip(result, native, wide):
        _check(t, a)
        _check(t, b)


@cuda
def test_frozen_sh_axes_empty_and_unsupported():
    pytest.importorskip("triton")
    x = torch.cat((torch.eye(3), torch.zeros(1, 3), torch.eye(3))).cuda()
    x[4, 0], x[5, 1], x[6, 2] = float("nan"), float("inf"), -float("inf")
    x.requires_grad_()
    expected = _sh(x)
    ref, = torch.autograd.grad(expected.sum(), x)
    with md_inference_kernels(), frozen_spherical_harmonics() as count:
        _sh(x)
        with stage_md_tables():
            _sh(x, 1)
            _sh(x, 5)
            _sh(x[:0])
            _sh(x, normalize=False)
            _sh(x.double())
            _sh(x.unsqueeze(0))
            with md_inference_kernels(False):
                _sh(x)
            with torch.autocast(device_type="cuda"):
                _sh(x)
            assert count["forward"] == 0
            actual = _sh(x)
            _check(actual, expected)
            _check(torch.autograd.grad(actual.sum(), x)[0], ref)
        assert count["forward"] == count["vjp"] == 1


@cuda
def test_frozen_sh_exact_provider_guard_and_hooks():
    pytest.importorskip("triton")
    sh = o3.SphericalHarmonics(list(range(5)), normalize=True, normalization="component")
    sh.sph_func = _dispatch_spherical_harmonics
    embed = IrrepsEmbed(4, 3, sh).cuda().eval()
    x = torch.randn(7, 3, device="cuda")
    idx = torch.zeros(7, dtype=torch.long, device="cuda")
    graph = SimpleNamespace(vec=x, num_edges=7, receiver=idx, sender=idx, rbf=x)

    def run():
        return embed({"atom_embedding": x.new_zeros(1, 4)}, graph).edge

    ref = run()
    with md_inference_kernels(), stage_md_tables(), frozen_spherical_harmonics() as count:
        with sh.register_forward_hook(lambda mod, inputs, output: output * 2):
            _check(run(), ref * 2)
        with patch.object(sh, "sph_func", lambda *args: ref * 3):
            _check(run(), ref * 3)
        with patch.object(sh, "normalize", False):
            _check(run(), sh(x))
        embed.train()
        _check(run(), ref)
        embed.eval()
        assert count["forward"] == 0
        _check(run(), ref)
        assert count["forward"] == 1


@cuda
def test_frozen_sh_toolchain_fallback_preserves_inputs():
    pytest.importorskip("triton")
    from enerzyme.models.mp.basis import _solid_cuda as op

    x = torch.randn(11, 3, device="cuda", requires_grad=True)
    expected = _sh(x)
    dx, = torch.autograd.grad(expected.sum(), x)
    with md_inference_kernels(), stage_md_tables():
        with frozen_spherical_harmonics() as count:
            y = _sh(x)
            with patch.object(op, "_launch", side_effect=FileNotFoundError("ptxas")):
                _check(torch.autograd.grad(y.sum(), x)[0], dx)
            assert count["unavailable"]
        with frozen_spherical_harmonics(), patch.object(op, "_launch", side_effect=FileNotFoundError("ptxas")):
            _check(_sh(x), expected)
        with frozen_spherical_harmonics(), patch.object(op, "_launch", side_effect=RuntimeError("unexpected")):
            with pytest.raises(RuntimeError, match="unexpected"):
                _sh(x)


@cuda
def test_frozen_sh_graph_replay_captures_both_passes():
    pytest.importorskip("triton")
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream), md_inference_kernels(), stage_md_tables(), frozen_spherical_harmonics() as count:
        x = torch.randn(73, 3, device="cuda", requires_grad=True)
        g = torch.randn(73, 25, device="cuda")

        def step():
            y = _sh(x)
            return y, torch.autograd.grad(y, x, g)[0]

        for _ in range(3):
            step()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            y, dx = step()
        assert count["captured"] == count["captured_vjp"] == 1
        with torch.no_grad():
            x.normal_()
        graph.replay()
        with md_inference_kernels(False):
            ref, grad = step()
        _check(y, ref)
        _check(dx, grad)


@cuda
def test_frozen_spherical_harmonics_batched_vjp():
    pytest.importorskip("triton")
    f = _sh
    x = torch.randn(3, 3, device="cuda", requires_grad=True)
    y = f(x)
    g = torch.randn(2, *y.shape, device="cuda")
    ref, = torch.autograd.grad(y, x, g, is_grads_batched=True)
    baseline = f(torch.zeros_like(x))
    with md_inference_kernels(), stage_md_tables(), frozen_spherical_harmonics() as count:
        _check(f(torch._efficientzerotensor(*x.shape, device=x.device, dtype=x.dtype)), baseline)
        out = f(x)
        zero = torch._efficientzerotensor(*out.shape, device=out.device, dtype=out.dtype)
        dx, = torch.autograd.grad(out, x, zero, retain_graph=True)
        _check(dx, torch.zeros_like(x))
        actual, = torch.autograd.grad(out, x, g, is_grads_batched=True)
    _check(actual, ref)
    assert count["forward"] == 1 and count["vjp"] == 0
