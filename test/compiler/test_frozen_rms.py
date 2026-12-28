"""Frozen flat-irrep RMS. The native FP64 path is independent of the CUDA candidate."""

from copy import deepcopy
from unittest.mock import patch

import pytest
import torch

from enerzyme.models.mp.equivariant.e3nn.rms_norm import (
    EqnormRMSNorm, EquivariantRMSNormSH, RMSLayerNorm,
)
from enerzyme.models.mp.nn.md_kernels import (
    frozen_irrep_rms, md_inference_kernels, md_kernel_settings, stage_md_tables,
)

cuda = pytest.mark.skipif(not torch.cuda.is_available() or not torch.version.cuda, reason="CUDA")


def _derivatives(m, x, g, p):
    x = x.detach().requires_grad_()
    g = g.detach().requires_grad_()
    y = m(x)
    dx, = torch.autograd.grad(y, x, g, retain_graph=True)
    dg, = torch.autograd.grad(y, x, g, create_graph=True)
    h, mixed = torch.autograd.grad(dg, (x, g), p)
    return y, dx, dg, h, mixed


def _check(actual, expected):
    torch.testing.assert_close(actual.double(), expected.double(), atol=1e-4, rtol=1e-4)


@cuda
def test_frozen_rms_batched_vjp():
    pytest.importorskip("triton")
    f = EquivariantRMSNormSH("4x0e").cuda().eval().requires_grad_(False)
    x = torch.randn(3, 4, device="cuda", requires_grad=True)
    y = f(x)
    g = torch.randn(2, *y.shape, device="cuda")
    ref, = torch.autograd.grad(y, x, g, is_grads_batched=True)
    baseline = f(torch.zeros_like(x))
    with md_inference_kernels(), stage_md_tables(), frozen_irrep_rms() as count:
        _check(f(torch._efficientzerotensor(*x.shape, device=x.device, dtype=x.dtype)), baseline)
        out = f(x)
        zero = torch._efficientzerotensor(*out.shape, device=out.device, dtype=out.dtype)
        dx, = torch.autograd.grad(out, x, zero, retain_graph=True)
        _check(dx, torch.zeros_like(x))
        actual, = torch.autograd.grad(out, x, g, is_grads_batched=True)
        f.balance_weight = torch._efficientzerotensor(*f.balance_weight.shape, device=x.device, dtype=x.dtype)
        _check(f(torch.zeros_like(x)), baseline)
    _check(actual, ref)
    assert count["forward"] == 1 and count["vjp"] == 0


def test_frozen_rms_context_is_local_and_cpu_stays_native():
    m = EquivariantRMSNormSH("8x0e").eval().requires_grad_(False)
    x = torch.randn(2, 8)
    ref = m(x)
    before = md_kernel_settings()
    with stage_md_tables(), frozen_irrep_rms() as count:
        assert md_kernel_settings() != before
        with md_inference_kernels():
            torch.testing.assert_close(m(x), ref, atol=0, rtol=0)
        assert count["forward"] == 0
    assert md_kernel_settings() == before


@cuda
@pytest.mark.parametrize("cls,layout,center", [
    (EquivariantRMSNormSH, "128x0e", True),
    (EquivariantRMSNormSH, "128x0e+128x1o+128x2e+128x3o+128x4e", True),
    (RMSLayerNorm, "16x0e+4x1o+4x2e", False),
    (EqnormRMSNorm, "7x0e+4x1o+3x2e", False),
])
def test_frozen_rms_against_double_including_hessian(cls, layout, center):
    pytest.importorskip("triton")
    gen = torch.Generator().manual_seed(137)
    m = cls(layout, centering=center).eval().requires_grad_(False)
    for w in m.parameters():
        w.normal_(generator=gen)
    m.cuda()
    d = m.feature_width
    x = torch.randn(5, d + 2, generator=gen).cuda()[:, 1:-1]
    g = torch.randn(d, 5, generator=gen).cuda().T
    p = torch.randn(5, d, generator=gen).cuda()
    if layout == "128x0e":
        x.mul_(1e-5).add_(64)  # A single rounded mean loses the residual.
    ref = _derivatives(deepcopy(m).double(), x.double(), g.double(), p.double())
    with md_inference_kernels(), stage_md_tables(), frozen_irrep_rms() as count:
        out = _derivatives(m, x, g, p)
    assert count["forward"] == count["vjp"] == count["higher"] == 1
    for a, b in zip(out, ref):
        _check(a, b)


@cuda
@pytest.mark.parametrize("cls", [RMSLayerNorm, EqnormRMSNorm])
def test_nearly_radial_pullback_keeps_the_small_residual(cls):
    pytest.importorskip("triton")
    m = cls("7x0e+4x1o+3x2e", centering=False).cuda().eval().requires_grad_(False)
    z = torch.randn(12, m.feature_width, generator=torch.Generator().manual_seed(888)).cuda()
    b = (m.component_divisors.reciprocal() if cls is RMSLayerNorm
         else m.balance_weight.flatten()[m.balance_index])
    radial = z * b
    g = (radial / radial.square().mean().sqrt()).repeat(4, 1)
    x = torch.cat([z * v for v in (1.e-3, 1.e-4, 1.e-5, 1.e-6)]).requires_grad_()
    w = x.detach().double().requires_grad_()
    ref, = torch.autograd.grad(deepcopy(m).double()(w), w, g.double())
    with md_inference_kernels(), stage_md_tables(), frozen_irrep_rms() as count:
        dx, = torch.autograd.grad(m(x), x, g)
    assert count["vjp"] == 1
    _check(dx, ref)


@cuda
def test_frozen_rms_training_and_hooks_preserve_observations():
    pytest.importorskip("triton")
    m = EquivariantRMSNormSH("8x0e+8x1o").cuda().eval()
    x = torch.randn(3, 32, device="cuda", requires_grad=True)
    g = torch.randn_like(x)

    def mixed():
        dx, = torch.autograd.grad(m(x), x, g, create_graph=True)
        return torch.autograd.grad(dx, m.affine_weight, g)[0]

    ref = mixed()
    with md_inference_kernels(), stage_md_tables(), frozen_irrep_rms() as count:
        torch.testing.assert_close(mixed(), ref)
        m.requires_grad_(False).train()
        y = m(x)
        dx, = torch.autograd.grad(y, x, g)
        m.eval()
        with m.register_forward_hook(lambda mod, args, out: out * 2):
            torch.testing.assert_close(m(x), 2 * y)
        with m.register_full_backward_hook(lambda mod, gin, gout: (gin[0] * 0.5,)):
            torch.testing.assert_close(torch.autograd.grad(m(x), x, g)[0], dx * 0.5)
        with torch.autocast(device_type="cuda"):
            m(x)
        with torch.inference_mode():
            m(x)
        m(x[:0])
        m(x.T.contiguous().T)
        with md_inference_kernels(False):
            m(x)
        assert count["forward"] == 0
        _check(torch.autograd.grad(m(x), x, g)[0], dx)
        assert count["forward"] == count["vjp"] == 1


@cuda
def test_frozen_rms_tables_follow_versions_and_tied_slots():
    pytest.importorskip("triton")
    m = RMSLayerNorm("4x0e+4x1o+4x2e", centering=False).cuda().eval().requires_grad_(False)
    x = torch.randn(3, 36, device="cuda")
    a, b = m.affine_weight[:2]
    b.fill_(2)
    m.affine_weight[2] = a
    with md_inference_kernels(), stage_md_tables(), frozen_irrep_rms() as count:
        m(x)
        # The deduplicated sequence [a, b] stays the same.
        m.affine_weight[1], m.affine_weight[2] = a, b
        after_reorder = m(x)
        with md_inference_kernels(False):
            _check(after_reorder, m(x))
        b.add_(1)
        after_mutation = m(x)
    _check(after_mutation, m(x))
    assert count["forward"] == 3


@cuda
def test_frozen_rms_irregular_scalar_metadata_stays_native():
    pytest.importorskip("triton")
    m = RMSLayerNorm("8x0e+8x1o").cuda().eval().requires_grad_(False)
    m.affine_bias[0].fill_(1.5)
    m.centering = False  # The bias still applies.
    x = torch.randn(3, 32, device="cuda")
    ref = m(x)
    n = EquivariantRMSNormSH("8x0e+8x1o").cuda().eval().requires_grad_(False)
    with md_inference_kernels(), stage_md_tables(), frozen_irrep_rms() as count:
        torch.testing.assert_close(m(x), ref)
        n.scalar_index.copy_(n.scalar_index.flip(0))
        n(x)
        n.scalar_index = n.scalar_index.float()
        with pytest.raises(RuntimeError):
            n(x)
        assert count["forward"] == 0


@cuda
def test_frozen_rms_retries_only_before_capture():
    pytest.importorskip("triton")
    from enerzyme.models.mp.equivariant.e3nn import _frozen_rms as op

    m = EquivariantRMSNormSH("8x0e+8x1o").cuda().eval().requires_grad_(False)
    x = torch.randn(3, 32, device="cuda", requires_grad=True)
    g = torch.randn_like(x)
    ref = m(x)
    dx, = torch.autograd.grad(ref, x, g)
    with md_inference_kernels(), stage_md_tables():
        with frozen_irrep_rms():
            y = m(x)
            with patch.object(op, "_run", side_effect=FileNotFoundError("ptxas")):
                _check(torch.autograd.grad(y, x, g)[0], dx)
        with frozen_irrep_rms(), patch.object(op, "_run", side_effect=FileNotFoundError("ptxas")):
            _check(m(x), ref)
        with frozen_irrep_rms(), patch.object(op, "_run", side_effect=FileNotFoundError("ptxas")):
            with patch.object(op, "_scope", return_value=(op._scope(x)[0], True)):
                with pytest.raises(FileNotFoundError):
                    m(x)
        with frozen_irrep_rms(), patch.object(op, "_run", side_effect=RuntimeError("unexpected")):
            with pytest.raises(RuntimeError, match="unexpected"):
                m(x)


@cuda
@pytest.mark.parametrize("center,minimum", [(True, 1e-5), (False, 1e-12)])
def test_frozen_rms_respects_epsilon_floor_after_warmup(center, minimum):
    pytest.importorskip("triton")
    m = EqnormRMSNorm("7x0e+4x1o+3x2e", centering=center, eps=minimum).cuda().eval().requires_grad_(False)
    x = torch.randn(3, m.feature_width, device="cuda")
    with md_inference_kernels(), stage_md_tables(), frozen_irrep_rms() as count:
        m(x)
        assert count["forward"] == 1
        m.eps = minimum / 2
        actual = m(x)
        assert count["forward"] == 1
    torch.testing.assert_close(actual, m(x))


@cuda
def test_frozen_rms_live_scalar_prefix_after_warmup():
    pytest.importorskip("triton")
    m = EqnormRMSNorm("1x0e+1x1o", eps=1e-5).cuda().eval().requires_grad_(False)
    x = torch.arange(1, 5, device="cuda", dtype=torch.float32).view(1, 4)
    with md_inference_kernels(), stage_md_tables(), frozen_irrep_rms() as count:
        m(x)
        m.lmax = 0  # The native scalar-only branch broadcasts a centered zero.
        torch.testing.assert_close(m(x), torch.zeros_like(x))
        m.lmax = 1
        m.slices = (1, 1, 4)
        with pytest.raises(RuntimeError):
            m(x)
        assert count["forward"] == 1


@cuda
def test_frozen_rms_mutable_scalar_slices():
    pytest.importorskip("triton")
    m = RMSLayerNorm("2x0e+1x1o", eps=1e-5).cuda().eval().requires_grad_(False)
    m.scalar_slices = list(m.scalar_slices)
    x = torch.arange(1, 6, device="cuda", dtype=torch.float32).view(1, 5)
    with md_inference_kernels(), stage_md_tables(), frozen_irrep_rms() as count:
        m(x)
        m.scalar_slices[0] = slice(1, 3)
        got = m(x)
    torch.testing.assert_close(got, m(x))
    assert count["forward"] == 0
