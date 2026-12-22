"""Explicit all-pair oracles for shared Coulomb and D3/D4 contractions."""

from unittest.mock import patch

import pytest
import torch

from enerzyme.models.layers import electrostatics
from enerzyme.models.layers.dispersion import grimme_d3, grimme_d4
from enerzyme.models.layers.molecular_blocks import intramolecular_pairs
from scripts.benchmarks.physics.bench_physical_layers import original_pairs, reference

DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA"))]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_grouped_pairs_in_original_order(device, dtype):
    for labels in ([], [1], [3] * 11, list(range(120)), [-2, 4, 6, -2, 6, 4, -2, 4] * 19):
        seg = torch.tensor(labels, dtype=dtype, device=device).repeat_interleave(2)[::2]
        expected = original_pairs(seg, seg)
        torch.testing.assert_close(intramolecular_pairs(seg), expected, atol=0, rtol=0)
    seg = torch.arange(2048, device=device, dtype=dtype) % 127
    expected = original_pairs(seg, seg)
    with patch.object(torch, "triu_indices", side_effect=AssertionError("materialized cross-molecule pairs")):
        actual = electrostatics.intramolecular_pair_indices(seg[:, None], seg)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def derivatives(fn, inputs):
    """Check nonuniform output cotangents and a VJP of the geometry gradient."""
    energy = fn()
    probe = torch.linspace(-0.75, 0.9, energy.numel(), dtype=energy.dtype, device=energy.device).view_as(energy)
    grad = torch.autograd.grad(energy, inputs, probe, create_graph=True)
    direction = torch.cos(torch.arange(grad[0].numel(), dtype=energy.dtype, device=energy.device))
    higher = torch.autograd.grad(grad[0], inputs, direction.view_as(grad[0]))
    return tuple(x.detach() for x in (energy, *grad, *higher))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("directed", [False, True])
def test_weighted_coulomb_force_and_charge_vjp(device, directed):
    torch.manual_seed(3)
    n = 550 if device == "cuda" else 80
    layer = electrostatics.WeightedCoulombEnergyLayer(
        layer_weights=[1, -2, 4],
        pairs="directed" if directed else "all_to_all",
        cutoff=5.0 if directed else None,
        reaction_field=directed,
    )
    pos = torch.randn(n, 3, device=device, dtype=torch.float64).requires_grad_()
    q = (torch.randn(n, 48 if device == "cuda" else 6, device=device, dtype=torch.float64) / 8).requires_grad_()
    labels = torch.arange(n, device=device) % (1 if device == "cuda" else 3)
    if directed:
        i, j = torch.where(labels[:, None] == labels)
        i, j = torch.cat([i, i[:8]]), torch.cat([j, j[:8]])
        # A directed list with repeated pairs, self images and a pair exactly at cutoff.
        offsets = torch.randn(i.numel(), 3, device=device, dtype=pos.dtype)
        offsets[0] = pos.new_tensor([5.0, 0.0, 0.0])

        def run():
            d = torch.linalg.vector_norm(pos[i] - pos[j] + offsets, dim=-1)
            return layer.get_E_coul_a(pos, q, labels, i, j, d)
    else:

        def run():
            return layer.get_E_coul_a(pos, q, labels)

    with reference(True):
        explicit = derivatives(run, (pos, q))
    with patch.object(electrostatics, "sparse_head_dot", wraps=electrostatics.sparse_head_dot) as dot:
        actual = derivatives(run, (pos, q))
        dot.assert_called_once()
    torch.testing.assert_close(actual, explicit, atol=2e-11, rtol=2e-10)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("kind", ["d3", "d4"])
def test_projected_dispersion_with_repeated_directed_edges(device, kind):
    torch.manual_seed(711)
    size = 260 if device == "cuda" else 72
    numbers = torch.tensor([6, 8, 1, 7], device=device).repeat(size // 4)
    # Arbitrary order, missing reverse edges, repeated edges and periodic self images.
    i, j = torch.randint(size, (2, size * size), device=device)
    r = 4.5 + torch.rand(i.numel(), device=device, dtype=torch.float64) * 2.5
    r[::size] = 1.55
    r.requires_grad_()
    if kind == "d3":
        module = grimme_d3
        layer = module.GrimmeD3EnergyLayer(learnable=False, cutoff_lr=6.0).double().to(device)
        inputs = (r,)

        def run():
            return layer.get_E_disp_a(numbers, r, i, j)
    else:
        module = grimme_d4
        layer = module.GrimmeD4EnergyLayer(cutoff=6.0).double().to(device).requires_grad_(True)
        q = (torch.randn(size, 2, device=device, dtype=r.dtype) / 10).requires_grad_()
        inputs = (r, q, *layer.parameters())

        def run():
            return layer.get_E_disp_a(numbers, q, r, i, j)

    with reference(True):
        explicit = derivatives(run, inputs)
    with patch.object(module, "pair_coefficients", wraps=module.pair_coefficients) as dot:
        actual = derivatives(run, inputs)
        assert dot.call_count == (1 if kind == "d3" else 2)
    torch.testing.assert_close(actual, explicit, rtol=1e-9, atol=1e-11)


@pytest.mark.parametrize("learnable", [False, True])
def test_independent_reference_centers_and_trainable_d3_use_pair_softmax(learnable):
    n = 70
    numbers = torch.tensor([6, 8] * (n // 2))
    i, j = torch.where(~torch.eye(n, dtype=torch.bool))
    d = torch.full_like(i, 4.0, dtype=torch.float64, requires_grad=True)
    layer = grimme_d3.GrimmeD3EnergyLayer(learnable=learnable).double()
    if not learnable:
        layer.d3_c6ab[6, 8, 0, 0, 1] += 0.03
    with patch.object(grimme_d3, "_getc6", wraps=grimme_d3._getc6) as explicit:
        energy = layer.get_E_disp_a(numbers, d, i, j)
        explicit.assert_called_once()
    if learnable:
        grad = torch.autograd.grad(energy.sum(), layer.d3_c6ab)[0]
        assert grad.isfinite().all() and grad.abs().sum() > 0


@pytest.mark.parametrize("flavor", ["PhysNet", "SpookyNet"])
@pytest.mark.parametrize("channels", [1, 3])
def test_cutoff_is_aligned_with_edges_for_vector_charges(flavor, channels):
    layer = electrostatics.ElectrostaticEnergyLayer(flavor=flavor, cutoff_sr=3.0, cutoff_lr=6.0)
    i, j = torch.where(~torch.eye(4, dtype=torch.bool))
    q = torch.linspace(-0.6, 0.9, 4 * channels, dtype=torch.float64).view(4, channels).requires_grad_()
    r = torch.tensor(
        [0.83, 1.48, 2.5, 3.5, 5.0, 5.9, 6.0, 6.01, 7.0, 9.0, 2.0, 5.4], dtype=q.dtype, requires_grad=True
    )

    def columns():
        return torch.stack([layer.get_E_ele_a(r, charge, i, j) for charge in q.unbind(1)], dim=1)

    expected = derivatives(columns, (r, q))
    actual = derivatives(lambda: layer.get_E_ele_a(r, q, i, j), (r, q))
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("device", DEVICES)
def test_so3lr_shift_and_tsqdo_cubic_with_endpoint_derivatives(device):
    from enerzyme.models.layers.dispersion.ts_qdo import TSQDODispersionEnergyLayer, _FINE_STRUCTURE

    r = torch.linspace(0.1, 9.0, 41, device=device, dtype=torch.float64, requires_grad=True)
    shift, slope = electrostatics.ElectrostaticEnergyLayer._erf_shifts(r, 2.3)
    reference_shift = torch.erf(r / 2.3) / r
    torch.testing.assert_close(shift, reference_shift)
    torch.testing.assert_close(slope, torch.autograd.grad(reference_shift.sum(), r)[0], atol=1e-12, rtol=1e-12)

    def original():
        x = _FINE_STRUCTURE ** (-4.0 / 21.0) * r ** (1.0 / 7.0)
        b0, b1, b2, b3 = [r.new_tensor(v) for v in (-0.00433008, 0.24428889, 0.04125273, -0.00078893)]
        sigma = b3 * x.pow(3) + b2 * x.square() + b1 * x + b0
        return 0.5 / sigma.square()

    actual = derivatives(lambda: TSQDODispersionEnergyLayer._gamma_cubic_fit(r), (r,))
    torch.testing.assert_close(actual, derivatives(original, (r,)), atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("device", DEVICES)
def test_trainable_d3_local_reductions_preserve_independent_centers(device):
    torch.manual_seed(14)
    n = 264
    z = torch.tensor([8, 6, 1], device=device).repeat(n // 3)
    i, j = torch.randint(n, (2, n * n), device=device)
    r = torch.rand(i.numel(), dtype=torch.float64, device=device) + 3.8
    r[::127] = 1.65
    r.requires_grad_()
    layer = grimme_d3.GrimmeD3EnergyLayer(learnable=True).double().to(device)
    with torch.no_grad():
        layer.d3_c6ab[6, 8, 0, 0, 1] += 0.07
        layer.d3_c6ab[8, 6, 1, 0, 2] += 0.09
    inputs = (r, *layer.parameters())

    def run():
        return layer.get_E_disp_a(z, r, i, j)

    with reference(True):
        expected = derivatives(run, inputs)
    with patch.object(grimme_d3, "_getc6", wraps=grimme_d3._getc6) as gather:
        actual = derivatives(run, inputs)
        rows = gather.call_args.kwargs["c6ab"]
        if device == "cuda":
            assert rows.shape[:2] == (n, 3)
        else:
            assert rows is layer.d3_c6ab
    torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-11)


def test_eager_kernel_policy_distinguishes_normal_calls_and_explicit_opt_out():
    from enerzyme.models.mp.nn.md_kernels import allow_eager_kernels, md_inference_kernels

    assert allow_eager_kernels()
    with md_inference_kernels(False):
        assert not allow_eager_kernels()
        with md_inference_kernels(True):
            assert allow_eager_kernels()
        assert not allow_eager_kernels()
    assert allow_eager_kernels()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
def test_calculator_opt_out_for_shared_physical_kernels(monkeypatch):
    from enerzyme.models.layers import _zbl
    from enerzyme.models.mp.basis import radial
    from enerzyme.models.mp.nn.md_kernels import md_inference_kernels
    from enerzyme.models.mp.ops import attention

    def forbidden():
        raise AssertionError("unexpected CUDA backend dispatch")

    monkeypatch.setattr(radial, "_gaussian_backend", forbidden)
    monkeypatch.setattr(attention, "_cuda_backend", forbidden)
    monkeypatch.setattr(attention, "MIN_COO_BYTES", 0)
    monkeypatch.setattr(_zbl, "_cuda_backend", forbidden)
    d = torch.linspace(0.4, 5.0, 2048, device="cuda", requires_grad=True)
    i = torch.arange(len(d), device=d.device) % 6
    j = (i + 1) % 6
    z = torch.arange(1, 7, device=d.device)
    q = d.new_ones((6, 8))
    b = d.new_ones(4)
    with md_inference_kernels(False):
        g = radial.gaussian_expansion(d, d.new_ones(32), -d.new_ones(1), use_fused_rbf=True)
        e = electrostatics._charge_pair_energy(d, q, q[0], i, j)
        y = _zbl.zbl_sum(z, d, i, j, 0.2, 1.0, b, b, 1.0, cutoff=d.new_ones(len(d)))
        assert torch.autograd.grad(g.sum() + e.sum() + y.sum(), d)[0].isfinite().all()
