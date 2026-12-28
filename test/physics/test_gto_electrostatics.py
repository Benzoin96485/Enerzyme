"""Real-space Gaussian multipoles: pair kernel, self energy, and l = 1 features."""

from __future__ import annotations

import math

import pytest
import torch

from enerzyme.models.layers.gto_electrostatics import (
    FIELD_CONSTANT,
    GaussianMultipoleEnergy,
    GaussianPotentialFeatures,
    coulomb_prefactor,
)


@pytest.mark.parametrize("images", [1, 4])
def test_projection_checks_site_and_atom_counts_before_gather(images):
    from enerzyme.models.layers.gto_md import GaussianSiteProjection

    x = torch.zeros(64 * images, 3, dtype=torch.double)
    q = x[:, :1]
    ids = torch.zeros(64, dtype=torch.long)
    widths = x.new_tensor([1.5])
    for p, c, b in ((x[:, :2], q, ids), (x, q, ids[:-1]), (x, q[:-1], ids)):
        with pytest.raises(ValueError, match="one batch index per atom"):
            GaussianSiteProjection.apply(p, c, b, widths, images)


@pytest.mark.skipif(not torch.cuda.is_available() or torch.version.cuda is None, reason="requires CUDA")
@pytest.mark.parametrize("channels,widths", [(1, 1), (2, 2)])
def test_projection_accumulates_column_groups_with_single_tail(monkeypatch, channels, widths):
    pytest.importorskip("triton")
    from enerzyme.models.layers import gto_md_triton as kernels
    from enerzyme.models.layers.gto_md import _torch_projection

    # 260 sites give three tiles. Split them into a pair and one final tile.
    n = 260
    gen = torch.Generator().manual_seed(63)

    def sample(*shape):
        return torch.randn(*shape, dtype=torch.double, generator=gen).cuda()

    p, q, w = sample(n, 3), sample(n, channels), sample(widths).abs() + .5
    batch = torch.arange(n // 4, device=p.device) % 2
    for grad in (None, sample(n, widths, channels)):
        features = channels if grad is None else channels + 3
        monkeypatch.setattr(kernels, "_PARTIAL_BYTES", 2 * 8 * n * widths * features)
        actual = kernels.fused_projection(p, q, batch, w, 4, grad)
        reference = _torch_projection(p, q, batch, w, 4, grad)
        torch.testing.assert_close(actual, reference, atol=2e-11, rtol=2e-11)


@pytest.mark.skipif(not torch.cuda.is_available() or torch.version.cuda is None, reason="requires CUDA")
def test_gaussian_site_projection_retains_double_constants():
    pytest.importorskip("triton")
    from enerzyme.models.layers.gto_md import _torch_projection
    from enerzyme.models.layers.gto_md_triton import fused_projection

    # The near pair probes the denominator. At ordinary separations the
    # position pullback is sensitive to the Gaussian derivative coefficient.
    p = torch.tensor([[0., 0., 0.], [1.e-6, 0., 0.], [0., .8, .7]], device="cuda", dtype=torch.double)
    q = p.new_tensor([[.4], [.7], [-.3]])
    w = p.new_tensor([.6, 1.1])
    batch = torch.zeros(3, dtype=torch.long, device=p.device)
    for grad in (None, torch.arange(6, device=p.device, dtype=p.dtype).reshape(3, 2, 1)):
        reference = _torch_projection(p, q, batch, w, 1, grad)
        fused = fused_projection(p, q, batch, w, 1, grad)
        assert fused is not None
        torch.testing.assert_close(fused, reference, rtol=3.e-12, atol=3.e-12)


def _pair_energy(q1: float, q2: float, distance: float, sigma: float) -> float:
    kernel = math.erf(distance / (2.0 * sigma)) / distance
    return coulomb_prefactor() * q1 * q2 * kernel


def test_pair_energy_matches_erf_kernel_and_limits():
    sigma = 1.5
    energy = GaussianMultipoleEnergy(max_l=0, sigma=sigma, include_self=False).double()
    charges = torch.tensor([[1.0], [0.5]], dtype=torch.float64)
    positions = torch.tensor([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=torch.float64)
    batch = torch.zeros(2, dtype=torch.long)
    total = energy.atomic_energy(charges, positions, batch).sum()
    assert torch.allclose(
        total, torch.tensor(_pair_energy(1.0, 0.5, 2.0, sigma), dtype=torch.float64), atol=1e-8
    )
    assert abs(coulomb_prefactor() - FIELD_CONSTANT / (4.0 * math.pi)) < 1e-12

    far = positions.clone()
    far[1, 0] = 40.0
    far_total = energy.atomic_energy(charges, far, batch).sum()
    coulomb = coulomb_prefactor() * 1.0 * 0.5 / 40.0
    assert torch.allclose(far_total, torch.tensor(coulomb, dtype=torch.float64), rtol=1e-6, atol=1e-8)

    shifted = positions + torch.tensor([3.0, -1.0, 0.5], dtype=torch.float64)
    assert torch.allclose(
        energy.atomic_energy(charges, shifted, batch).sum(), total, atol=1e-8
    )
    rotation, _ = torch.linalg.qr(torch.tensor(
        [[0.2, 0.9, -0.3], [0.7, -0.1, 0.4], [0.1, 0.2, 0.8]], dtype=torch.float64
    ))
    if torch.det(rotation) < 0:
        rotation = rotation.clone()
        rotation[:, 0] *= -1
    assert torch.allclose(
        energy.atomic_energy(charges, positions @ rotation, batch).sum(), total, atol=1e-8
    )


def test_separated_graphs_and_self_energy():
    energy = GaussianMultipoleEnergy(max_l=0, sigma=1.5, include_self=True).double()
    charges = torch.tensor([[1.0], [-0.5]], dtype=torch.float64)
    positions = torch.tensor([[0.0, 0.0, 0.0], [4.0, 0.0, 0.0]], dtype=torch.float64)
    separate = torch.tensor([0, 1], dtype=torch.long)
    alone = energy.atomic_energy(charges[:1], positions[:1], torch.zeros(1, dtype=torch.long))
    both = energy.atomic_energy(charges, positions, separate)
    assert torch.allclose(both[0], alone[0], atol=1e-8)
    assert torch.isfinite(both).all()
    assert both[0] > 0
    no_self = GaussianMultipoleEnergy(max_l=0, sigma=1.5, include_self=False).double()
    assert torch.allclose(
        no_self.atomic_energy(charges[:1], positions[:1], torch.zeros(1, dtype=torch.long)),
        torch.zeros(1, dtype=torch.float64),
    )


def test_dipole_pair_forces_match_finite_difference():
    energy = GaussianMultipoleEnergy(
        max_l=1, sigma=1.2, include_self=True, energy_scale=1.0
    ).double()
    multipoles = torch.tensor(
        [[0.4, 0.1, -0.2, 0.05], [-0.3, 0.0, 0.15, -0.1]],
        dtype=torch.float64,
    )
    positions = torch.tensor(
        [[0.0, 0.0, 0.0], [1.7, -0.4, 0.3]], dtype=torch.float64, requires_grad=True
    )
    batch = torch.zeros(2, dtype=torch.long)
    total = energy.atomic_energy(multipoles, positions, batch).sum()
    analytical = torch.autograd.grad(total, positions)[0]
    step = 1e-5
    numerical = torch.zeros_like(positions)
    for atom in range(2):
        for coord in range(3):
            plus = positions.detach().clone()
            minus = positions.detach().clone()
            plus[atom, coord] += step
            minus[atom, coord] -= step
            e_plus = energy.atomic_energy(multipoles, plus, batch).sum()
            e_minus = energy.atomic_energy(multipoles, minus, batch).sum()
            numerical[atom, coord] = (e_plus - e_minus) / (2 * step)
    assert torch.allclose(analytical, numerical, rtol=1e-5, atol=1e-6)


def test_dipole_rotation_error_shrinks_with_offset():
    """The l = 1 stencil is a laboratory-frame finite difference.

    Rotating the dipole in e3nn order (q, y, z, x) and shrinking the offset
    drives the pair energy back to the rotated geometry.
    """
    multipoles = torch.tensor(
        [[0.2, 0.1, -0.05, 0.08], [-0.2, -0.04, 0.03, 0.01]],
        dtype=torch.float64,
    )
    positions = torch.tensor([[0.0, 0.0, 0.0], [1.6, 0.3, -0.2]], dtype=torch.float64)
    batch = torch.zeros(2, dtype=torch.long)
    generator = torch.Generator().manual_seed(0)
    rotation, _ = torch.linalg.qr(torch.randn(3, 3, generator=generator, dtype=torch.float64))
    if torch.det(rotation) < 0:
        rotation = rotation.clone()
        rotation[:, 0] *= -1
    cartesian = multipoles[:, 1:4][:, [2, 0, 1]] @ rotation
    rotated_multipoles = torch.cat(
        [multipoles[:, :1], cartesian[:, [1, 2, 0]]], dim=-1
    )
    rotated_positions = positions @ rotation
    errors = []
    for offset in (0.2, 0.02, 0.002):
        energy = GaussianMultipoleEnergy(
            max_l=1, sigma=1.5, include_self=True, offset=offset
        ).double()
        reference = energy.atomic_energy(multipoles, positions, batch).sum()
        turned = energy.atomic_energy(rotated_multipoles, rotated_positions, batch).sum()
        errors.append(float((reference - turned).abs()))
    assert errors[0] > errors[1] > errors[2]
    assert errors[2] < 1.0e-4


def test_repulsion_pushes_positive_charges_apart():
    energy = GaussianMultipoleEnergy(max_l=0, sigma=1.5, include_self=False).double()
    positions = torch.tensor(
        [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=torch.float64, requires_grad=True
    )
    total = energy.atomic_energy(
        torch.ones(2, 1, dtype=torch.float64), positions, torch.zeros(2, dtype=torch.long)
    ).sum()
    force = -torch.autograd.grad(total, positions)[0]
    assert force[0, 0] < 0
    assert force[1, 0] > 0
    assert torch.allclose(force[0, 1:], torch.zeros(2, dtype=torch.float64), atol=1e-8)


def test_potential_feature_shape_axis_and_empty_pair():
    features = GaussianPotentialFeatures(
        density_max_l=1,
        density_sigma=1.5,
        projection_max_l=1,
        projection_sigmas=(1.5, 2.0),
        include_self=False,
    ).double()
    lone = features(
        torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float64),
        torch.zeros(1, 3, dtype=torch.float64),
        torch.zeros(1, dtype=torch.long),
    )
    assert lone.shape == (1, 8)
    assert torch.allclose(lone, torch.zeros_like(lone), atol=1e-8)

    positions = torch.tensor([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=torch.float64)
    multipoles = torch.tensor(
        [[0.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]], dtype=torch.float64
    )
    projected = features(multipoles, positions, torch.zeros(2, dtype=torch.long))
    assert projected.shape == (2, 8)
    at_origin = projected[0]
    # Layout is n x 0e + n x 1o: [σ0, σ1, y0, z0, x0, y1, z1, x1].
    # A finite offset makes the perpendicular channels small but not zero.
    assert at_origin[0] > 0
    assert at_origin[1] > 0
    assert torch.allclose(at_origin[2], at_origin[3], atol=1e-8)
    assert torch.allclose(at_origin[5], at_origin[6], atol=1e-8)
    assert at_origin[4] > at_origin[2].abs() * 5
    assert at_origin[7] > at_origin[5].abs() * 5
    try:
        GaussianPotentialFeatures(density_max_l=2)
    except NotImplementedError:
        pass
    else:
        raise AssertionError("l > 1 should be rejected")


def test_analytic_charge_and_dipole_interaction_matches_gaussian_derivatives():
    from torch.func import jacrev
    from enerzyme.models.layers.gto_electrostatics import GaussianMultipoleEnergy, GaussianPotentialFeatures

    torch.manual_seed(73)
    xyz = torch.randn(2, 3, dtype=torch.float64, requires_grad=True)
    multipoles = torch.randn(2, 4, dtype=xyz.dtype)
    batch = torch.zeros(2, dtype=torch.long)
    sigma = 1.5
    energy = GaussianMultipoleEnergy(sigma=sigma, include_self=False).double()
    projection = GaussianPotentialFeatures(projection_sigmas=[sigma], include_self=False).double()

    def kernel(x):
        r = x.norm()
        return coulomb_prefactor() * torch.erf(r / (2 * sigma)) / r

    total = xyz.new_zeros(())
    projected = []
    for i, j in ((0, 1), (1, 0)):
        r = xyz[i] - xyz[j]
        grad = jacrev(kernel)(r)
        hessian = jacrev(jacrev(kernel))(r)
        scalar = multipoles[j, 0] * kernel(r) - multipoles[j, 1:] @ grad
        vector = multipoles[j, 0] * grad - hessian @ multipoles[j, 1:]
        projected.append(torch.cat((projection.l0_factors * scalar,
                                    projection.l1_factors * projection.offset * vector)))
        total = total + 0.5 * (multipoles[i, 0] * scalar + multipoles[i, 1:] @ vector)
    actual = energy.analytic_energy(multipoles, xyz, batch).sum()
    torch.testing.assert_close(actual, total, atol=2e-12, rtol=1e-12)
    torch.testing.assert_close(projection.analytic_features(multipoles, xyz, batch), torch.stack(projected),
                               atol=2e-12, rtol=1e-12)
    torch.testing.assert_close(torch.autograd.grad(actual, xyz)[0], torch.autograd.grad(total, xyz)[0],
                               atol=2e-11, rtol=1e-11)

    coincident = torch.zeros_like(xyz, requires_grad=True)
    values = energy.analytic_energy(multipoles, coincident, batch)
    gradient = torch.autograd.grad(values.sum(), coincident, create_graph=True)[0]
    curvature = torch.autograd.grad(gradient[0, 1], coincident)[0]
    assert torch.isfinite(values).all() and torch.isfinite(gradient).all() and torch.isfinite(curvature).all()


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable"))])
@pytest.mark.parametrize(("source_l", "probe_l"), [(0, 0), (0, 1), (1, 0), (1, 1)])
def test_md_displaced_sites_match_explicit_energy_features_and_vjp(device, source_l, probe_l, monkeypatch):
    from enerzyme.models.layers import gto_md

    # Force multiple receiver tiles on CPU. Non-contiguous graph IDs include a
    # singleton, interleaved graph members, and distinct atoms at identical sites.
    monkeypatch.setattr(gto_md, "molecular_block_rows", lambda *args, **kwargs: 7)
    gen = torch.Generator().manual_seed(63)
    n = 35
    pos = torch.randn(n, 3, dtype=torch.float64, generator=gen).to(device)
    pos[4] = pos[0]
    batch = (torch.arange(n, device=device) % 2) * 3
    batch[-1] = 7
    pos.requires_grad_()
    density = torch.randn(n, 2, (source_l + 1)**2, dtype=torch.float64, generator=gen).to(device).requires_grad_()
    field = GaussianPotentialFeatures(source_l, 1.5, probe_l, (1.1, 1.7, 2.4), include_self=True).double().to(device)
    energy = GaussianMultipoleEnergy(source_l, include_self=False, energy_scale=1.).double().to(device)
    probe = torch.randn(n, 2, field.out_dim, dtype=torch.float64, generator=gen).to(device)
    weight = torch.randn(n, dtype=torch.float64, generator=gen).to(device)
    reference = torch.stack([field(d, pos, batch) for d in density.unbind(1)], dim=1)
    reference_e = energy.atomic_energy(density.sum(1), pos, batch)
    actual = field.md_features(density, pos, batch)
    actual_e = energy._md_energy(density.sum(1), pos, batch)
    torch.testing.assert_close(actual, reference, rtol=2.e-10, atol=3.e-10)
    torch.testing.assert_close(actual_e, reference_e, rtol=2.e-10, atol=1.e-9)
    expected_grad = torch.autograd.grad((reference * probe).sum() + reference_e @ weight, (pos, density))
    actual_grad = torch.autograd.grad((actual * probe).sum() + actual_e @ weight, (pos, density))
    for value, expected in zip(actual_grad, expected_grad):
        torch.testing.assert_close(value, expected, rtol=5.e-9, atol=3.e-9)


def test_md_fp32_displaced_cancellation_matches_double_reference():
    # A small energy offset produces opposing site charges much larger than
    # the net charge. Compare with explicit FP64 equations for the same FP32 state.
    gen = torch.Generator().manual_seed(103)
    pos = (torch.rand(11, 3, generator=gen) * 16 + 100).requires_grad_()
    density = torch.randn(11, 2, 4, generator=gen).requires_grad_()
    batch = torch.zeros(11, dtype=torch.long)
    energy = GaussianMultipoleEnergy(include_self=False).float()
    field = GaussianPotentialFeatures().float()
    projected = field.md_features(density, pos, batch)
    atom_e = energy._md_energy(density.sum(1), pos, batch)
    grad, = torch.autograd.grad(atom_e.sum() + projected.sum(), pos)
    p64 = pos.detach().double().requires_grad_()
    reference_e = energy.double().atomic_energy(density.sum(1).double(), p64, batch)
    field.double()
    reference_f = torch.stack([field(d.double(), p64, batch) for d in density.unbind(1)], 1)
    grad64, = torch.autograd.grad(reference_e.sum() + reference_f.sum(), p64)
    for value, expected in ((projected, reference_f), (atom_e, reference_e), (grad, grad64)):
        torch.testing.assert_close(value, expected.float(), atol=2.e-6, rtol=2.e-6)


def test_spin_projection_keeps_hooks_and_explicit_pair_path(monkeypatch):
    from enerzyme.models.layers import gto_electrostatics as gto
    from enerzyme.models.mace.polar import PolarFieldLayer

    layer = PolarFieldLayer(max_Za=4, feature_irreps="4x0e+4x1o", num_output_blocks=2,
                            num_update=1, mlp_hidden=8, nonlocal_hidden=8,
                            readout_irreps="8x0e+4x1o", fukui_irreps="4x0e").double().eval()
    gen = torch.Generator().manual_seed(89)
    density = torch.randn(65, 2, 4, generator=gen, dtype=torch.float64)
    pos = torch.randn(65, 3, generator=gen, dtype=torch.float64)
    batch = torch.arange(65) % 8
    reference = layer._spin_potential(density, pos, batch)
    monkeypatch.setattr(gto, "md_cuda_enabled", lambda r: True)
    widths = []
    project = layer.potential.md_features

    def observed(d, r, b):
        widths.append(d.shape[1])
        return project(d, r, b)

    monkeypatch.setattr(layer.potential, "md_features", observed)
    torch.testing.assert_close(layer._spin_potential(density, pos, batch), reference)
    assert widths == [2]
    seen = []
    with layer.potential.register_forward_hook(lambda mod, args, out: seen.append(args[0].shape)):
        torch.testing.assert_close(layer._spin_potential(density, pos, batch), reference)
    assert widths == [2, 1, 1] and seen == [(65, 4), (65, 4)]
    pairs = gto._pair_index(batch, 4)
    torch.testing.assert_close(layer._spin_potential(density, pos, batch, pairs), reference)
    torch.testing.assert_close(layer.train()._spin_potential(density, pos, batch), reference)
    assert widths == [2, 1, 1]
    layer.eval()
    original = layer.potential.forward
    monkeypatch.setattr(layer.potential, "forward", lambda *args, **kwargs: 2 * original(*args, **kwargs))
    torch.testing.assert_close(layer._spin_potential(density, pos, batch), 2 * reference)
