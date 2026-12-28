"""Euler chart changes must preserve geometry derivatives at axial bonds."""
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from e3nn import o3

from enerzyme.models.mp.equivariant.rotation.wigner_cg import wigner_from_cg
from enerzyme.models.mp.equivariant.rotation.wigner_jd import wigner_D, wigner_from_rotation_matrix


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("first,last", [(0, 1), (0, 4), (2, 3)])
def test_wigner_at_and_near_poles_matches_cartesian_derivatives(dtype, first, last, device):
    # Near the poles the y component can round to ±1 while the two transverse
    # coordinates are nonzero. Include both sides of the chart boundary too.
    beta = torch.tensor([0., 1e-9, 1e-5, .001, .3175, .3176, .8, 1.4], dtype=dtype)
    # Either side of the chart change and the released angular mask, including both thresholds.
    limits = torch.tensor([.9500002, .95, .9499998, .9999992, .999999, .9999988], dtype=dtype)
    beta = torch.cat((beta, limits.acos()))
    beta = torch.cat([beta, torch.pi - beta])
    count = len(beta)
    alpha = torch.linspace(-1.7, .8, count, dtype=dtype)
    gamma = torch.linspace(.7, -1.5, count, dtype=dtype)
    base = o3.angles_to_matrix(alpha, beta, gamma)
    base[0] = torch.eye(3, dtype=dtype)
    base[count // 2] = torch.diag(torch.tensor([1., -1., -1.], dtype=dtype))
    # Independent infinitesimal Cartesian rotations explore all three tangent
    # directions even where an Euler angle would be unobservable.
    angles = torch.zeros(count, 3, dtype=dtype, device=device, requires_grad=True)
    a, b, c = angles.unbind(-1)
    frame = o3.matrix_x(a) @ o3.matrix_y(b) @ o3.matrix_z(c) @ base.to(device)
    observed = wigner_from_rotation_matrix(frame, last, first)
    expected = wigner_from_cg(frame, last, first)
    generator = torch.Generator().manual_seed(92)
    probe = torch.randn(observed.shape, dtype=dtype, generator=generator).to(device)
    direction = torch.randn(angles.shape, dtype=dtype, generator=generator).to(device)

    def derivatives(value):
        loss = (value * probe).sum()
        grad, = torch.autograd.grad(loss, angles, create_graph=True, retain_graph=True)
        curvature, = torch.autograd.grad(grad, angles, direction, retain_graph=True)
        return value, grad, curvature

    tol = 3e-4 if dtype == torch.float32 else 5e-11
    torch.testing.assert_close(derivatives(observed), derivatives(expected), rtol=tol, atol=tol)


def test_regular_euler_path_and_empty_edges():
    from unittest.mock import patch
    from enerzyme.models.mp.equivariant.rotation import wigner_jd

    dtype = torch.double
    alpha = torch.tensor([.2, .3, -.4], dtype=dtype)
    beta = torch.tensor([.4, 1.6, 2.5], dtype=dtype)
    gamma = torch.tensor([.1, -.3, 2.1], dtype=dtype)
    frame = o3.angles_to_matrix(alpha, beta, gamma)
    for degree in (0, 1, 2, 3, 5):
        torch.testing.assert_close(
            wigner_from_rotation_matrix(frame, degree, degree),
            wigner_D(degree, alpha, beta, gamma), atol=1e-13, rtol=1e-13,
        )
    assert wigner_from_rotation_matrix(frame[:0], 3).shape == (0, 16, 16)
    blocks = [wigner_D(degree, alpha, beta, gamma) for degree in range(2, 5)]
    reference = torch.stack([torch.block_diag(*row) for row in zip(*blocks)])
    with patch.object(wigner_jd, "z_rot_mat", wraps=wigner_jd.z_rot_mat) as factors:
        packed = wigner_from_rotation_matrix(frame, 4, 2)
    torch.testing.assert_close(packed, reference, rtol=1e-13, atol=1e-13)
    assert [args[1] for args, _ in factors.call_args_list] == [4]


def test_euler_factors_share_indices_across_broadcast_axes():
    from enerzyme.models.mp.equivariant.rotation.wigner_jd import _Jd, z_rot_mat

    a = torch.tensor([-.7, .4], dtype=torch.float64, requires_grad=True)
    b = torch.tensor([.1, .2, 1.4], dtype=torch.float64, requires_grad=True)
    c = torch.tensor(-.9, dtype=torch.float64, requires_grad=True)
    actual = wigner_D(3, a[:, None], b, c)
    x, y, z = (z_rot_mat(t, 3) for t in (a[:, None], b, c))
    j = _Jd[3].to(c)
    reference = x @ j @ y @ j @ z
    torch.testing.assert_close(actual, reference, rtol=1e-13, atol=1e-13)
    weight = torch.linspace(-1., 1., actual.numel(), dtype=c.dtype).view_as(actual)
    torch.testing.assert_close(torch.autograd.grad(actual, (a, b, c), weight),
                               torch.autograd.grad(reference, (a, b, c), weight))


@pytest.mark.parametrize("architecture", ["escn", "esen", "equiformer_v2", "equiformer_v3", "dpa4"])
def test_axial_doublet_forces_and_force_loss(architecture):
    from enerzyme.models.presets import default_params
    from enerzyme.diagnostics.harness import build, make_batch

    data = json.loads((Path(__file__).resolve().parents[1] / "fixtures/pretrained_doublet.json").read_text())
    batch = make_batch([dict(Ra=np.asarray(data["positions"]), Za=np.asarray(data["numbers"]),
                             N=len(data["numbers"]), Q=-1., S=1.)], dtype=torch.float32)
    torch.manual_seed(41)
    params, layers = default_params(architecture)
    params["cutoff_sr"] = 5.
    model = build(architecture, layers, params).float()
    for training in (False, True):
        model.train(training)
        out = model({**batch, "Ra": batch["Ra"].detach().requires_grad_()})
        assert torch.isfinite(out["E"]).all() and torch.isfinite(out["Fa"]).all()
        if training:
            out["Fa"].square().mean().backward()
            grads = [p.grad for p in model.parameters() if p.grad is not None]
            assert grads and all(torch.isfinite(grad).all() for grad in grads)
