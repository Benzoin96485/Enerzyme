"""Periodic virtual-site mesh, energy derivatives and local spring adjoints."""

import itertools

import pytest
import torch

from enerzyme.models.ff import build_model
from enerzyme.models.layers.drude import DrudeEnergyLayer
from enerzyme.models.layers.u_series import USeriesMesh, _spline
from enerzyme.models.presets import default_params

DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA"))]


def test_spline_derivative_including_knots():
    u = torch.tensor([0.0, 0.37, 0.5, 0.98, 1.0], dtype=torch.double, requires_grad=True)
    weights, slope = _spline(u, derivative=True)
    torch.testing.assert_close(weights, _spline(u))
    torch.testing.assert_close(slope.sum(1), torch.zeros_like(u))
    torch.testing.assert_close(
        slope,
        torch.stack([torch.autograd.grad(w.sum(), u, retain_graph=True)[0] for w in weights.unbind(1)], 1),
        atol=1e-14,
        rtol=1e-14,
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("sites,dtype", [(2, torch.float64), (4, torch.float64), (4, torch.float32)])
def test_mesh_field_and_mixed_derivatives(device, sites, dtype):
    # Interpolation knots, coincident sites, zero and negative charges, and
    # a left-handed cell with a skew mesh and non-negligible Nyquist terms.
    gen = torch.Generator().manual_seed(812)

    def rand(*size):
        return torch.randn(*size, generator=gen, dtype=dtype).to(device)

    cell = torch.tensor([[6.0, 0.0, 0.0], [2.0, 7.0, 0.0], [0.7, 0.45, -7.0]], device=device, dtype=dtype)
    hosts = rand(9, 3) @ cell
    offsets = 0.3 * rand(len(hosts), sites, 3)
    hosts[0].zero_()
    offsets[0].zero_()
    q = rand(len(hosts), 1 + sites)
    q[1, 1] = 0.0
    q[2, 0] = 0.0
    inputs = tuple(t.requires_grad_() for t in (hosts, offsets, q, cell))
    probe = rand(*offsets.shape)

    def evaluate(mode):
        mesh = USeriesMesh(cell, 3.7, 1.2)
        moving = hosts[:, None] + offsets
        pos = torch.cat((hosts[:, None], moving), 1)
        if mode == "autograd":
            energy = mesh.energy(pos, q)
            (force,) = torch.autograd.grad(-energy.sum(), offsets, create_graph=True)
        elif mode == "scf":
            fixed = mesh.core_density(hosts, q[:, 0])
            saved = fixed.detach().clone()
            force = mesh.virtual_field(hosts, moving, q, fixed) * q[:, 1:, None]
            torch.testing.assert_close(fixed, saved)
            energy = mesh.energy(pos, q)
        else:
            energy, field = mesh.energy(pos, q, with_field=True)
            force = field * q[:, 1:, None]
        mixed = torch.autograd.grad(force, inputs, probe)
        return energy, force, *mixed

    ref = evaluate("autograd")
    tol = 2e-11 if dtype == torch.double else 2e-5
    for mode in ("scf", "combined"):
        torch.testing.assert_close(evaluate(mode), ref, atol=tol, rtol=tol)


def _sample(device="cpu", sites=2):
    cell = torch.tensor(
        [[5.84, 0.0, 0.0], [0.26, 6.43, 0.0], [0.78, 0.39, 7.32]], device=device, dtype=torch.double
    )
    pos = cell.new_tensor([[0.31, 0.54, 0.51], [2.45, 0.8, 0.94], [4.91, 3.5, 2.17], [2.8, 4.0, 5.0]])
    offsets = (
        torch.randn(len(pos), sites, 3, generator=torch.Generator().manual_seed(912), dtype=pos.dtype).to(device)
        * 0.07
    )
    core = cell.new_tensor([0.8, 0.9, 1.0, 0.8])
    q = (core.new_tensor([0.15, -0.35, 0.08, 0.12]) - core) / sites
    width = core.new_tensor([0.13, 0.12, 0.17, 0.14])
    alpha = core.new_tensor([0.75, 0.6, 0.8, 1.1])
    images = cell.new_tensor(list(itertools.product(range(-2, 3), repeat=3)))
    atoms = torch.arange(len(pos), device=device)
    i, j, k = torch.cartesian_prod(atoms, atoms, torch.arange(len(images), device=device)).unbind(1)
    d = (pos[j] - pos[i] + images[k] @ cell).norm(dim=-1)
    keep = (d > 0) & (d < 7.6)
    assert (i[keep] == j[keep]).any()
    return (pos, cell, core, q, width, offsets, alpha), (i[keep], j[keep], images[k[keep]])


def _run(layer, values, top):
    x, c, core, q, w, v, alpha = values
    i, j, shift = top
    out = layer.get_output(
        x, core, q, w, v, alpha, cell=c, pbc=c.new_ones(3), idx_i=i, idx_j=j, vij_lr=x[j] - x[i] + shift @ c
    )
    return out["E_ele_a"], out["E_pol_a"], out["drude_offset"]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("sites", [2, 4])
def test_periodic_drude_cell_force_loss_and_stationarity(device, sites):
    values, top = _sample(device, sites)
    values = tuple(t.requires_grad_() for t in values)

    def step(analytic):
        layer = DrudeEnergyLayer(scf_tol=1e-10, analytic_mesh_field=analytic)
        ele, pol, d = _run(layer, values, top)
        x, c = values[:2]
        dx, dc = torch.autograd.grad((ele + pol).sum(), (x, c), create_graph=True)
        stress = (x.T @ dx + c.T @ dc) / c.det().abs()
        loss = dx.square().mean() + stress.square().mean()
        return ele, pol, d, dx, stress, *torch.autograd.grad(loss, values)

    torch.testing.assert_close(step(True), step(False), atol=3e-9, rtol=3e-9)

    x, c, core, q, _, v, alpha = values
    layer = DrudeEnergyLayer(scf_tol=1e-10, analytic_mesh_field=True).eval()
    d = _run(layer, values, top)[2].requires_grad_()
    points = torch.cat([x[:, None], x[:, None] + v + d], 1)
    mesh = USeriesMesh(c, layer.split, layer.mesh_spacing)
    charges = torch.cat([core[:, None], q[:, None].expand(-1, sites)], 1)
    (grad,) = torch.autograd.grad(mesh.energy(points, charges).sum(), d)
    residual = (
        grad + (sites * q.square() / alpha)[:, None, None] * d * (1 - d.square().sum(-1, keepdim=True)).rsqrt()
    )
    assert residual.abs().max() < 1e-9


def test_shear_finite_difference_and_cell_refresh():
    layer = DrudeEnergyLayer(scf_tol=1e-11, analytic_mesh_field=True).eval()
    (pos, cell, *rest), top = _sample()
    shear = cell.new_tensor([[0.12, 0.4, 0.05], [0.4, 0.24, 0.2], [0.05, 0.2, -0.07]])

    def energy(t):
        transform = torch.eye(3, dtype=pos.dtype) + t * shear
        ele, pol, _ = _run(layer, (pos @ transform, cell @ transform, *rest), top)
        return (ele + pol).sum()

    t = pos.new_zeros((), requires_grad=True)
    (grad,) = torch.autograd.grad(energy(t), t)
    h = 1e-5
    torch.testing.assert_close(grad, (energy(h) - energy(-h)) / (2 * h), atol=1e-6, rtol=1e-6)
    for scale in [1.0, 1.21, 0.93]:
        values = (pos * scale, cell * scale, *rest)
        reference = DrudeEnergyLayer(scf_tol=1e-11).eval()
        torch.testing.assert_close(_run(layer, values, top), _run(reference, values, top), atol=1e-9, rtol=1e-9)


def test_periodic_scoping_legacy_and_disabled_polarization(monkeypatch):
    with pytest.raises(ValueError, match="boolean"):
        DrudeEnergyLayer(analytic_mesh_field="enabled")
    native = DrudeEnergyLayer()
    del native.analytic_mesh_field
    values, top = _sample()

    def unexpected(*args):
        pytest.fail("unrequested periodic mesh field")

    monkeypatch.setattr(USeriesMesh, "virtual_field", unexpected)
    _run(native, values, top)
    _run(DrudeEnergyLayer(analytic_mesh_field=True, polarization=False), values, top)
    x, _, core, q, w, v, a = values
    DrudeEnergyLayer(analytic_mesh_field=True).get_output(x, core, q, w, v, a)


@pytest.mark.parametrize("device", DEVICES)
def test_penne_periodic_config_and_force_stress_training(device):
    torch.manual_seed(48)
    params, stack = default_params("penne")
    spec = next(layer for layer in stack if layer["name"] == "DrudeEnergy")
    spec["params"].update(analytic_mesh_field=True, scf_tol=1e-9)
    model = build_model("penne", stack, params, 0).double().to(device)
    drude = next(layer for layer in model.post_sequence if isinstance(layer, DrudeEnergyLayer))
    assert drude.analytic_mesh_field
    c = torch.tensor(
        [[20.0, 0.0, 0.0], [1.5, 21.0, 0.0], [2.0, 1.0, 19.0]],
        device=device,
        dtype=torch.double,
        requires_grad=True,
    )
    r = c.new_tensor([[19.1, 0.0, 0.2], [1.0, 0.0, 0.0]], requires_grad=True)
    i = torch.arange(2, device=device)

    def run():
        out = model(
            dict(
                Za=torch.tensor([1, 8], device=device),
                Ra=r,
                cell=c,
                pbc=c.new_ones(3),
                idx_i=i,
                idx_j=1 - i,
                offsets=torch.stack((c[0], -c[0])),
                Q_init_a=c.new_tensor([0.55, -0.55]),
            )
        )
        (dc,) = torch.autograd.grad(out["E"].sum(), c, create_graph=True)
        stress = (c.T @ dc - r.T @ out["Fa"]) / c.det().abs()
        loss = out["Fa"].square().mean() + stress.square().sum()
        grads = torch.autograd.grad(loss, tuple(model.parameters()))
        return out["E"], out["Fa"], out["drude_offset"], stress, *grads

    analytic = run()
    drude.analytic_mesh_field = False
    torch.testing.assert_close(analytic, run(), atol=1e-8, rtol=1e-8)


def test_analytic_scf_under_inference_mode():
    values, top = _sample()
    expected = _run(DrudeEnergyLayer().eval(), values, top)
    with torch.inference_mode():
        result = _run(DrudeEnergyLayer(analytic_mesh_field=True).eval(), values, top)
    torch.testing.assert_close(result, expected, atol=1e-10, rtol=1e-10)
