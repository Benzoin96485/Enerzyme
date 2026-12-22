"""Independent checks for diffuse, Drude and softened-dispersion layers."""

import math

import pytest
import torch

from enerzyme.models.layers.dispersion.softened import softened_c6, _tail
from enerzyme.models.layers.drude import DrudeEnergyLayer, diffuse_kernel
from enerzyme.models.layers.u_series import USeriesMesh, soft_kernel
from enerzyme.models.ff import build_model


def test_soft_split_and_analytic_field():
    r2 = torch.tensor([0., .02, 1., 10., 35.999, 36., 36.01, 100.], dtype=torch.double, requires_grad=True)
    # Predescu et al. Eq. 24, summed without the optimized broad-Gaussian tail.
    b, r0, w0 = 1.629767088267792, 2.75200266680221, 1.0078069793438023
    scale = r0 * b**(-torch.arange(100, dtype=r2.dtype)) / 6
    w = scale * (math.sqrt(2 / math.pi) * math.log(b))
    w[0] *= w0
    ref = (w * (-.5 * r2[:, None] * scale.square()).exp()).sum(-1)
    ref = torch.where(r2 < 36, ref, r2.clamp_min(36).rsqrt())
    actual = soft_kernel(r2, 6.)
    torch.testing.assert_close(actual, ref, rtol=1.e-13, atol=1.e-14)
    grad, = torch.autograd.grad(actual.sum(), r2)
    torch.testing.assert_close(-2 * grad, soft_kernel(r2, 6., field=True), rtol=1.e-13, atol=1.e-14)


def test_diffuse_kernel_and_softened_pair():
    r = torch.tensor([0., .1, .7, 6., 7.], dtype=torch.double)
    point = diffuse_kernel(r.square(), torch.zeros_like(r))
    torch.testing.assert_close(point, 1 / r.clamp_min(.1))
    diffuse = diffuse_kernel(r.square(), torch.full_like(r, .1))
    assert diffuse[0] == diffuse[1] and diffuse[0] < point[0]
    assert diffuse[0].item() == pytest.approx(10 * (1 - (1 + 11/16 + 3/16 + 1/48) / math.e))
    energies = softened_c6(r, 3., 6., 6.)
    torch.testing.assert_close(energies[[0, 3, 4]], -4 / r.new_tensor([2.25, 6., 7.])**6)
    c = torch.linspace(-2.5, 11.5, 50, dtype=torch.double).exp()
    exact = (2 * c[:, None] * c[None] / (c[:, None] + c[None])).sum(1)
    torch.testing.assert_close(_tail(c, 150., 9.), -2 * math.pi * exact / (3 * 9**3 * 150.), rtol=1.e-9, atol=1.e-13)


def _physical():
    pos = torch.tensor([[1., -.1, .5], [-1., 2., .4], [3., .5, 1.]], dtype=torch.double)
    return dict(Ra=pos.requires_grad_(), site_offset=torch.randn(3, 2, 3, dtype=pos.dtype) * .08,
                core_charge=pos.new_tensor([1., 1.2, 1.1]), site_charge=pos.new_tensor([-.1, -.9, -.65]),
                site_width=pos.new_tensor([.05, .12, .19]), atomic_alpha=pos.new_tensor([1., .6, 1.3]))


def test_stationarity_and_gradient():
    torch.manual_seed(37)
    data = _physical()
    layer = DrudeEnergyLayer(scf_tol=1.e-11).double().eval()
    result = layer(data)
    d = result["drude_offset"]
    assert result["E_pol_a"].sum() < 0 and d.norm(dim=-1).max() < 1
    q = data["site_charge"]
    charges = torch.stack([data["core_charge"], q, q], 1)
    # Check force balance from the independent gradient of the soft energy.
    delta = d.detach().requires_grad_()
    soft = layer._pairs(data["Ra"], data["site_offset"] + delta, charges)
    grad, = torch.autograd.grad(soft.sum(), delta)
    spring = 2 * q.square() / data["atomic_alpha"]
    residual = grad + spring[:, None, None] * delta / (1 - d.square().sum(-1, keepdim=True)).sqrt()
    assert residual.abs().max() < 1.e-10

    def energy(positions):
        out = layer({**data, "Ra": positions})
        return (out["E_ele_a"] + out["E_pol_a"]).sum()

    assert torch.autograd.gradcheck(energy, (data["Ra"],), atol=1.e-6, rtol=1.e-5)
    with pytest.raises(RuntimeError, match="converge"):
        DrudeEnergyLayer(scf_steps=1, scf_tol=1.e-12)(data)


def test_periodic_mesh_converges_to_direct_reciprocal_sum():
    # Neutral system, two sites on the same host, skew cell, and home exclusions.
    cell = torch.tensor([[14., 0., 0.], [1., 13., 0.], [0., -.3, 12.]], dtype=torch.double)
    pos = cell.new_tensor([[[.8, 2., .3], [.6, 2., .1]], [[3., 2., .8], [3.5, 1.8, .8]]])
    charges = cell.new_tensor([[1., -.4], [.2, -.8]])
    mesh = USeriesMesh(cell, 6., .45)
    e = mesh.energy(pos, charges)
    axis = torch.arange(-10, 11, dtype=cell.dtype)
    k = 2 * math.pi * torch.cartesian_prod(axis, axis, axis) @ cell.inverse().T
    k = k[k.norm(dim=1) > 0]
    phase = pos.flatten(0, 1) @ k.T
    power = (charges.flatten() @ phase.cos()).square() + (charges.flatten() @ phase.sin()).square()
    b = 1.629767088267792
    sigma = 6. / 2.75200266680221 * b**torch.arange(10, dtype=cell.dtype)
    coeff = 4 * math.pi * math.log(b) * sigma.square()
    coeff[0] *= 1.0078069793438023
    green = (-.5 * k.square().sum(1, keepdim=True) * sigma.square()).exp() @ coeff
    same = soft_kernel((pos[:, :, None] - pos[:, None]).square().sum(-1), 6.)
    ref = .5 * (power @ green / cell.det() - (same * charges[:, :, None] * charges[:, None]).sum())
    torch.testing.assert_close(e.sum(), ref, atol=2.e-8, rtol=1.e-6)
    torch.testing.assert_close(e, mesh.energy(pos + cell[1], charges))


@pytest.mark.parametrize("periodic", [False, True])
def test_coordinate_vjp_preserves_scf_force_adjoint(periodic):
    torch.manual_seed(48)
    layer = DrudeEnergyLayer(scf_tol=1.e-9).double().train()
    data = _physical()
    pos = data.pop("Ra")
    sites = data["site_offset"].requires_grad_()
    if periodic:
        i, j = (~torch.eye(len(pos), dtype=torch.bool)).nonzero().T
        data.update(cell=20 * torch.eye(3, dtype=pos.dtype), pbc=torch.ones(3), idx_i=i, idx_j=j)

    def energy(positions):
        inputs = dict(data, Ra=positions)
        if periodic:
            inputs["vij_lr"] = positions[j] - positions[i]
        out = layer(inputs)
        return (out["E_ele_a"] + out["E_pol_a"]).sum()

    reference = energy(pos)
    derivative, = torch.autograd.grad(reference, pos, create_graph=True)
    expected, = torch.autograd.grad(derivative.square().sum(), sites)
    result, vjp = torch.func.vjp(energy, pos)
    actual, = vjp(torch.ones_like(result))
    mixed, = torch.autograd.grad(actual.square().sum(), sites)
    torch.testing.assert_close((result, actual, mixed), (reference, derivative, expected), atol=1.e-10, rtol=1.e-9)


def test_periodic_image_forces_and_adjoint():
    torch.manual_seed(48)
    m = build_model("penne", verbose=0).double()
    m.post_sequence[1].scf_tol = 1.e-9
    m.post_sequence[2].tail = False
    cell = 20 * torch.eye(3, dtype=torch.double)
    r = cell.new_tensor([[19.1, 0., .2], [1., 0., 0.]], requires_grad=True)

    def run(pos, wrapped=True):
        shift = torch.stack([cell[0], -cell[0]]) if wrapped else torch.zeros_like(pos)
        return m(dict(Za=torch.tensor([1, 8]), Ra=pos, cell=cell, pbc=torch.ones(3),
                      idx_i=torch.tensor([0, 1]), idx_j=torch.tensor([1, 0]), offsets=shift,
                      Q_init_a=cell.new_tensor([.55, -.55])))

    out = run(r)
    (out["E"].sum() + out["Fa"].square().sum()).backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in m.parameters())
    m.eval()
    shift = torch.zeros_like(r)
    shift[0] = cell[0]
    other = run(r - shift, False)
    for key in ("E", "Fa", "drude_offset"):
        torch.testing.assert_close(out[key], other[key], atol=1.e-8, rtol=1.e-8)
    step = shift * 1.e-6
    slope = (run(r - step)["E"] - run(r + step)["E"]) / (2 * step[0, 0])
    torch.testing.assert_close(out["Fa"][0, :1], slope, rtol=1.e-6, atol=1.e-6)
    with pytest.raises(ValueError, match="3D periodicity"):
        m.post_sequence[1]({**out, "pbc": torch.tensor([1, 0, 1])})


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA u-series")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_cuda_kernel_first_and_second_derivatives(dtype):
    from enerzyme.models.layers.u_series import _torch_kernel
    r2 = torch.linspace(0, 72, 101, dtype=dtype, device="cuda").requires_grad_()

    def evaluate(fn):
        val = fn(r2, 6., False)
        first, = torch.autograd.grad(val.sum(), r2, create_graph=True)
        second, = torch.autograd.grad(first.sum(), r2)
        return val, first, second, fn(r2.detach(), 6., True)

    tol = 2.e-7 if dtype == torch.float32 else 2.e-13
    torch.testing.assert_close(evaluate(soft_kernel), evaluate(_torch_kernel), atol=tol, rtol=tol)


def test_periodic_same_host_images_and_cross_boundary_batch():
    from enerzyme.models.layers.dispersion.softened import SoftenedDispersionEnergyLayer

    # A 7 Å cubic cell has three unique pairs with its own images inside 9 Å.
    cell = 7 * torch.eye(3, dtype=torch.double)
    pos = cell.new_zeros(3, 3)
    pos[2, 0] = 10
    c6 = cell.new_tensor([2., 3., 6.])
    indices = torch.zeros(6, dtype=torch.long)
    out = SoftenedDispersionEnergyLayer(density_tail=False)(
        dict(Ra=pos, C6=c6, N=[2, 1], batch_seg=torch.tensor([1, 0, 0]), idx_i=indices, idx_j=indices,
             cell=torch.stack([cell * 0, cell]), pbc=torch.tensor([[0, 0, 0], [1, 1, 1]]),
             vij_lr=torch.cat([cell, -cell])))
    torch.testing.assert_close(out["E_disp_a"], cell.new_tensor([-6/7**6, -2/10**6, -2/10**6]))


def test_local_spring_adjoint_matches_schur_complement():
    torch.manual_seed(15)
    layer = DrudeEnergyLayer(scf_tol=1.e-11).double()
    data = _physical()
    x = data["Ra"]
    result = layer(data)
    d = result["drude_offset"]
    q = data["site_charge"]
    charges = torch.stack((data["core_charge"], q, q), 1)
    spring = 2 * q.square() / data["atomic_alpha"]

    def functional(x, d):
        soft = layer._pairs(x, data["site_offset"] + d, charges)
        u = spring * (1 - (1 - d.square().sum(-1)).sqrt()).sum(-1)
        return (soft + u - layer._pairs(x, data["site_offset"], charges)).sum()

    hessian = torch.autograd.functional.hessian(functional, (x, d))
    fixed = hessian[0][0].reshape(x.numel(), -1)
    mixed = hessian[0][1].reshape(x.numel(), -1)
    # Form and invert the spring curvature directly, independently of the VJP.
    inv = (1 - d.square().sum(-1)).rsqrt()
    eye = torch.eye(3, dtype=x.dtype)
    outer = d[..., None] * d[..., None, :]
    h = (inv[..., None, None] * eye + inv[..., None, None]**3 * outer) * spring[:, None, None, None]
    curvature = torch.block_diag(*h.flatten(0, 1))
    expected = fixed - mixed @ torch.linalg.solve(curvature, mixed.T)
    grad, = torch.autograd.grad(result["E_pol_a"].sum() / layer.ke, x, create_graph=True)
    actual = torch.stack([torch.autograd.grad(t, x, retain_graph=True)[0].flatten() for t in grad.flatten()])
    torch.testing.assert_close(actual, expected, atol=1.e-10, rtol=1.e-8)


@pytest.mark.parametrize(("key", "value"), [
    ("scf_steps", 1.5), ("scf_depth", True), ("scf_tol", float("nan")), ("scf_tol", 0.),
])
def test_invalid_scf_controls_fail_at_build_time(key, value):
    with pytest.raises(ValueError, match=key):
        DrudeEnergyLayer(**{key: value})


def test_anderson_iteration_and_static_replay_keep_first_converged_result():
    from enerzyme.models.mp.ops.response import SCFConvergenceError, solve_scf

    x = torch.zeros(2, 3, dtype=torch.double)
    target = torch.arange(6, dtype=x.dtype).reshape_as(x)

    def update(y):
        return y * .25 + target * .75

    flag = torch.tensor(True)
    for depth in (1, 4):
        controls = dict(depth=depth, steps=28, tol=1.e-8)
        solution = solve_scf(update, x, **controls)
        replay = solve_scf(update, x, replay=flag, **controls)
        assert flag and torch.equal(solution, replay)
        torch.testing.assert_close(solution, target, atol=1.e-8, rtol=0)
    with pytest.raises(SCFConvergenceError, match="within 1 iterations"):
        solve_scf(update, x, depth=2, steps=1, tol=1.e-8)
    solve_scf(update, x, depth=2, steps=1, tol=1.e-8, replay=flag)
    assert not flag


def test_frozen_scf_only_changes_mixed_derivative():
    torch.manual_seed(48)
    data = _physical()
    sites = data["site_offset"].requires_grad_()

    def evaluate(adjoint):
        layer = DrudeEnergyLayer(scf_tol=1.e-11, adjoint=adjoint).double()
        energy = layer(data)["E_pol_a"].sum()
        force, = torch.autograd.grad(-energy, data["Ra"], create_graph=True)
        mixed, = torch.autograd.grad(force.square().sum(), sites)
        return energy, force, mixed

    reference = evaluate("local_spring")
    frozen = evaluate("frozen")
    torch.testing.assert_close(reference[:2], frozen[:2])
    assert (reference[2] - frozen[2]).abs().max() > 1.e-8
    with pytest.raises(ValueError, match="adjoint"):
        DrudeEnergyLayer(adjoint="unrecognized")


@pytest.mark.parametrize("kind", ["point", "diffuse", "periodic"])
def test_pair_precision_includes_signed_products_and_mixed_derivatives(kind):
    torch.manual_seed(307)
    data = _physical()
    pos, sites, width = (data[k].detach().float().requires_grad_() for k in ("Ra", "site_offset", "site_width"))
    charges = torch.tensor([[1.04, -.51, -.53], [1.1, -.55, -.55], [1.3, -.65, -.65]],
                           dtype=torch.float32, requires_grad=True)
    i, j = torch.triu_indices(3, 3, 1)
    parameters = (pos, sites, charges) if kind == "point" else (pos, sites, charges, width)

    def evaluate(promote):
        layer = DrudeEnergyLayer(accumulation_precision="float64" if promote else "native")
        values = parameters if promote else [u.double() for u in parameters]
        # For periodic pairs the list supplies already rounded displacements.
        vec = pos[i] - pos[j]
        images = (i, j, vec if promote else vec.double()) if kind == "periodic" else None
        energy = layer._pairs(*values, images=images).float()
        grads = torch.autograd.grad(energy.sum(), parameters, create_graph=True)
        mixed = torch.autograd.grad(grads[0].square().sum(), parameters[1:])
        return energy, grads, mixed

    torch.testing.assert_close(evaluate(True), evaluate(False), rtol=0, atol=0)
    with pytest.raises(ValueError, match="accumulation_precision"):
        DrudeEnergyLayer(accumulation_precision="float16")


def test_pair_precision_preserves_solver_and_force_training_contract():
    torch.manual_seed(48)
    data = {k: x.detach().float().requires_grad_() for k, x in _physical().items()}
    original = DrudeEnergyLayer().train()(data)
    wide = DrudeEnergyLayer(accumulation_precision="float64").train()
    result = wide(data)
    torch.testing.assert_close(result["drude_offset"], original["drude_offset"], rtol=0, atol=0)
    assert all(result[k].dtype == torch.float32 for k in ("E_pol_a", "E_ele_a", "drude_offset"))

    def energy(pos):
        out = wide(dict(data, Ra=pos))
        return (out["E_ele_a"] + out["E_pol_a"]).sum()

    grad, = torch.autograd.grad(energy(data["Ra"]), data["Ra"], create_graph=True)
    mixed, = torch.autograd.grad(grad.square().sum(), data["site_offset"])
    value, pullback = torch.func.vjp(energy, data["Ra"])
    vjp, = pullback(torch.ones_like(value))
    expected, = torch.autograd.grad(vjp.square().sum(), data["site_offset"])
    assert torch.isfinite(mixed).all() and mixed.norm() > 0
    torch.testing.assert_close(vjp, grad)
    torch.testing.assert_close(mixed, expected)
