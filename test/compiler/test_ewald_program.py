"""Check conjugate Ewald modes, real-image accounting and differentiable cells."""

import math
import itertools

import pytest
import torch

from enerzyme.models.layers.electrostatics import EwaldElectrostaticEnergyLayer as Ewald


DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA"))]


def _batch(device, dtype):
    # Interleave a skew lattice and a left-handed cell. Graph 1 has no atoms.
    cell = torch.tensor(
        [
            [[3.21, 0.0, 0.0], [1.95, 2.97, 0.0], [0.35, -0.54, 3.34]],
            [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
            [[3.77, 0.0, 0.0], [0.23, 3.85, 0.0], [0.45, -0.2, -3.68]],
        ],
        dtype=dtype,
        device=device,
    )
    batch = torch.tensor([0, 2, 0, 2, 0], device=device)
    generator = torch.Generator().manual_seed(117)
    frac = torch.rand((len(batch), 3), generator=generator, dtype=dtype).to(device)
    pos = torch.einsum("ni,nij->nj", frac, cell[batch])
    images = torch.tensor(list(itertools.product(range(-2, 3), repeat=3)), device=device, dtype=dtype)
    # Include self images but discard zero self distances. The image indices
    # stay fixed when differentiating either the cell or a displacement.
    ends = torch.arange(len(batch), device=device)
    i, j, shift = torch.cartesian_prod(ends, ends, torch.arange(len(images), device=device)).unbind(1)
    shift = images[shift]
    d = _dist(pos, cell, batch, i, j, shift)
    keep = (batch[i] == batch[j]) & (d > 0) & (d < 4.4)
    assert (i[keep] == j[keep]).any()
    return pos, cell, (batch, i[keep], j[keep], shift[keep])


def _dist(pos, cell, batch, i, j, shift):
    return (pos[j] - pos[i] + torch.einsum("ei,eij->ej", shift, cell[batch[i]])).norm(dim=-1)


def _energy(layer, top, pos, cell, q, prepared=None):
    batch, i, j, _ = top
    return layer.get_E_ele_a(
        pos, q, i, j, _dist(pos, cell, *top), cell=cell, batch_seg=batch, _pair_indices=prepared
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype,channels", [(torch.float64, 1), (torch.float64, 3), (torch.float32, 2)])
def test_batch_arbitrary_mixed_derivatives(device, dtype, channels):
    pos, cell, top = _batch(device, dtype)
    q = torch.linspace(-0.7, 1.1, len(pos) * channels, device=device, dtype=dtype)
    if channels > 1:
        q = q.view(len(pos), channels)
        q[:, 0] = 0.0
    inputs = tuple(t.requires_grad_() for t in (pos, cell, q))
    up = torch.linspace(0.1, 0.7, q.numel(), device=device, dtype=dtype).view_as(q).requires_grad_()
    probes = tuple(torch.cos(t.detach()) for t in inputs)

    def evaluate(fused):
        layer = Ewald(4.0, 6.23, dielectric_constant=1.7, use_fused_ewald=fused)
        y = _energy(layer, top, *inputs)
        grads = torch.autograd.grad(y, inputs, up, create_graph=True)
        mixed = torch.autograd.grad(grads, (*inputs, up), probes)
        return y, *grads, *mixed

    tol = 2e-11 if dtype == torch.float64 else 2e-5
    torch.testing.assert_close(evaluate(True), evaluate(False), atol=tol, rtol=tol)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("k_cutoff", [0.0, 0.7, 2 * math.pi, 7.19])
def test_exact_reciprocal_membership_and_prepared_reuse(k_cutoff, device):
    pos, cell, top = _batch(device, torch.float64)
    q = torch.arange(len(pos), device=device, dtype=pos.dtype) - 1.0
    layers = [Ewald(4.0, k_cutoff, use_fused_ewald=f) for f in (False, True)]
    full, half = [layer._prepare_force_pairs(pos, cell, top[0], None) for layer in layers]
    for (i, modes), (indices, reps) in zip(full, half):
        torch.testing.assert_close(indices, i)
        torch.testing.assert_close(torch.cat((reps, -reps.flip(0))), modes)
    # Changing the option after a topology was prepared cannot double an
    # already complete sum or count half of one.
    reference = _energy(layers[0], top, pos, cell, q)
    for layer, prepared in zip(layers, (half, full)):
        torch.testing.assert_close(_energy(layer, top, pos, cell, q, prepared), reference, atol=1e-12, rtol=1e-12)


def test_uniform_background_and_self_images():
    # Simple cubic lattice with a single charge per cell, neutralized by
    # uniform background. Its total energy is homogeneous in lattice scale.
    x = torch.zeros((1, 3), dtype=torch.double)
    cell = torch.eye(3, dtype=x.dtype) * 3
    images = torch.tensor(list(itertools.product(range(-2, 3), repeat=3)), dtype=x.dtype)
    r = (images @ cell).norm(dim=1)
    r = r[(r > 0) & (r < 8.0)]
    i = torch.zeros(len(r), dtype=torch.long)
    scale = torch.tensor(1.0, dtype=x.dtype, requires_grad=True)
    q = torch.tensor([[1.0, -2.0]], dtype=x.dtype, requires_grad=True)
    ref = -(2.837297479480619 / 6) * q.square()
    for alpha in (0.75, 1.3):
        layer = Ewald(8.0, 13.0, alpha=alpha, Bohr_in_R=1.0, use_fused_ewald=True)
        energy = layer.get_E_ele_a(x, q, i, i, r * scale, cell=cell * scale)
        torch.testing.assert_close(energy, ref, atol=3e-11, rtol=3e-11)
        dq, strain = torch.autograd.grad(energy.sum(), (q, scale))
        torch.testing.assert_close(dq, 2 * ref / q, atol=1e-10, rtol=1e-10)
        torch.testing.assert_close(strain, -ref.sum(), atol=2e-9, rtol=2e-9)


def test_shear_derivative_and_compiled_membership():
    layer = Ewald(4.0, 6.23, use_fused_ewald=True)
    pos, cell, top = _batch("cpu", torch.float64)
    charges = torch.linspace(-0.4, 0.8, len(pos), dtype=pos.dtype)
    prepared = layer._prepare_force_pairs(pos, cell, top[0], None)
    eye = torch.eye(3, dtype=pos.dtype)
    shear = torch.tensor([[0.3, 0.1, 0.4], [0.1, 0.0, 0.0], [0.4, 0.0, -0.2]], dtype=pos.dtype)

    def energy(positions, lattice, q):
        return _energy(layer, top, positions, lattice, q, prepared).sum()

    def strained(step):
        deformation = eye + step * shear
        return energy(pos @ deformation, cell @ deformation, charges)

    t = torch.zeros((), dtype=pos.dtype, requires_grad=True)
    (slope,) = torch.autograd.grad(strained(t), t)
    h = 1e-5
    torch.testing.assert_close(slope, (strained(h) - strained(-h)) / (2 * h), atol=2e-10, rtol=2e-10)
    fn = torch.func.grad(energy, argnums=(0, 1, 2))
    compiled = torch.compile(fn, backend="eager", fullgraph=True)
    got = compiled(pos, cell, charges)
    torch.testing.assert_close(got, fn(pos, cell, charges))
    native = Ewald(4.0, 6.23)
    explicit = torch.func.grad(lambda x, c, q: _energy(native, top, x, c, q).sum(), argnums=(0, 1, 2))
    torch.testing.assert_close(got, explicit(pos, cell, charges))


def test_legacy_checkpoint_and_option_type():
    with pytest.raises(ValueError, match="boolean"):
        Ewald(4.0, 7.0, use_fused_ewald="auto")
    layer = Ewald(4.0, 7.0)
    del layer.use_fused_ewald
    assert not layer.use_fused_ewald
    assert layer.state_dict().keys() == Ewald(4.0, 7.0, use_fused_ewald=True).state_dict().keys()


def test_single_cell_force_training_and_prepared_compile():
    from copy import deepcopy
    from enerzyme.models.ff import get_ff_core, build_model

    _, params, defaults = get_ff_core("physnet")
    layers = deepcopy(defaults)
    for layer in layers:
        if layer["name"] == "ElectrostaticEnergy":
            layer.update(
                name="EwaldElectrostaticEnergy", params=dict(cutoff_real=4.0, k_cutoff=6.23, use_fused_ewald=True)
            )
        elif layer["name"] == "Core":
            layer["params"]["num_blocks"] = 1
        elif layer["name"] == "AtomicAffine":
            layer["params"]["shifts"]["Qa"]["values"] = {1: 0.3, 6: -0.6}
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(61)
        model = build_model(
            "physnet", layers, dict(params, dim_embedding=8, num_rbf=8, cutoff_sr=4.0), verbose=0
        ).double()
        with torch.no_grad():
            model.blocks[0].interaction.k2f.weight.normal_(0.0, 0.01)
            model.head.readouts[0].output.weight.normal_(0.0, 0.01)
    ewald = next(layer for layer in model.post_sequence if isinstance(layer, Ewald))
    assert ewald.use_fused_ewald
    x, cell, (b, i, j, shift) = _batch("cpu", torch.double)
    mask = b[i] == 0
    x, cell = x[b == 0], cell[:1]
    data = dict(
        Ra=x.requires_grad_(),
        Za=torch.tensor([1, 6, 6]),
        cell=cell,
        pbc=torch.ones(3, dtype=torch.bool),
        idx_i=i[mask] // 2,
        idx_j=j[mask] // 2,
        offsets=shift[mask] @ cell[0],
        N=[len(x)],
        batch_seg=torch.zeros(len(x), dtype=torch.long),
        Q=x.new_zeros(1),
    )

    def run(target):
        model.zero_grad(set_to_none=True)
        y = target(data)
        y["Fa"].square().sum().backward()
        assert y["Fa"].abs().max() > 1.0e-6
        return y["E"], y["Fa"], {k: p.grad for k, p in model.named_parameters()}

    actual = run(model)
    ewald.use_fused_ewald = False
    expected = run(model)
    torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)
    ewald.use_fused_ewald = True
    torch.testing.assert_close(run(torch.compile(model, backend="eager")), expected, atol=1e-10, rtol=1e-10)


def test_single_cell_still_checks_membership_and_periodicity():
    layer = Ewald(4.0, 6.2, use_fused_ewald=True)
    x = torch.ones(1, 3)
    cell = torch.eye(3)
    with pytest.raises(ValueError, match="batch_seg"):
        layer._prepare_force_pairs(x, cell, torch.tensor([1]), None)
    with pytest.raises(ValueError, match="all three"):
        layer._prepare_force_pairs(x, cell, None, torch.tensor([True, True, False]))


def test_phase_forward_mode_and_higher_derivatives():
    x = torch.tensor([[0.3, -0.2, 1.4], [0.8, 0.2, -0.1]], dtype=torch.double, requires_grad=True)
    q = torch.tensor([[0.4, 0.5], [0.1, -0.6]], dtype=x.dtype)
    k = torch.tensor([[0.5, 0.2, 0.1], [0.1, -0.3, 0.03]], dtype=x.dtype)

    def derivatives(fused):
        layer = Ewald(4.0, 6.2, use_fused_ewald=fused)

        def energy(z):
            return layer._reciprocal_graph(z, q, z.new_tensor(42.0), k).sum()

        primal, tangent = torch.func.jvp(energy, (x,), (torch.sin(x),))
        third = torch.func.jacrev(torch.func.hessian(energy))(x)
        return primal, tangent, third

    torch.testing.assert_close(derivatives(True), derivatives(False), atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("device", DEVICES)
def test_external_double_charges_with_single_precision_positions(device):
    pos, cell, (seg, i, j, shift) = _batch(device, torch.float32)
    selected = seg[i] == 0
    x, c = pos[seg == 0], cell[0]
    i, j = i[selected] // 2, j[selected] // 2
    d = (x[j] + shift[selected] @ c - x[i]).norm(dim=-1)
    q = torch.tensor([0.7, -0.25, -0.45], device=device, dtype=torch.double)
    layer = Ewald(4.0, 6.23, use_fused_ewald=True)

    def energy(charges):
        return layer.get_E_ele_a(x, charges, i, j, d, cell=c)

    scale = 1 + 2**-30
    result = energy(q * scale)
    assert result.dtype == torch.double
    torch.testing.assert_close(result, energy(q) * scale**2, atol=2e-13, rtol=2e-13)
