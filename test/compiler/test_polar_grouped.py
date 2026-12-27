"""Coordinate derivatives of the receiver/species reduction for published MACE 1-S."""
import os

import pytest
import torch


def device_for_kernel():
    pytest.importorskip("triton")
    if torch.cuda.is_available():
        return "cuda"
    if os.getenv("TRITON_INTERPRET") == "1":
        return "cpu"
    pytest.skip("requires CUDA or the Triton interpreter")


@pytest.mark.parametrize("lengths", [[0, 0, 0, 0], [0, 19, 1, 4, 0, 37]])
def test_species_moments_values_and_vjp(lengths):
    device = device_for_kernel()
    from enerzyme.models.mace.polar_grouped import SpeciesMoments

    n_species = 2
    rng = torch.Generator(device=device).manual_seed(333)
    groups = torch.arange(len(lengths), device=device, dtype=torch.int32).repeat_interleave(
        torch.tensor(lengths, device=device))
    offsets = torch.tensor([0, *lengths], device=device).cumsum(0).int()
    def random(*shape):
        return torch.randn(*shape, generator=rng, device=device, dtype=torch.float64, requires_grad=True)

    h, y = torch._neg_view(random(len(groups), 64)), random(len(groups), 16)
    actual = SpeciesMoments.apply(h, y, groups, offsets, n_species)
    edge = y[:, :, None] * torch.nn.functional.pad(h, (0, 1), value=1)[:, None, :]
    summed = h.new_zeros(len(lengths), 16, 65).index_add(0, groups.long(), edge)
    expected = summed.reshape(-1, n_species, 16, 65).transpose(1, 2).flatten(2)
    torch.testing.assert_close(actual, expected, atol=5e-12, rtol=1e-12)
    grad = random(actual.shape[0], actual.shape[2], actual.shape[1]).transpose(1, 2)
    for a, b in zip(torch.autograd.grad(actual, (h, y), grad), torch.autograd.grad(expected, (h, y), grad)):
        torch.testing.assert_close(a, b, atol=5e-12, rtol=1e-12)


def test_grouped_public_forces():
    device = device_for_kernel()
    from enerzyme.tasks.pretrained import pretrained_calculator

    path = os.getenv("ENERZYME_MACE_POLAR_1S")
    if path is None:
        pytest.skip("set ENERZYME_MACE_POLAR_1S to the converted public checkpoint")
    calc = pretrained_calculator("mace-polar-1-s", path, device=device, atoms_per_block=2)
    pos = torch.tensor([[0., 0., 0.], [0.97, 0.01, -0.1], [-0.2, 0.92, 0.15], [12., 0., 0.]],
                       dtype=torch.float64, device=device, requires_grad=True)
    z = torch.tensor([8, 1, 1, 11], device=device)
    send, recv = calc._short_edges(pos.detach().cpu().numpy(), pos)
    def evaluate(grouped):
        e, q = calc.model(z, pos, send, recv, -1., 1., grouped=grouped)
        return e, q, torch.autograd.grad(e, pos)[0]
    for a, b in zip(evaluate(True), evaluate(False)):
        torch.testing.assert_close(a, b, atol=2e-10, rtol=1e-12)
    original_key = calc.model._cubic_key
    with torch.no_grad():
        calc.model.product.symmetric_contractions.contractions[0].weights[1].add_(0.25)
    for a, b in zip(evaluate(True), evaluate(False)):
        torch.testing.assert_close(a, b, atol=2e-10, rtol=1e-12)
    assert calc.model._cubic_key != original_key


def test_grouped_allocation_failure_retries_direct(monkeypatch):
    from ase import Atoms
    from enerzyme.tasks.pretrained import NativeMolecularCalculator

    calls = []
    class Trial(torch.nn.Module):
        cutoff = 6.

        def forward(self, z, pos, send, recv, charge, spin, *, grouped=False):
            calls.append(grouped)
            if grouped:
                raise torch.cuda.OutOfMemoryError("simulated allocation failure")
            return pos.square().sum(), z.to(pos)

    calc = NativeMolecularCalculator(Trial(), "cpu", torch.float64, False)
    monkeypatch.setattr(calc, "_use_grouped", lambda edges: calc._grouped_failed_edges is None)
    a = Atoms("H2", positions=[[0., 0., 0.], [1., 0., 0.]], calculator=calc)
    for shift in (0., 0.01):
        a.positions[0, 0] += shift
        torch.testing.assert_close(torch.tensor(a.get_forces()), -2 * torch.tensor(a.positions))
    assert calls == [True, False, False]
    assert calc._grouped_failed_edges == 2

    from enerzyme.diagnostics import benchmark_ase

    report = benchmark_ase(calc, a, rounds=1)
    assert report["dtype"] == "float64" and report["skin"] == 0.0


def test_sparse_cubic_and_coordinate_derivative():
    from types import SimpleNamespace
    device = device_for_kernel()
    from enerzyme.models.mace.polar_product import ScalarProduct, product_tables

    rng = torch.Generator().manual_seed(17)
    blocks, weights = [], []
    for degree in (1, 2, 3):
        u = torch.zeros((16,) * degree + (2,), dtype=torch.float64)
        # Include permutations, repeated indices, lower degree terms and zeros.
        u[(1,) * degree + (0,)] = 1.2
        u[(2,) + (1,) * (degree - 1) + (1,)] = 0.4
        u[(1,) * (degree - 1) + (2, 1)] -= 0.7
        blocks.append(u.to(device))
        weights.append(torch.randn(1, 2, 7, dtype=u.dtype, generator=rng).to(device))
    op = SimpleNamespace(weights_max=weights[2], weights=[weights[1], weights[0]],
                         U_tensors=lambda degree: blocks[degree - 1])
    pairs, coeff = product_tables(op)
    x = torch.randn(3, 7, 16, dtype=torch.float64, generator=rng).to(device).requires_grad_()
    result = ScalarProduct.apply(x, pairs, torch._neg_view(-coeff))
    expected = (torch.einsum("ip,pc,bci->bc", blocks[0], weights[0][0], x)
                + torch.einsum("ijp,pc,bci,bcj->bc", blocks[1], weights[1][0], x, x)
                + torch.einsum("ijkp,pc,bci,bcj,bck->bc", blocks[2], weights[2][0], x, x, x))
    g = torch.randn(3, 7, dtype=torch.float64, generator=rng).to(device)
    torch.testing.assert_close(result, expected, atol=2e-13, rtol=1e-13)
    torch.testing.assert_close(torch.autograd.grad(result, x, g)[0], torch.autograd.grad(expected, x, g)[0],
                               atol=2e-13, rtol=1e-13)


def test_grouped_dispatch_requires_frozen_fp64_hopper_and_compact_species(monkeypatch):
    from ase import Atoms
    from enerzyme.tasks import pretrained

    network = torch.nn.Linear(1, 1)
    network.grouped_rows = 512
    calc = pretrained.NativeMolecularCalculator(network, "cpu", torch.float64, False,
                                                grouped_interaction=True)
    calc.atoms = Atoms("HO")
    monkeypatch.setattr(pretrained, "find_spec", lambda name: object())
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (9, 0))
    edges = 200_000
    assert not calc._use_grouped(edges)
    calc.device = torch.device("cuda")
    assert calc._use_grouped(edges)
    assert not calc._use_grouped(10)
    assert not calc._use_grouped(2**25)
    with network.register_forward_hook(lambda *args: None):
        assert not calc._use_grouped(edges)
    network.train()
    assert not calc._use_grouped(edges)
    network.eval().requires_grad_(True)
    assert not calc._use_grouped(edges)
    network.requires_grad_(False)
    calc.atoms = Atoms(numbers=range(1, 10))
    assert not calc._use_grouped(edges)
    calc.atoms = Atoms("HO")
    calc.position_dtype = torch.float32
    assert not calc._use_grouped(edges)
    calc.position_dtype = torch.float64
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (8, 0))
    assert not calc._use_grouped(edges)
