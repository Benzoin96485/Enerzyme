"""Check the exact tiled AIMNet kernel and its force-inference VJP."""

import pytest
import torch

from enerzyme.models.layers import electrostatics, molecular_coulomb


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("cutoff,reaction_field", [(None, False), (5., False), (5., True)])
def test_tiled_atomic_energies_and_vjp(monkeypatch, device, dtype, cutoff, reaction_field):
    layer = electrostatics.WeightedCoulombEnergyLayer(
        layer_weights=[1., -3.], cutoff=cutoff, reaction_field=reaction_field
    ).eval()
    # Coincident distinct sites, a pair exactly on the cutoff, interleaved
    # molecules, an isolated site, a partial last tile and strided charge data.
    positions = torch.tensor(
        [[0., 0., 0.], [0., 0., 0.], [0., 0., 0.], [2., 1., 0.],
         [5., 0., 0.], [2., 1., 0.], [6., 1., -1.]],
        device=device, dtype=dtype, requires_grad=True,
    )
    charges = torch.linspace(-2., 1., 56, device=device, dtype=dtype).reshape(7, 8)[:, ::2]
    charges.requires_grad_()
    batch = torch.tensor([0, 1, 0, 1, 0, 2, 0], device=device)
    upstream = torch.linspace(-1., 1., 7, device=device, dtype=dtype)
    expected = layer.get_E_coul_a(positions, charges, batch)
    grad_expected = torch.autograd.grad(expected, (positions, charges), upstream)

    monkeypatch.setattr(molecular_coulomb, "molecular_block_rows", lambda *args, **kwargs: 2)
    def explicit_pairs(*args):
        pytest.fail("tiled execution allocated the explicit pair list")
    monkeypatch.setattr(electrostatics, "intramolecular_upper_pairs", explicit_pairs)
    actual = layer.get_E_coul_a(positions, charges, batch, _md_weighted_coulomb=True)
    grad_actual = torch.autograd.grad(actual, (positions, charges), upstream)
    torch.testing.assert_close(actual, expected)
    for grad, reference in zip(grad_actual, grad_expected):
        torch.testing.assert_close(grad, reference)


def test_tiled_mode_preserves_directed_edges_and_training_hessian():
    positions = torch.tensor([[0., 0., 0.], [2., 0., 0.], [4., 0., 0.]], requires_grad=True)
    charges = torch.tensor([1., -.5, 2.])
    layer = electrostatics.WeightedCoulombEnergyLayer(pairs="directed").eval()
    edges = dict(idx_i=torch.tensor([1]), idx_j=torch.tensor([0]), Dij_lr=torch.tensor([3.]))
    torch.testing.assert_close(
        layer.get_E_coul_a(positions, charges, _md_weighted_coulomb=True, **edges),
        layer.get_E_coul_a(positions, charges, **edges),
    )
    layer = electrostatics.WeightedCoulombEnergyLayer().train()
    energy = layer.get_E_coul_a(positions, charges, _md_weighted_coulomb=True)
    gradient, = torch.autograd.grad(energy.sum(), positions, create_graph=True)
    hessian_row, = torch.autograd.grad(gradient[0, 0], positions)
    assert hessian_row.abs().sum() > 0
