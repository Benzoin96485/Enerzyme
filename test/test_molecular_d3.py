import pytest
import torch

from enerzyme.models.layers.dispersion import grimme_d3


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("cutoff", [None, 4.0])
def test_molecular_d3_matches_full_pairs_including_coordination(monkeypatch, device, dtype, cutoff):
    # Force several uneven row blocks even on a small fixture. Apply
    # different weights to the atomic energies to catch endpoint swaps.
    monkeypatch.setattr(grimme_d3, "molecular_block_rows", lambda *args, **kwargs: 3)
    layer = grimme_d3.GrimmeD3EnergyLayer(cutoff_lr=cutoff, Hartree_in_E=27.21).to(device=device, dtype=dtype).eval()
    generator = torch.Generator().manual_seed(7915)
    coords = torch.randn(11, 3, dtype=dtype, generator=generator).to(device).requires_grad_()
    numbers = torch.tensor([8, 6, 6, 1, 1, 7, 16, 1, 8, 1, 6], device=device)
    rows, cols = (~torch.eye(len(numbers), dtype=torch.bool, device=device)).nonzero(as_tuple=True)
    distance = torch.nn.functional.pairwise_distance(coords[rows], coords[cols], eps=1e-15)
    weights = torch.randn(11, dtype=dtype, generator=generator).to(device)
    explicit = layer.get_E_disp_a(numbers, distance, rows, cols)
    molecular = layer.get_E_disp_a(numbers, distance[:0], rows[:0], cols[:0], coords, True)
    leaves = (coords, layer.d3_rcov, layer.d3_c6ab, layer.d3_r2r4)
    exact = torch.autograd.grad(explicit, leaves, weights)
    got = torch.autograd.grad(molecular, leaves, weights)
    atol = 2e-6 if dtype == torch.float32 else 2e-12
    torch.testing.assert_close(molecular, explicit, atol=atol, rtol=atol)
    for result, reference in zip(got, exact):
        torch.testing.assert_close(result, reference, atol=atol, rtol=atol)


def test_molecular_d3_isolated_and_train_guard():
    layer = grimme_d3.GrimmeD3EnergyLayer().double().eval()
    coords = torch.randn(1, 3, dtype=torch.float64, requires_grad=True)
    numbers = torch.tensor([8])
    idx = numbers[:0]
    energy = layer.get_E_disp_a(numbers, coords.new_empty(0), idx, idx, coords, True)
    torch.testing.assert_close(energy, coords.new_zeros(1))
    torch.testing.assert_close(torch.autograd.grad(energy.sum(), coords)[0], torch.zeros_like(coords))
    with pytest.raises(ValueError, match="eval mode"):
        layer.train().get_E_disp_a(numbers, coords.new_empty(0), idx, idx, coords, True)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("deform_reference", [False, True])
def test_frozen_d3_uses_table_structure_and_keeps_trained_values(monkeypatch, device, deform_reference):
    monkeypatch.setattr(grimme_d3, "molecular_block_rows", lambda *args, **kwargs: 2)
    layer = grimme_d3.GrimmeD3EnergyLayer(learnable=False).to(device=device, dtype=torch.float64).eval()
    # Checkpoint values can differ even between the two directed element pairs.
    table = layer.d3_c6ab.detach().clone()
    table[6, 8, 0, 1, 0] += 0.8
    if deform_reference:
        table[6, 8, 0, 1, 1] += 0.15
    layer.d3_c6ab = torch.nn.Parameter(table, requires_grad=False)
    generator = torch.Generator().manual_seed(4901)
    coords = torch.randn(7, 3, dtype=torch.float64, generator=generator).to(device).requires_grad_()
    numbers = torch.tensor([6, 8, 1, 6, 1, 6, 8], device=device)
    cn = torch.arange(7, dtype=coords.dtype, device=device)
    assert (grimme_d3._atomic_interpolation(cn, numbers, table) is None) == deform_reference
    i, j = (~torch.eye(len(numbers), dtype=torch.bool, device=device)).nonzero(as_tuple=True)
    r = torch.nn.functional.pairwise_distance(coords[i], coords[j], eps=1e-15)
    atomic_weights = torch.arange(1, 8, dtype=coords.dtype, device=device)
    ref = layer.get_E_disp_a(numbers, r, i, j)
    actual = layer.get_E_disp_a(numbers, r[:0], i[:0], j[:0], coords, True)
    torch.testing.assert_close(actual, ref, atol=1e-13, rtol=1e-12)
    torch.testing.assert_close(torch.autograd.grad(actual, coords, atomic_weights)[0],
                               torch.autograd.grad(ref, coords, atomic_weights)[0], atol=1e-13, rtol=1e-12)


def test_loading_trained_tables_preserves_other_models_and_factory_defaults():
    source = grimme_d3.GrimmeD3EnergyLayer()
    other = grimme_d3.GrimmeD3EnergyLayer()
    checkpoint = {name: tensor + 0.1 for name, tensor in source.state_dict().items()}
    source.load_state_dict(checkpoint)
    fresh = grimme_d3.GrimmeD3EnergyLayer()
    for name, tensor in source.named_parameters():
        torch.testing.assert_close(tensor, checkpoint[name])
        torch.testing.assert_close(other.get_parameter(name), fresh.get_parameter(name))
        assert tensor.data_ptr() != other.get_parameter(name).data_ptr()
        assert not torch.equal(tensor, fresh.get_parameter(name))
