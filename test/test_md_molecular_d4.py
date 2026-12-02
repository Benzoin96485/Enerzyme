"""Per-atom D4 energies and first derivatives on a short-range ASE graph."""
import pytest
import torch
from torch.nn import functional as F

from enerzyme.models.layers.dispersion import GrimmeD4EnergyLayer
from enerzyme.models.layers.dispersion import molecular_d4


@pytest.mark.parametrize("cutoff", [None, 3.5])
@pytest.mark.parametrize("shape", [(), (1,), (3,)])
def test_molecular_d4_matches_directed_pairs_and_member_charges(cutoff, shape, monkeypatch):
    monkeypatch.setattr(molecular_d4, "molecular_block_rows", lambda *args, **kwargs: 2)
    torch.manual_seed(1)
    n = 8
    layer = GrimmeD4EnergyLayer(cutoff=cutoff).double().eval()
    r = torch.randn(n, 3, dtype=torch.float64, requires_grad=True)
    z = torch.tensor([1, 6, 7, 8, 16, 1, 8, 6])
    q = (torch.randn(n, *shape, dtype=torch.float64) * .2).requires_grad_()
    i, j = torch.where(~torch.eye(n, dtype=torch.bool))
    distance = F.pairwise_distance(r[i], r[j], eps=1e-15)
    empty = i[:0]
    actual = layer.get_E_disp_a(z, q, distance[:0], empty, empty, r, True)
    explicit = layer.get_E_disp_a(z, q, distance, i, j)
    if shape == (3,):
        reference = torch.stack([layer.get_E_disp_a(z, member, distance, i, j)
                                 for member in q.unbind(1)], dim=1)
        torch.testing.assert_close(explicit, reference)
    else:
        reference = explicit
        assert reference.shape == (n,)
    upstream = torch.randn_like(reference)
    inputs = (r, q, layer._a1, layer._a2, layer._s8, layer._scaleq)
    expected_grad = torch.autograd.grad(reference, inputs, upstream, retain_graph=True)
    received_grad = torch.autograd.grad(actual, inputs, upstream)
    torch.testing.assert_close(actual, reference, rtol=1e-10, atol=1e-13)
    for received, expected in zip(received_grad, expected_grad):
        torch.testing.assert_close(received, expected, rtol=1e-9, atol=2e-12)


@pytest.mark.parametrize("n", [0, 1])
def test_molecular_d4_isolated_or_empty(n):
    layer = GrimmeD4EnergyLayer().double().eval()
    r = torch.zeros(n, 3, dtype=torch.float64, requires_grad=True)
    z = torch.ones(n, dtype=torch.long)
    q = torch.zeros(n, 1, dtype=torch.float64, requires_grad=True)
    i = z[:0]
    energy = layer.get_E_disp_a(z, q, r[:, 0][:0], i, i, r, True)
    assert energy.shape == (n,)
    assert not energy.count_nonzero()
    for grad in torch.autograd.grad(energy.sum(), (r, q)):
        assert not grad.count_nonzero()


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_molecular_d4_fp32_pair_contractions(monkeypatch, device):
    monkeypatch.setattr(molecular_d4, "molecular_block_rows", lambda *args, **kwargs: 3)
    gen = torch.Generator(device=device).manual_seed(31)
    layer = GrimmeD4EnergyLayer().to(device=device, dtype=torch.float32).eval()
    z = torch.tensor([1, 1, 8, 6, 6, 8, 16, 7], device=device)
    r = torch.randn(len(z), 3, generator=gen, device=device, requires_grad=True)
    q = torch.randn(len(z), generator=gen, device=device, requires_grad=True)
    i, j = torch.where(~torch.eye(len(z), device=device, dtype=torch.bool))
    d = F.pairwise_distance(r[i], r[j], eps=1e-15)
    reference = layer.get_E_disp_a(z, q, d, i, j)
    old = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("high")
        result = layer.get_E_disp_a(z, q, d[:0], i[:0], j[:0], r, True)
        torch.testing.assert_close(result, reference, rtol=2e-5, atol=1e-8)
        for actual, expected in zip(torch.autograd.grad(result.sum(), (r, q)),
                                    torch.autograd.grad(reference.sum(), (r, q))):
            torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-7)
    finally:
        torch.set_float32_matmul_precision(old)


def test_molecular_d4_requires_eval_and_coordinates():
    layer = GrimmeD4EnergyLayer()
    z = torch.ones(2, dtype=torch.long)
    q = torch.zeros(2)
    r = torch.zeros(2, 3)
    i = z[:0]
    with pytest.raises(ValueError, match="evaluation mode"):
        layer.get_E_disp_a(z, q, q[:0], i, i, r, True)
    with pytest.raises(ValueError, match="coordinates"):
        layer.eval().get_E_disp_a(z, q, q[:0], i, i, None, True)
