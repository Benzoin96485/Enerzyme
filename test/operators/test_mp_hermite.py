"""Distance derivatives, table layout and element ordering for frozen radial filters."""

import math
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from enerzyme.models.esen.uma_radial import radial_table
from enerzyme.models.mp.basis.hermite import hermite_coefficients, hermite_values
from enerzyme.models.mp.basis.radial import GaussianSmearing
from enerzyme.models.mp.nn.radial_mlp import RadialMLP
from enerzyme.models.so3krates.tauri_tables import build_attention_tables, radial_values


def test_hermite_radial_endpoint_values_and_derivatives():
    grid = torch.arange(5, dtype=torch.float64) / 4
    samples = torch.stack((grid ** 3, 1 - grid.square()), dim=-1)
    slopes = torch.stack((3 * grid.square(), -2 * grid), dim=-1)
    table = hermite_coefficients(samples, slopes, 0.25)
    assert table.shape == (4, 4, 2) and table.is_contiguous()
    r = grid.new_tensor([-0.01, 0., 0.123, 0.25, 0.85, 1., 1.01], requires_grad=True)
    values = radial_values(r, table, 0.25)
    torch.testing.assert_close(values, torch.stack((r ** 3, 1 - r.square()), dim=-1))
    derivative = torch.autograd.grad(values.sum(), r, create_graph=True)[0]
    torch.testing.assert_close(derivative, 3 * r.square() - 2 * r)
    torch.testing.assert_close(torch.autograd.grad(derivative.sum(), r)[0], 6 * r - 2)
    assert radial_values(r[:0], table, 0.25).shape == (0, 2)


def test_hermite_fits_before_casting_and_checks_grid():
    # The two samples would round to the same number in FP32.
    samples = torch.tensor([[2**26], [2**26 + 1]], dtype=torch.float64)
    slopes = torch.full_like(samples, 2.)
    table = hermite_coefficients(samples, slopes, 0.5, torch.float32)
    torch.testing.assert_close(table[0, :, 0], torch.tensor([2**26, 1., 0., 0.], dtype=torch.float32))
    with pytest.raises(ValueError, match="knots"):
        hermite_coefficients(samples, slopes[:1], 0.5)
    with pytest.raises(ValueError, match="spacing"):
        hermite_coefficients(samples, slopes, 0.)


def test_uma_table_matches_direct_radial_and_force_for_each_ordered_pair():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(4)
        embed = SimpleNamespace(
            sphere=nn.Embedding(9, 2), basis=GaussianSmearing(0., 6., 8, 2.),
            source=nn.Embedding(9, 2), target=nn.Embedding(9, 2),
        )
        radial = RadialMLP([12, 8, 3], use_layer_norm=False)
    elements = torch.tensor([1, 8])
    table = radial_table(radial, embed, elements, intervals=128)
    assert table.shape == (4, 128, 4, 3) and table.dtype == torch.float32
    assert table.is_contiguous() and not table.requires_grad
    r = torch.tensor([0., 0.123, 2.34, 6.], dtype=embed.sphere.weight.dtype, requires_grad=True)
    pair = torch.arange(4)
    a, b = embed.source(elements[pair // 2]), embed.target(elements[pair % 2])
    expected = radial(torch.cat((embed.basis(r), a, b), -1))
    actual = hermite_values(r, table, 6. / 128, pair)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(torch.autograd.grad(actual.sum(), r)[0],
                               torch.autograd.grad(expected.sum(), r)[0], atol=1e-6, rtol=1e-5)


def test_tauri_pair_attention_and_radial_tables_match_direct_filters():
    from enerzyme.models.so3krates.interaction import EuclideanAttentionBlock, FilterNet

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(11)
        degrees = (1, 2, 3, 4)
        filters = [FilterNet(degrees, 32, 8) for _ in range(2)]
        for filt in filters:
            filt.mlp_rbf = nn.Sequential(nn.Linear(32, 8), nn.SiLU(), nn.Linear(8, 8))
        block = EuclideanAttentionBlock(
            degrees, 4, 8, *filters, avg_num_neighbors=2, invariant_dtype=torch.float64
        ).double()
        x = torch.randn(2, 8, dtype=torch.float64)
        harmonics = torch.randn(6, 24, dtype=torch.float64)
    z, types = torch.tensor([1, 8, 1]), torch.tensor([0, 1, 0])
    model = SimpleNamespace(
        initial_features=lambda *_: x[types], resid_lambdas=[1.], x0_lambdas=[0.],
        layers=[SimpleNamespace(attention=block)] * 2, cutoff=4.5, k=torch.arange(32),
        log_binomial=x.new_tensor([math.log(math.comb(31, j)) for j in range(32)]),
    )
    table = build_attention_tables(model, z, 0, 0, torch._neg_view(-torch.arange(2)), types)
    r = x.new_tensor([.85, .95, 1.1, 1.25, 2.34, 4.5], requires_grad=True)
    t = torch.exp(-0.944863062918464 * r[:, None])
    basis = model.log_binomial.exp() * t**model.k * (1 - t)**(31 - model.k)
    send, recv = (~torch.eye(3, dtype=torch.bool)).nonzero().T
    cutoff = (1 - r / model.cutoff).square()
    expected = block(x[types], x.new_zeros(3, 24), basis, send, recv, harmonics, cutoff)
    expected += (torch.cat([f.mlp_rbf(basis) for f in filters], -1),)
    lazy = torch._neg_view(-send), torch._neg_view(-recv)
    actual = table.messages(r, *lazy, harmonics, cutoff)
    actual += (radial_values(r, table.radial[0], table.spacing),)
    torch.testing.assert_close(actual, expected, atol=1e-8, rtol=0)
    observed = torch.autograd.grad(sum(v.sum() for v in actual), r, retain_graph=True)[0]
    reference = torch.autograd.grad(sum(v.sum() for v in expected), r)[0]
    torch.testing.assert_close(observed, reference, atol=2e-6, rtol=0)
    ev = torch.arange(72, dtype=x.dtype).reshape(3, 24) / 100
    torch.testing.assert_close(block(x[types], ev, basis, *lazy, harmonics, cutoff),
                               block(x[types], ev, basis, send, recv, harmonics, cutoff))
