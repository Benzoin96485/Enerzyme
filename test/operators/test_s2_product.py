"""S² product, non-contiguous channel slices and differentiable adjoints."""

import pytest
import torch

from enerzyme.models.mp.equivariant.s2.grid import SO3Grid
from enerzyme.models.mp.equivariant.s2.product import grid_product


def derivatives(x, grid, probe, optimize):
    y = grid_product(x, grid, optimize=optimize)
    g = torch.autograd.grad(y.square().mean(1).sum(), x, create_graph=True)[0]
    h = torch.autograd.grad(g, x, probe)[0]
    return y, g, h


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA kernel")
@pytest.mark.parametrize(
    "lmax,mmax,resolution,channels", [(2, 2, [8, 8], 64), (3, 1, [8, 5], 37), (3, 3, [8, 8], 16)]
)
def test_grid_product_cuda(lmax, mmax, resolution, channels):
    pytest.importorskip("triton")
    from enerzyme.models.mp.equivariant.s2._product_cuda import fused_product

    grid = SO3Grid(lmax, mmax, resolution_list=resolution, use_m_primary=True).cuda()
    gen = torch.Generator(device="cuda").manual_seed(44)
    x = torch.randn(261, grid.n_coeff, channels * 2 + 1, generator=gen, device="cuda")[:, :, 1:].requires_grad_()
    probe = torch.randn(x.shape, generator=gen, device="cuda")
    if channels == 37:
        x, probe = x._neg_view(), probe._neg_view()
    assert fused_product(x, grid) is not None
    actual = derivatives(x, grid, probe, True)
    expected = derivatives(x, grid, probe, False)
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-5)
    # A zero stride on the upstream gradient must work too.
    dy = torch.autograd.grad(fused_product(x, grid).sum(), x)[0]
    ref = torch.autograd.grad(grid_product(x, grid, optimize=False).sum(), x)[0]
    torch.testing.assert_close(dy, ref, rtol=2e-5, atol=2e-5)
    assert fused_product(x.double(), grid) is None


def test_grid_product_cpu_and_empty():
    grid = SO3Grid(2, 1, resolution_list=[8, 6], use_m_primary=True).double()
    for rows in (0, 19):
        x = torch.randn(rows, grid.n_coeff, 12, dtype=torch.double, requires_grad=True)
        a, b = grid.to_grid(x).chunk(2, -1)
        torch.testing.assert_close(grid_product(x, grid), grid.from_grid(a * b))


def test_fused_grid_opt_in_preserves_native_state():
    from enerzyme.models.presets.so2 import equiformer_v3

    options = dict(dim_embedding=16, num_rbf=8, num_layers=1, attn_grid_resolution=[8, 8])
    default = equiformer_v3(**options)
    fused = equiformer_v3(**options, use_fused_grid=True)
    fused.load_state_dict(default.state_dict(), strict=True)
    a, b = (model.blocks[0].module.ga.act for model in (default, fused))
    assert b.optimize_grid and not a.optimize_grid
    inputs = torch.randn(20, 9, 128)
    scalars = torch.randn(20, 192)
    torch.testing.assert_close(b(inputs, scalars), a(inputs, scalars))
