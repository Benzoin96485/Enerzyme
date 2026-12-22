"""Scalar ERoPE, continuous angular averaging and live source checks."""

import pytest
import torch

from enerzyme import certify
from enerzyme.models.mp.nonlocal_ import EuclideanAttentionAggregate, isotropic_efa_aggregate
from .test_efa_aggregate import _derivatives
from ..bindings.test_recipe_spherical_binding import _pair


def test_converged_quadrature_and_analytic_average_agree_with_mixed_gradients():
    rng = torch.Generator().manual_seed(23)
    q, k, v, pos = [torch.randn(6, width, generator=rng, dtype=torch.double, requires_grad=True)
                    for width in (6, 6, 4, 3)]
    # Keep the largest phase small enough to use 146 directions as a control.
    finite = EuclideanAttentionAggregate(6, max_frequency=4.).double()
    radial = EuclideanAttentionAggregate(6, integration="isotropic").double()
    radial.load_state_dict(finite.state_dict(), strict=True)
    assert radial._grid_u.numel() == radial._grid_w.numel() == 0
    batch = torch.tensor([2, 0, 2, 2, 0, 0])
    expected = finite(q, k, v, pos, batch, 4)
    observed = torch.compile(radial, backend="eager", fullgraph=True)(q, k, v, pos, batch, 4)
    torch.testing.assert_close(_derivatives(observed, pos, (q, k, v)), _derivatives(expected, pos, (q, k, v)),
                               atol=2e-11, rtol=2e-11)


def test_coincident_sites_and_signed_trainable_frequencies():
    rng = torch.Generator().manual_seed(567)
    q, k, v = [torch.randn(3, width, generator=rng, dtype=torch.double, requires_grad=True) for width in (4, 4, 2)]
    pos = torch.tensor([[.1, 0, 0], [.1, 0, 0], [.5, 3., -.1]], dtype=torch.double, requires_grad=True)
    freq = torch.tensor([0., -.7], dtype=torch.double, requires_grad=True)
    batch = torch.zeros(3, dtype=torch.long)

    def run(*args):
        return isotropic_efa_aggregate(*args, batch)

    args = (q, k, v, pos, freq)
    assert torch.autograd.gradcheck(run, args)
    assert torch.autograd.gradgradcheck(run, args)
    empty = isotropic_efa_aggregate(q[:0], k[:0], v[:0], pos[:0], freq, batch[:0])
    assert empty.shape == (0, 2)
    assert all(g.count_nonzero() == 0 for g in torch.autograd.grad(empty.sum(), args))


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_unequal_graphs_crossing_tiles_with_independent_reflections_and_translations(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    rng = torch.Generator().manual_seed(105)
    q, k, v, pos = [torch.randn(133, width, generator=rng, dtype=torch.double).to(device) for width in (6, 6, 3, 3)]
    batch = torch.arange(len(q), device=device) % 3
    order = torch.randperm(len(q), generator=rng).to(device)
    aggregate = EuclideanAttentionAggregate(6, integration="isotropic").to(device).double()
    expected = torch.zeros_like(v)
    for component in range(3):
        mask = batch == component
        expected[mask] = aggregate(q[mask], k[mask], v[mask], pos[mask], batch[mask])
    moved = pos.clone()
    moved[batch == 2, 1] *= -1
    moved[batch == 0] += 30
    actual = aggregate(q[order], k[order], v[order], moved[order], batch[order])
    torch.testing.assert_close(actual, expected[order], atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("name", ["efa", "so3lr_efa"])
def test_isotropic_presets_and_live_frequency_guard(name):
    for model in _pair(name, era_integration="isotropic"):
        assert certify(model.eval(), symmetry="E(3)", permutation=True).status == "certified"
    for model in _pair(name, era_max_frequency=0.):
        assert certify(model.eval()).status == "certified"
        # A different checkpoint may contain nonzero frequencies with the same shape.
        model.blocks[1].nonlocal_update.efa.frequencies[0] = .3
        assert certify(model).status != "certified"
    with pytest.raises(ValueError, match="integration"):
        _pair(name, era_integration="unknown")


def test_live_isotropic_rigorous_projection_and_branch_guard():
    flint = pytest.importorskip("flint")
    from enerzyme.certification._orbit.jets import balls
    from enerzyme.certification._orbit.plane_wave import _sinc_phase

    with flint.ctx.workprec(160), pytest.raises(ValueError, match="branch"):
        _sinc_phase(balls(torch.tensor([[0., 0., 0.], [1., 0., 0.]]).numpy()), [flint.arb(1)], 0, 1)

    m = _pair("efa", era_integration="isotropic")[1].eval()
    data = dict(Za=[6, 1], Ra=[[.05, .12, .13], [1.1, .2, .5]])
    r = certify(m, data, method="rigorous", tolerance=dict(E=1e-5, Fa=1e-5))
    assert r.status == "certified", r.summary()
    m.blocks[1].nonlocal_update.efa.integration = "lebedev"
    assert certify(m).status != "certified"
