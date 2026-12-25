"""Analytic controls and a live finite-direction branch through all five blocks."""

import pytest
import torch

from enerzyme.models.mp.nonlocal_.attention import EuclideanAttentionAggregate

flint = pytest.importorskip("flint")


def test_invalid_exit_cannot_partially_change_the_control():
    from scripts.rotation_orbit.__main__ import build_recipe_model
    from scripts.rotation_orbit.directions import EFA, excite

    model = build_recipe_model(EFA)
    with pytest.raises(ValueError, match="residual site"):
        excite(model, .01, site=2)
    excite(model, .01, site=1)
    with pytest.raises(ValueError, match="fresh"):
        excite(model, .01, site=0)
    assert model.blocks[1].fn.op_delta.weight.count_nonzero() == 0
    assert model.blocks[3].fn.op_delta.weight.count_nonzero() > 0


def test_exact_moments_include_signed_weights_and_radii():
    from enerzyme.certification._orbit.plane_wave import defects, moments

    xyz = torch.eye(3, dtype=torch.double)
    grid = torch.cat([xyz, -xyz])
    with flint.ctx.workprec(160):
        # Dyadic weights leave a mass discrepancy but no odd moment.
        rule = moments(grid, torch.ones(6, dtype=torch.double)/6)
        assert 0 < rule[0][2] < rule[0][0] < 1e-15
        assert rule[0][1] == rule[0][3] == 0 and rule[0][4] > 0
        assert defects(rule, flint.arb(0), flint.arb(3)) == (0, 0)
        weights = torch.tensor([1., -1., 0., 0., 0., 0.], dtype=torch.double)
        delta, mass, rho = moments(2*grid, weights)
        assert mass == rho == 2 and delta[0] == 1
        assert abs(float(delta[1]) - 8**.5) < 1e-15


@pytest.mark.parametrize("integration", ["lebedev", "isotropic"])
def test_plane_wave_matches_aggregate_with_both_endpoints(integration):
    from enerzyme.certification._orbit.jets import Jet, balls
    from enerzyme.certification._orbit.plane_wave import PlaneWaves
    from enerzyme.certification._witness import rotations

    rng = torch.Generator().manual_seed(53)
    layer = EuclideanAttentionAggregate(6, lebedev_num=6, max_frequency=8, integration=integration).double()
    if integration == "lebedev":
        layer._grid_w[0] -= .013
        layer._grid_u[3, 2] += .03
    n = 3
    xyz = torch.randn(n, 3, generator=rng, dtype=torch.double)
    features = [torch.randn(n, w, generator=rng, dtype=torch.double) for w in (6, 6, 4)]
    jac = [torch.randn(3*n, *f.shape, generator=rng, dtype=torch.double) for f in features]

    def actual(q):
        def forward(dx):
            xs = [f + torch.einsum("k,kij->ij", dx.flatten(), j) for f, j in zip(features, jac, strict=True)]
            return layer(*xs, (xyz + dx) @ q, torch.zeros(n, dtype=torch.long), 1)

        z = torch.zeros_like(xyz)
        g = torch.autograd.functional.jacobian(forward, z).flatten(2).movedim(-1, 0)
        return torch.cat([forward(z)[None], g])

    with flint.ctx.workprec(160):
        args = [[Jet(balls(torch.cat([f[None], j])[:, k].numpy())) for k in range(n)]
                for f, j in zip(features, jac, strict=True)]
        out = PlaneWaves(balls(xyz.numpy()), layer)(*args)
        base = actual(torch.eye(3, dtype=torch.double))
        for k, row in enumerate(out):
            torch.testing.assert_close(torch.tensor(row.a.astype(float)), base[:, k], atol=1e-12, rtol=1e-12)
        for q in rotations(2):
            d = actual(q) - base
            for k, row in enumerate(out):
                if integration == "isotropic":
                    assert row.r == row.g == 0 and d[:, k].abs().max() < 1e-12
                else:
                    assert 0 < d[0, k].norm() <= float(row.r)
                    assert 0 < d[1:, k].norm() <= float(row.g)


def test_nonlocal_exit_controls():
    from scripts.rotation_orbit.__main__ import build_recipe_model, example
    from scripts.rotation_orbit.directions import EFA, excite, variant
    from scripts.rotation_orbit.resolution import check

    model = build_recipe_model(EFA)
    data = example("image")
    with flint.ctx.workprec(160):
        initial = check(model, data, 1)
        excite(model, .01)
        live = check(model, data, 2)
        coarse = check(variant(model, 6), data, 2)
    for block in ("1.nonlocal0", "3.nonlocal1"):
        assert initial["bounds"][block+".nl"]["jacobian"] > 0
        assert initial["bounds"][block+".delta"]["jacobian"] == 0
        assert live["bounds"][block+".delta"]["jacobian"] > 0
    assert live["bounds"]["energy"]["jacobian"] < 1e-7
    assert live["probe"]["max_force"] < coarse["probe"]["max_force"] <= coarse["bounds"]["energy"]["jacobian"]


def test_reject_anisotropic_contraction():
    from enerzyme.certification._orbit.proof import compiled_reference
    from scripts.rotation_orbit.__main__ import build_recipe_model, example
    from scripts.rotation_orbit.directions import EFA

    model = build_recipe_model(EFA)
    model.blocks[0].fn.op_inv.cg_rep[0] *= 2
    with flint.ctx.workprec(160), pytest.raises(ValueError):
        compiled_reference(model, example("image"), {})
