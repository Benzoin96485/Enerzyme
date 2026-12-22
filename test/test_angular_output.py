"""Independent harmonic, mixed derivative and reverse controls."""

import numpy as np
import pytest
import torch

flint = pytest.importorskip("flint")


def test_reference_anisotropy_keeps_lengths_both_endpoints_and_coefficients():
    from enerzyme.certification._orbit.jets import balls
    from enerzyme.certification._orbit.plane_wave import _reference_polynomial

    rng = torch.Generator().manual_seed(18)
    x = torch.randn(3, 3, generator=rng, dtype=torch.double)
    u = torch.tensor([[0., 0., 0.], [0., 1.2, 0.], [2., 0., .3]], dtype=torch.double)
    w = torch.tensor([.4, -.2, .8], dtype=torch.double)
    coeff = torch.randn(4, 10, generator=rng, dtype=torch.double)

    def actual(y):
        d = y[0]-y[2]
        dot, square = u @ d, u.square().sum(-1)*d.square().sum()
        modes = torch.stack([dot, dot**2-square/3, dot**3, dot**4-square**2/5])
        return (coeff[:, 0]+coeff[:, 1:] @ (y-x).flatten()) @ (modes @ w)

    with flint.ctx.workprec(192):
        a = {n+1: balls(row.numpy()) for n, row in enumerate(coeff)}
        r, g = _reference_polynomial(a, balls((x[0]-x[2]).numpy()), balls(u.numpy()), balls(w.numpy()), 2, 0)
    assert float(r) == pytest.approx(abs(float(actual(x))), rel=1.e-13)
    assert float(g) == pytest.approx(float(torch.autograd.functional.jacobian(actual, x).norm()), rel=1.e-13)


def test_frequency_specific_mixed_phase_includes_perturbations_of_both_legs():
    from enerzyme.certification._orbit.jets import Jet, balls, norm
    from enerzyme.certification._orbit.plane_wave import _mixed_phase, _rotate, head_dot

    rng = np.random.default_rng(17)
    with flint.ctx.workprec(192):
        a, b, da, db = [balls(rng.normal(size=(7, 6))) for _ in range(4)]
        phase = Jet(balls(rng.normal(size=(7, 3, 2))*np.array([0., .2, 3.])[:, None]))
        errors = [(norm(phase.v[h]), norm(phase.j[:, h])) for h in range(3)]
        x, y = [Jet(t, norm(dt[0]), norm(dt[1:])) for t, dt in ((a, da), (b, db))]
        r, g = _mixed_phase(x, y, errors)
        delta = head_dot(Jet(a+da), _rotate(phase, Jet(b+db)), 1).a - head_dot(Jet(a), _rotate(phase, Jet(b)), 1).a
        assert norm(delta[0]) <= r and norm(delta[1:]) <= g
        assert _mixed_phase(x, y, [errors[0]]*3) == (0, 0)


def test_signed_gram_and_mixed_kernel_match_cartesian_quadrupoles():
    from enerzyme.certification._orbit.angular_output import Wave, _direction, _group
    from enerzyme.certification._orbit.jets import balls

    gen = torch.Generator().manual_seed(51)
    x = torch.randn(4, 3, dtype=torch.double, generator=gen)
    edges = [(0, 2), (2, 0), (1, 2), (0, 3)]
    coeff = torch.randn(len(edges), 13, dtype=torch.double, generator=gen)

    def quadrupoles(y):
        out = 0.
        for (i, j), row in zip(edges, coeff, strict=True):
            d = y[j]-y[i]
            q = torch.outer(d, d)-torch.eye(3, dtype=d.dtype)*d.square().sum()/3
            out = out + q*(row[0]+row[1:] @ (y-x).flatten())
        return out*(1.5**.5)

    with flint.ctx.workprec(192):
        arb = flint.arb
        group = []
        for (i, j), row in zip(edges, coeff, strict=True):
            wave = Wave(arb(10), arb(10), (), {(2, 2): arb(1)}, i, j, balls((x[j]-x[i]).numpy()),
                        {2: balls([1]+[0]*12)}, (arb(0), arb(0)))
            group.append((wave, balls(row.numpy()), _direction(wave, 12)))
        value, gradient = _group(group)
    expected = torch.autograd.functional.jacobian(quadrupoles, x)
    assert float(value) == pytest.approx(float(2*quadrupoles(x).norm()), rel=1.e-13)
    assert float(gradient) == pytest.approx(float(2*expected.norm()), rel=1.e-13)


def test_odd_reverse_edges_cancel_only_for_a_common_table():
    from enerzyme.certification._orbit.angular_output import Wave, output_bounds
    from enerzyme.certification._orbit.jets import Jet, balls, zeros

    with flint.ctx.workprec(192):
        arb = flint.arb
        unit = balls([1]+[0]*6)
        terms = {}
        for i in range(2):
            d = balls([1, 2, 3])*(1-2*i)
            source = Wave(arb(20), arb(20), (1,), {(1, 1): arb(1)}, i, 1-i, d, {1: unit}, (arb(0), arb(0)))
            terms[source] = unit[:, None]
        out = Jet(zeros((7, 1)), arb(40), arb(40)).track(terms, arb(0), arb(0))
        shared = output_bounds(out)
        assert shared["value"] < 1.e-25 and shared["jacobian"] < 1.e-25
        source.table = (2,)
        different = output_bounds(out)
        assert different["value"] > 10 and different["jacobian"] > 5
        source.d = zeros((3,))
        assert output_bounds(out)["tables"] == 1


@pytest.mark.parametrize("sigmoid", [False, True])
def test_saturated_slope_still_encloses_a_large_moving_perturbation(sigmoid):
    from enerzyme.certification._orbit.jets import Jet, activate, balls, dual_product, norm

    rng = np.random.default_rng(815)
    with flint.ctx.workprec(192):
        a = balls(rng.normal(size=(4, 5)))
        z = balls(rng.normal(size=a.shape))
        delta = balls(100*rng.normal(size=a.shape))
        x = Jet(a, norm(delta[0]), norm(delta[1:])).connect((), None, injection=lambda *_: (0, 0))
        out = activate(x, sigmoid=sigmoid)
        diff = activate(Jet(a+delta), sigmoid=sigmoid).a - out.a
        w, = out.variation.pullback(z)
        residual = (dual_product(z, diff)-dual_product(w, delta)).sum(-1)
        r, g = out.variation.local(z)
        assert abs(residual[0]) <= r <= 2*norm(z[0])*x.r
        assert norm(residual[1:]) <= g


def test_shared_nonlinear_remainder_cancels_before_norm():
    from enerzyme.certification._orbit.angular_output import reverse_remainder
    from enerzyme.certification._orbit.jets import Jet, Linear, Source, activate, balls, cat, multiply
    from enerzyme.certification._orbit.plane_wave import _scalar_remainder

    with flint.ctx.workprec(160):
        arb = flint.arb
        source = Source(arb(.02), arb(.03))
        x = Jet(balls([[.5], [1.]]), source.r, source.g).track(
            {source: balls([[1.], [0.]])}, arb(0), arb(0))
        a = activate(multiply(x, x))
        y = Linear(balls([[1., -1.]]))(cat([a, a]))
        assert y.rem.r > 0 and y.rem.g > 0
        assert reverse_remainder(y) == (0, 0)
        tight = _scalar_remainder(y)
        assert tight.rem.r == tight.rem.g == 0
        assert tight.terms.keys() == y.terms.keys() and tight.variation.parents == y.variation.parents
        r, g = reverse_remainder(a)
        for f in (-.01, .01):
            for j in (-.02, .02):
                t = Jet(x.a + balls([[f], [j]]))
                live = activate(multiply(t, t))
                c = a.terms[source]
                assert abs((live.v-a.v-c[0]*f)[0]) <= r
                assert abs((live.j-a.j-c[1:]*f-c[:1]*j)[0, 0]) <= g


def _check_pullbacks(result):
    """The transpose identity must hold also for the coordinate derivative."""
    from enerzyme.certification._orbit.jets import balls, dual_product

    seen = set()
    rng = np.random.default_rng(12)

    def visit(node):
        if id(node) in seen or node.variation is None or not node.variation.parents:
            return
        seen.add(id(node))
        info = node.variation
        z = balls(rng.normal(size=node.a.shape))
        back = tuple(info.pullback(z))
        keys = set().union(*(p.terms for p in info.parents))
        for source in keys:
            lhs = dual_product(z, node.terms[source]).reshape(len(z), -1).sum(-1)
            rhs = sum(dual_product(b, p.terms[source]).reshape(len(z), -1).sum(-1)
                      for p, b in zip(info.parents, back, strict=True) if source in p.terms)
            assert all(a.overlaps(b) for a, b in zip(lhs, rhs, strict=True))
        for parent in info.parents:
            visit(parent)

    visit(result)
    assert len(seen) > 60


def test_all_live_wave_pullbacks_and_output_budget():
    from scripts.rotation_orbit.__main__ import build_recipe_model, example
    from enerzyme.certification._orbit.angular_output import output_bounds
    from enerzyme.certification._orbit.compiled import evaluate
    from scripts.rotation_orbit.directions import EFA, excite, variant

    model = build_recipe_model(EFA)
    excite(model, .01)
    model = variant(model, 26)
    with flint.ctx.workprec(160):
        out = evaluate(model, example("image"))
        _check_pullbacks(out)
        result = output_bounds(out)
        assert result["waves"] == 4 and result["tables"] == 1
        assert result["reverse_jacobian"] < 2*out.rem.g
        assert result["jacobian"] < out.g
