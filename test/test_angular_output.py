"""Independent harmonic, mixed derivative and reverse controls."""

import numpy as np
import pytest
import torch

flint = pytest.importorskip("flint")


def test_signed_gram_and_mixed_kernel_match_cartesian_quadrupoles():
    from scripts.rotation_orbit.angular_output import Wave, _direction, _group
    from scripts.rotation_orbit.jets import balls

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
    from scripts.rotation_orbit.angular_output import Wave, output_bounds
    from scripts.rotation_orbit.jets import Jet, balls, zeros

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


def test_shared_nonlinear_remainder_cancels_before_norm():
    from scripts.rotation_orbit.angular_output import reverse_remainder
    from scripts.rotation_orbit.jets import Jet, Linear, Source, activate, balls, cat, multiply

    with flint.ctx.workprec(160):
        arb = flint.arb
        source = Source(arb(.02), arb(.03))
        x = Jet(balls([[.5], [1.]]), source.r, source.g).track(
            {source: balls([[1.], [0.]])}, arb(0), arb(0))
        a = activate(multiply(x, x))
        y = Linear(balls([[1., -1.]]))(cat([a, a]))
        assert y.rem.r > 0 and y.rem.g > 0
        assert reverse_remainder(y) == (0, 0)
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
    from scripts.rotation_orbit.jets import balls, dual_product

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
    from scripts.rotation_orbit.angular_output import output_bounds
    from scripts.rotation_orbit.compiled import evaluate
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
