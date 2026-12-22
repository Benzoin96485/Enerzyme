"""Signed Hessian contractions for vector activations and paired gates."""

import numpy as np
import pytest

flint = pytest.importorskip("flint")


@pytest.mark.parametrize("radius", [1e-6, .1, 1., 4.])
@pytest.mark.parametrize("gated", [True, False])
def test_joint_second_order_terms_include_input_and_dual_derivatives(radius, gated):
    from enerzyme.certification._orbit.affine import joint_remainder
    from enerzyme.certification._orbit.jets import Jet, Linear, activate, balls, dual_product, norm
    from enerzyme.certification._orbit.network import swiglu

    rng = np.random.default_rng(17)
    size = 18 if gated else 6
    with flint.ctx.workprec(192):
        for _ in range(6):
            layer = Linear(balls(rng.normal(size=(size, 4))), balls(rng.normal(size=size)))
            u = balls(rng.normal(size=(7, 4)))
            du = balls(rng.normal(size=u.shape)*radius)
            x = Jet(u, norm(du[0]), norm(du[1:])).connect((), None, injection=lambda *_: (0, 0))
            y = layer(x)
            z = balls(rng.normal(size=(len(u), 6)))

            def fn(a):
                return swiglu(a, 6) if gated else activate(a)

            out = fn(y)
            alt = fn(layer(Jet(u+du)))
            delta = alt.a-out.a
            assert norm(delta[0]) <= out.r and norm(delta[1:]) <= out.g
            w, = out.variation.pullback(z)
            true = dual_product(z, delta).sum(1) - dual_product(w, layer.apply(du, offset=False)).sum(1)
            r, g = joint_remainder(y, 6, gated=gated)(z)
            assert abs(true[0]) <= r and norm(true[1:]) <= g
            a, b = out.variation.local(z)
            assert abs(true[0]) <= a and norm(true[1:]) <= b


@pytest.mark.parametrize("gated", [True, False])
def test_signed_shared_direction_can_cancel_before_taking_norms(gated):
    from enerzyme.certification._orbit.jets import Jet, Linear, activate, balls, norm
    from enerzyme.certification._orbit.network import swiglu

    with flint.ctx.workprec(160):
        w = [[1, 1], [1, 1]] + ([[1, -1], [1, -1]] if gated else [])
        x = Jet(balls([[.8, -.2], [.5, .7]]), flint.arb(1e-6), flint.arb(2e-6))
        y = Linear(balls(w))(x.connect((), None, injection=lambda *_: (0, 0)))
        out = swiglu(y, 2) if gated else activate(y)
        r, g = out.variation.local(balls([[1, -1], [.5, -.5]]))
        p, q = out.variation.local(balls([[1, 1], [.5, .5]]))
        assert r < p/1000 and g < q/1000
        assert norm(y.a) > 0
