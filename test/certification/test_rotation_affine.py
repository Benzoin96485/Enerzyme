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


@pytest.mark.parametrize("radius", [1e-6, .1, 1., 4.])
@pytest.mark.parametrize("dims", [(1, 3, 2), (3, 6, 4), (6, 2, 3)])
def test_gate_vector_curvature_includes_moving_readout_rows(radius, dims):
    from enerzyme.certification._orbit.affine import gate_variation
    from enerzyme.certification._orbit.jets import Jet, Linear, balls, norm
    from enerzyme.certification._orbit.network import swiglu

    rng = np.random.default_rng(104)
    n, m, k = dims
    with flint.ctx.workprec(192):
        for idx in range(8):
            x = balls(rng.normal(size=(6, n)))
            delta = balls(rng.normal(size=x.shape)*radius)
            if idx == 0:
                delta[0].fill(flint.arb(0))
            if idx == 1:
                delta[1:].fill(flint.arb(0))
            p, q = balls(rng.normal(size=(2, m, n)))
            if idx == 2:
                q = -p
            layer = Linear(np.vstack([p, q]), balls(rng.normal(size=2*m)))
            down = Linear(balls(rng.normal(size=(k, m))), balls(rng.normal(size=k)))
            y = layer(Jet(x))
            u, v = np.split(y.a, 2, axis=-1)
            r, g = gate_variation(p, q, u, v, norm(delta[0]), norm(delta[1:]), down)
            # Independently get J times each perturbation with a fixed
            # reference and one tangent per row of delta.
            tangents = Jet(np.vstack([x[0], delta]))
            linear = down(swiglu(layer(tangents), m)).j
            diff = down(swiglu(layer(Jet(x+delta)), m)).a-down(swiglu(y, m)).a
            slack = flint.arb("1e-40")
            assert norm(diff[0]-linear[0]) <= r+slack
            assert norm(diff[1:]-linear[1:]) <= g+slack


def test_pair_of_identical_gate_channels_cancels_after_signed_readout():
    from enerzyme.certification._orbit.affine import gate_variation
    from enerzyme.certification._orbit.jets import Jet, Linear, balls

    with flint.ctx.workprec(160):
        p, q = balls([[1, 1]]*2), balls([[1, -1]]*2)
        y = Linear(np.vstack([p, q]))(Jet(balls([[.8, -.2], [.5, .7]])))
        u, v = np.split(y.a, 2, axis=-1)
        args = p, q, u, v, flint.arb(1.e-6), flint.arb(2.e-6)
        r, g = gate_variation(*args, Linear(balls([[1, -1]])))
        s, t = gate_variation(*args, Linear(balls([[1, 1]])))
        assert r < s/1000 and g < t/1000
