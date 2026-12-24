"""Joint score derivatives for spherical attention."""

import numpy as np
import pytest
import torch

flint = pytest.importorskip("flint")


@pytest.mark.parametrize("radius", [1.e-6, .02, 1., 4.])
@pytest.mark.parametrize("width", [1, 2, 5])
@pytest.mark.parametrize("slope", [0., .25, 1.])
def test_combined_score_remainder_includes_moving_adjoint_and_radial(radius, width, slope):
    from enerzyme.certification._orbit.jets import Jet, Linear, balls, dual_product, norm
    from enerzyme.certification._orbit.scores import normalized_scores

    rng = np.random.default_rng(105)
    heads = 3
    with flint.ctx.workprec(192):
        for i in range(4):
            def draw(*shape):
                return balls(rng.normal(size=shape))

            x = draw(6, 4)
            delta = draw(*x.shape)*flint.arb(radius)
            radial = Jet(draw(*x.shape))
            if i == 0:
                radial.v.fill(flint.arb(0))
            if i == 1:
                # Centre a nearly constant head. Keep nonzero radial tangents.
                x[0] *= flint.arb(1.e-6)
            if i == 2:
                # Each head sees a large common shift.
                delta[0] *= flint.arb(1.e-4)
            w = draw(heads, width, 4)
            if i == 2:
                w += 100*draw(heads, 1, 4)
            offset = draw(heads*width) if i != 1 else None
            args = (radial, Linear(w.reshape(-1, 4), offset), draw(width), draw(width),
                    1.e-5, flint.arb(slope), draw(heads, width))
            src = Jet(x, norm(delta[0]), norm(delta[1:])).connect((), None, injection=lambda *_: (0, 0))
            base = normalized_scores(src, *args)
            moved = normalized_scores(Jet(x+delta), *args)
            diff = moved.a-base.a
            z = draw(*base.a.shape)
            pulled, = base.variation.pullback(z)
            remainder = dual_product(diff, z).sum(1) - dual_product(delta, pulled).sum(1)
            r, g = base.variation.local(z)
            # Arb also encloses the subtraction in this independent test.
            slack = flint.arb("1e-36")
            assert norm(diff[0]) <= base.r+slack
            assert norm(diff[1:]) <= base.g+slack
            assert abs(remainder[0]) <= r+slack
            assert norm(remainder[1:]) <= g+slack


def test_head_shift_does_not_inflate_radii():
    from enerzyme.certification._orbit.jets import Jet, Linear, balls
    from enerzyme.certification._orbit.scores import normalized_scores

    rng = np.random.default_rng(27)
    with flint.ctx.workprec(160):
        w = rng.integers(-4, 4, size=(2, 4, 3))
        features = Jet(balls(rng.normal(size=(5, 3))), flint.arb(.001), flint.arb(.01))
        radial = Jet(balls(rng.normal(size=(5, 3))))
        params = (balls(np.ones(4)), balls(np.zeros(4)), 1.e-5, flint.arb(.1), balls(np.ones((2, 4))))

        def run(w):
            return normalized_scores(features, radial, Linear(balls(w.reshape(8, 3))), *params)

        before, after = run(w), run(w+2**15)
        assert all(a.overlaps(b) for a, b in zip(before.a.flat, after.a.flat, strict=True))
        assert float(after.r) <= 1.01*float(before.r)
        assert float(after.g) <= 1.01*float(before.g)


def test_gradient_and_its_coordinate_derivative_agree_with_autograd():
    from enerzyme.certification._orbit.jets import balls
    from enerzyme.certification._orbit.scores import _derivatives

    rng = np.random.default_rng(2026)
    a = torch.from_numpy(rng.normal(size=(6, 3, 5)))
    gain, bias = torch.from_numpy(rng.normal(size=(2, 5)))
    weights = torch.from_numpy(rng.normal(size=(3, 5)))

    def exact(x):
        z = torch.nn.functional.layer_norm(x, (5,), gain, bias, 1.e-6)
        return ((.25*z + .75*torch.nn.functional.silu(z))*weights).sum()

    with flint.ctx.workprec(160):
        _, grad, dg, *_ = _derivatives(balls(a.numpy()), balls(gain.numpy()), balls(bias.numpy()),
                                       1.e-6, flint.arb(.25), balls(weights.numpy()))
        for row, direction in zip(dg, a[1:], strict=True):
            g, h = torch.autograd.functional.hvp(exact, a[0], direction)
            assert torch.isfinite(g)
            np.testing.assert_allclose(row.astype(float), h.numpy(), rtol=1.e-11, atol=1.e-13)
        np.testing.assert_allclose(grad.astype(float), torch.autograd.functional.jacobian(exact, a[0]).numpy(),
                                   rtol=1.e-11, atol=1.e-13)


@pytest.mark.parametrize("heads", [1, 16])
def test_shared_input_can_give_every_head_the_same_curvature(heads):
    from enerzyme.certification._orbit.jets import Jet, Linear, balls, norm
    from enerzyme.certification._orbit.scores import normalized_scores

    # SiLU(t)+SiLU(-t) = t^2/2 + O(t^4). The signed linear term
    # vanishes at the origin, and the remainder grows linearly in heads.
    with flint.ctx.workprec(192):
        x = balls([[0.], [0.]])
        delta = balls([[1.e-5], [1.e-3]])
        src = Jet(x, norm(delta[0]), norm(delta[1:])).connect((), None, injection=lambda *_: (0, 0))
        projection = Linear(balls([[1.], [-1.]]*heads))
        args = (Jet(balls([[1.], [0.]])), projection, balls([1., 1.]), balls([0., 0.]),
                1., 0., balls(np.ones((heads, 2))))
        bound = normalized_scores(src, *args)
        value = normalized_scores(Jet(delta), *args).a.sum(axis=-1)
        r, g = bound.variation.local(balls(np.ones((2, heads))))
        assert value[0] <= r <= 1.001*value[0]
        assert value[1]+value[0] <= g <= 1.001*(value[1]+value[0])
