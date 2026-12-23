"""Shared Cartesian directions in scalar contractions and spherical products."""

from itertools import product

import numpy as np
import pytest

flint = pytest.importorskip("flint")


def test_common_cartesian_support_is_not_a_sum_of_independent_norms():
    from enerzyme.certification._orbit.jets import balls, norm, tangent_gain, tangent_sum

    arb = flint.arb
    with flint.ctx.workprec(160):
        # Four orthogonal unit directions give exactly 2 instead of 4.
        eye = balls(np.eye(4))
        assert float(tangent_gain(eye.reshape(4, 2, 2))) == pytest.approx(1.)
        parts = [(arb(1), v[:, None]) for v in eye]
        assert float(tangent_sum(parts)) == pytest.approx(2.)
        assert tangent_sum([]) == tangent_sum([(arb(0), eye)]) == 0
        # Signed columns can overlap and cancel, or reinforce each other.
        a = balls([[1, -1], [-2, 3], [4, 1]])
        b = balls([2, 3, 2])
        c = balls([3, -3, 1])
        c[2] = arb(1, 1)
        cap = tangent_sum([(arb(5), a), (arb(1), b), (arb(2), c)])
        assert cap <= (5*norm(a) + norm(b) + 2*norm(c)).upper() + arb("1e-39")
        for i, j, k, l, m in product((-1, 1), repeat=5):
            u = a @ balls([3*i, 4*j]) + b*k + balls([3, -3, 1+m])*2*l
            assert norm(u) <= cap


def test_world_moment_injection_uses_one_symmetric_tensor_for_all_channels():
    from enerzyme.certification._orbit.ffn_grid import _injection
    from enerzyme.certification._orbit.jets import Jet, Linear, balls, dual_product, norm

    rng = np.random.default_rng(130)

    def draw(*shape):
        return balls(rng.integers(-2, 3, size=shape))

    with flint.ctx.workprec(192):
        x, y = [Jet(draw(5, 9, 3)) for _ in range(2)]
        gate = Jet(draw(5, 3))
        layers = [Linear(draw(2, 3)) for _ in range(3)]
        t = draw(9, 9, 9)
        t += t.swapaxes(-1, -2).copy()
        slices = [slice(1), slice(1, 4), slice(4, 9)]
        costs = np.array([[[norm(t[o, i, j]) for j in slices] for i in slices] for o in slices])
        r, g = _injection(x, y, gate, layers, costs)
        pair = dual_product(x.a[:, :, None], y.a[:, None])
        product = t.reshape(9, -1) @ pair.reshape(5, 81, 3)
        gated = dual_product(product, gate.a[:, None])
        actual = np.concatenate([layer.apply(gated[:, k]) for k, layer in zip(slices, layers)], axis=1)
        assert norm(actual[0]) <= r and norm(actual[1:]) <= g
        # A skew input pair (x1,y1) = (y0,x0) cancels across channels
        # after readout, independent of the tensor entries.
        y = Jet(x.a[:, :, ::-1])
        one = np.zeros((5, 3))
        one[0] = 1
        readout = Linear(balls([[1, 0, -1]]))
        assert _injection(x, y, Jet(balls(one)), [readout]*3, costs) == (0, 0)


@pytest.mark.parametrize("scale", [.125, 1., 16.])
def test_normalization_product_with_moving_rows_and_unequal_scales(scale):
    from enerzyme.certification._orbit.jets import balls, norm
    from enerzyme.certification._orbit.normalization import _support

    with flint.ctx.workprec(192):
        # Halfway between two tested lines, the secant correction is necessary.
        angle = flint.arb(1)/8
        c, s = angle.cos_pi(), angle.sin_pi()
        bound = _support(abs(c), abs(s), abs(c+s), abs(c-s))
        assert max(float(c), float((c+s)/flint.arb(2).sqrt())) < 1.
        assert bound.contains(1)
        for a, b in product((-3, 1, 2), repeat=2):
            e, l = flint.arb(a), flint.arb(b)
            de, dl = balls([a, 3, -1, b]), balls([1, b, -a, 3])
            r = _support(abs(e), scale*abs(l), abs(e+scale*l), abs(e-scale*l))
            g = _support(norm(de), scale*norm(dl), norm(de+scale*dl), norm(de-scale*dl))
            assert abs(e*l) <= r*r/(2*scale)
            assert norm(de*l+dl*e) <= r*g/scale
