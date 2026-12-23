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


def test_euler_interpolator_resolves_sixth_modes_between_grid_points():
    from enerzyme.certification._orbit.euler import _dense, _N

    arb = flint.arb
    with flint.ctx.workprec(192):
        # The extrema of all three factors lie halfway between the
        # corresponding fine-grid nodes. All three secants are needed.
        m = 24
        wave = np.array([(6*(arb(2*k)/_N-arb(1)/m)).cos_pi() for k in range(_N)])
        samples = wave[:, None, None]*wave[None, :, None]*wave[None, None, :]
        dense = _dense(samples[..., None], m)[:, 0]
        assert len(dense) == m*m*(m//2+1)
        factor = (arb(6)/m).cos_pi()**3
        assert all(abs(x).overlaps(factor) for x in dense)
        peak = max(x.abs_upper() for x in dense)
        assert peak < 1 and (peak/factor).upper() >= 1


def test_euler_action_on_a_rank_three_tensor_and_its_coordinate_cotangent():
    from enerzyme.certification._orbit.euler import _axis, _table, half_diameter, _N
    from enerzyme.certification._orbit.jets import zeros

    arb = flint.arb
    with flint.ctx.workprec(160):
        # The (zz-xx)/sqrt(2) mode at index 8 rotates twice as fast
        # as the underlying vector. Its partner at index 4 is xz.
        t, a = zeros((9, 9, 9)), zeros((3, 9, 9, 9))
        t[8, 8, 8] = a[0, 8, 8, 8] = a[1, 4, 4, 4] = arb(1)
        a[2, 8, 8, 8] = arb(-1)
        y, x = _axis(0, 2), _axis(2, 1)
        values = _table(a, t, y, x)
        for i, j in product(range(_N), repeat=2):
            angle = arb(4*(i+j))/_N
            c, s = angle.cos_pi(), angle.sin_pi()
            actual = values[i, 0, j]
            for v, target in zip(actual, [c**3, s**3, -c**3], strict=True):
                assert v.overlaps(target)
                assert v.rad() < arb("1e-35")
        # A turn of pi/2 about y sends the first observable from +1 to -1.
        r, g = half_diameter({0: (None, a, t)})
        assert 1 <= r < 1.3 and 1 <= g < 1.5
        # Two different tables share the same rotation.
        r, g = half_diameter({0: (None, a, t), 1: (None, -2*a, t/2)})
        assert r < arb("1e-35") and g < arb("1e-35")
        # On a wide trace, keep the separate degree-block inequality.
        assert half_diameter({0: (None, range(1024), t)}) is None


@pytest.mark.parametrize("sizes", [(1, 3, 5), (3, 4, 2)])
@pytest.mark.parametrize("cancel", [True, False])
def test_mixed_grid_term_contracts_both_arms_and_their_moving_adjoint(sizes, cancel):
    from enerzyme.certification._orbit.angular import _moments, _paired
    from enerzyme.certification._orbit.jets import balls, dual_product, norm

    rng = np.random.default_rng(123)
    with flint.ctx.workprec(192):
        x, y, z = [balls(rng.integers(-5, 6, size=(4, 9, 5))) for _ in range(3)]
        if cancel:
            x[1:], y[1:], z[1:] = x[0], y[0], -z[0]
        t = balls(rng.integers(-2, 3, size=(9, 9, 9)))
        t += t.swapaxes(-1, -2).copy()
        cuts = np.cumsum((0, *sizes))
        bands = [slice(i, j) for i, j in zip(cuts[:-1], cuts[1:], strict=True)]
        costs = np.array([[[norm(t[o, i, j]) for j in bands] for i in bands] for o in bands])
        inputs = tuple(a.transpose() for a in _moments(sizes, x, y))
        r, g = _paired(z, inputs, sizes, costs)
        # Direct contraction of the tensor on each arm, including the
        # exchanged order of the input legs for the second perturbation.
        a = dual_product(z[:, :, None], x[:, None])
        b = dual_product(z[:, :, None], y[:, None])
        first = (t[None, ..., None]*a[:, :, None]).sum(axis=(1, 3))
        second = (t[None, ..., None]*b[:, :, :, None]).sum(axis=(1, 2))
        actual = np.concatenate((first, second), axis=-1)
        assert norm(actual[0]) <= r and norm(actual[1:]) <= g
        if cancel:
            assert g == 0
