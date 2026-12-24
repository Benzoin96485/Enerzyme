"""Enclosures for the full normalized skip and its signed channel paths."""

from types import SimpleNamespace

import numpy as np
import pytest

flint = pytest.importorskip("flint")


@pytest.mark.parametrize("size", [1.e-7, .03, .5])
@pytest.mark.parametrize("pose", [False, True])
def test_shared_normalization_through_grid_scalar_and_residual(size, pose):
    from enerzyme.certification._orbit.jets import Jet, Linear, activate, balls, dual_product, norm
    from enerzyme.certification._orbit.normalization import normalize
    from enerzyme.certification._orbit.network import degree_linear, scalar
    from enerzyme.certification._orbit.silu_grid import GridSiLU
    from enerzyme.models.mp.equivariant.s2.grid import SO3Grid

    rng = np.random.default_rng(127)
    grid = SO3Grid(2, 2, resolution_list=[6, 7]).double()
    with flint.ctx.workprec(192):
        transform = GridSiLU(grid.to_grid_mat, grid.from_grid_mat,
                             dict(local=False, normalization="component", resolution=[6, 7]))
        a = balls(rng.normal(size=(5, 9, 4)))
        da = balls(size*rng.normal(size=(5, 9, 4)))
        w = balls(np.repeat([.25, .09, .053], [1, 3, 5])[:, None])
        gain = balls(np.repeat(rng.normal(size=(3, 4)), [1, 3, 5], axis=0))
        bias = balls(np.zeros((9, 4)))
        bias[0] = balls(rng.normal(size=4))
        up = [Linear(balls(rng.normal(size=(6, 4))*.2)) for _ in range(3)]
        down = [Linear(balls(rng.normal(size=(4, 6))*.2)) for _ in range(3)]
        scalar_map = Linear(balls(rng.normal(size=(6, 4))*.2))
        mod = SimpleNamespace(bias=None)

        def block(source, rotate):
            x = normalize(source, w, gain, bias, 1.e-6, scalar_only=True)
            scalar_out = activate(scalar_map(scalar(x)))
            spatial = degree_linear(x, mod, up)
            if rotate:
                # Half turn around y in the e3nn real basis.
                action = balls([[1], [-1], [1], [-1], [1], [-1], [1], [-1], [1]])
                spatial.a *= action
            y = transform(spatial, trace=source.traced)
            if rotate:
                y.a *= action
            y.a[:, 0] = scalar_out.a
            if source.traced:
                assert y.bands.domain is scalar_out.bands.domain
                y.bands.replace_scalar(scalar_out.bands).attach(y)
            return source + degree_linear(y, mod, down)

        src = Jet(a, norm(da[0]), norm(da[1:])).connect((), None, injection=lambda *_: (0, 0))
        out, moved = block(src, False), block(Jet(a+da), pose)
        delta = moved.a - out.a
        assert out.bands.domain.x is src
        assert norm(delta[0]) <= out.r and norm(delta[1:]) <= out.g
        r, g = out.bands.bound(w)
        weighted = np.vectorize(lambda t: t.sqrt())(w)
        assert norm(delta[0]*weighted) <= r and norm(delta[1:]*weighted) <= g

        # Verify the next normalization's Hessian remainder. Cut the
        # adjoint at the joined residual while retaining its bands.
        cut = Jet(out.a, out.r, out.g, bands=out.bands).connect((), None, injection=lambda *_: (0, 0))
        z = balls(rng.normal(size=a.shape))
        next_out = normalize(cut, w, gain, bias, 1.e-6, scalar_only=True)
        next_alt = normalize(moved, w, gain, bias, 1.e-6, scalar_only=True)
        dual, = next_out.variation.pullback(z)
        diff = dual_product(z, next_alt.a-next_out.a) - dual_product(dual, delta)
        error = diff.reshape(len(z), -1).sum(1)
        r, g = next_out.variation.local(z)
        assert abs(error[0]) <= r and norm(error[1:]) <= g


def test_maps_can_cancel_but_unrelated_denominators_cannot():
    from enerzyme.certification._orbit.jets import Jet, Linear, balls
    from enerzyme.certification._orbit.normalization import normalize
    from enerzyme.certification._orbit.network import scalar, seed

    with flint.ctx.workprec(160):
        rng = np.random.default_rng(97)
        x = Jet(balls(rng.normal(size=(3, 9, 3))), flint.arb(1.e-5), flint.arb(2.e-5))
        x.connect((), None, injection=lambda *_: (0, 0))

        def branch():
            return scalar(normalize(x, balls(np.ones((9, 1))/27), balls(np.ones((9, 3))),
                                    balls(np.zeros((9, 3))), 1.e-6, scalar_only=True))

        a = branch()
        b = Linear(balls(-np.eye(3)))(a)
        combined = seed(a) + seed(b)
        assert combined.r < a.r/1000
        assert (a + branch()).bands is None
        assert seed(a).bands.maps[1].nrows() == 3


@pytest.mark.parametrize("sign", [1., -1.])
def test_denominator_direction_keeps_its_sign_in_the_residual(sign):
    from enerzyme.certification._orbit.jets import Jet, balls, norm
    from enerzyme.certification._orbit.normalization import normalize

    with flint.ctx.workprec(192):
        x = np.zeros((3, 9, 2))
        x[0, 1, 0] = 2.
        w = balls(np.ones((9, 1)))
        gain = balls(np.full((9, 2), sign))
        bias = balls(np.zeros((9, 2)))

        def block(src):
            return src + normalize(src, w, gain, bias, 1.e-9, scalar_only=True)

        # A perturbation parallel to the active row mostly changes the
        # denominator. A transverse one survives the projection. Reversing
        # the gain exchanges cancellation and reinforcement in the skip.
        h = 1.e-7
        src = Jet(balls(x), flint.arb(h), flint.arb(h)).connect((), None, injection=lambda *_: (0, 0))
        out = block(src)
        b = out.bands
        old = max(b.gains)*src.r + norm(b.h)*b.domain.beta + b.r
        if sign > 0:
            assert b.bound()[0] < .85*old
        for j in range(2):
            a = x.copy()
            a[0, 1, j] += h/2
            a[1, 1, j] = h
            moved = block(Jet(balls(a)))
            delta = moved.a-out.a
            assert norm(delta[0]) <= out.r
            assert norm(delta[1:]) <= out.g
            if sign < 0 and j == 0:
                assert norm(delta[1:]) > .99*h


@pytest.mark.parametrize("size", [1.e-6, .1, 2.])
def test_rank_two_norm_includes_dual_motion_under_anisotropic_weights(size):
    from enerzyme.certification._orbit.jets import Jet, Linear, balls, norm
    from enerzyme.certification._orbit.normalization import normalize
    from enerzyme.certification._orbit.network import degree_linear, scalar

    rng = np.random.default_rng(7329)
    with flint.ctx.workprec(192):
        for _ in range(5):
            u = balls(rng.normal(size=(6, 9, 4)))
            delta = balls(size*rng.normal(size=u.shape))
            src = Jet(u, norm(delta[0]), norm(delta[1:])).connect((), None, injection=lambda *_: (0, 0))
            weights = balls(np.repeat([.6, .2, .01], [1, 3, 5])[:, None])
            scale = balls(np.repeat([.2, .7, .1], [1, 3, 5])[:, None])
            gain = balls(np.repeat(rng.normal(size=(3, 4)), [1, 3, 5], axis=0))
            grow = [Linear(balls(rng.normal(size=(7, 4)))) for _ in range(3)]
            layer = SimpleNamespace(bias=None)

            def branch(x):
                a = normalize(x, weights, gain, balls(np.zeros((9, 4))), .01, scalar_only=True)
                return degree_linear(a, layer, grow)

            out, alt = branch(src), branch(Jet(u+delta))
            y = scalar(out)
            d = scalar(alt).a-y.a
            assert norm(d[0]) <= y.r and norm(d[1:]) <= y.g
            r, g = out.bands.bound(scale)
            actual = (alt.a-out.a)*np.vectorize(lambda t: t.sqrt())(scale)
            assert norm(actual[0]) <= r and norm(actual[1:]) <= g


@pytest.mark.parametrize("size", [1.e-11, .03, .999999, 1., 1.01, 8.])
def test_inverse_tail_and_its_tangent_include_nearly_vanishing_lengths(size):
    from enerzyme.certification._orbit.jets import balls, norm
    from enerzyme.certification._orbit.normalization import _inverse_tail

    rng = np.random.default_rng(672)
    with flint.ctx.workprec(224):
        for position in ("parallel", "opposed", "orthogonal", "random", "zero"):
            p = balls([1.-1.e-13, 0., 0.])
            z = balls([size, 0., 0.])
            if position == "opposed":
                z = -z
            elif position == "orthogonal":
                z = np.roll(z, 1)
            elif position == "random":
                p = p*flint.arb(.8)
                z = balls(size*rng.normal(size=3))
            elif position == "zero":
                p = balls(np.zeros(3))
            dp, dz = balls(rng.normal(size=(2, 4, 3)))
            l, q = p@z, z@z
            s = (1+2*l+q).sqrt()
            beta = 1/s-1
            dl = dp@z+dz@p
            dc = dl-(dl+dz@z)/s**3
            c_bound, dc_bound = _inverse_tail(
                s.lower(), l.abs_upper(), q.upper(), beta.abs_upper(), norm(dz), norm(dp@z)
            )
            # Intervals can overlap at a tight endpoint. Require an
            # upper enclosure within a tolerance much smaller than z^2.
            assert abs(beta+l) <= c_bound+flint.arb("1e-44")
            assert norm(dc) <= dc_bound+flint.arb("1e-33")


@pytest.mark.parametrize("degrees", [1, 3])
@pytest.mark.parametrize("weighted", [True, False])
def test_resolvent_upper_bound_matches_dense_rank_two_update(degrees, weighted):
    from enerzyme.certification._orbit.bands import _rank_gain
    from enerzyme.certification._orbit.jets import balls, matrix, maximum, norm, spectral

    if degrees == 1 and weighted:
        # A scalar extraction keeps a single output row. The other
        # eight rows of the shared input can enter through the length.
        weights = np.ones(1)
    elif weighted:
        weights = np.linspace(1., .2, 9)
    else:
        weights = None
    rng = np.random.default_rng(38174)
    improved = False
    with flint.ctx.workprec(128):
        for i in range(12):
            blocks = rng.normal(size=(degrees, 3, 5))
            a, b = rng.normal(size=(2, 9, 3))
            if i in (0, 1):
                b = a if i == 0 else -a
            if i == 2:
                a.fill(0.)
            if i == 3:
                blocks.fill(0.)
            rows = np.zeros((9*3, degrees**2*5))
            maps = tuple(matrix(balls(block)) for block in blocks)
            for j in range(degrees**2):
                rows[3*j:3*j+3, 5*j:5*j+5] = blocks[int(np.sqrt(j))]
            if weights is not None:
                rows *= np.repeat(np.sqrt(weights), 5)[None]
            gram = rows@rows.T + np.outer(a, b) + np.outer(b, a)
            exact = np.sqrt(max(0., np.linalg.eigvalsh(gram)[-1]))
            op = maximum(spectral(w) for w in maps)
            a, b = balls(a), balls(b)
            correction = ((a*b).sum() + norm(a)*norm(b)).upper()
            weight = None if weights is None else balls(weights[:, None])
            gain = _rank_gain(a, b, maps, op, correction, weight)
            old = (op**2+correction).sqrt()
            assert exact <= float(gain)+1.e-12
            assert float(gain) <= float(old)+1.e-12
            improved |= float(gain) < .99*float(old)
    assert improved
