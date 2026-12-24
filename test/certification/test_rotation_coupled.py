"""Regression checks for the coupled spherical residual and its grid Jacobian."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

flint = pytest.importorskip("flint")


@pytest.mark.parametrize("channels", [3, 25])
def test_signed_grid_jacobian_and_off_degree_error(channels):
    from enerzyme.certification._orbit.ffn_grid import _variation
    from enerzyme.certification._orbit.jets import Jet, Linear, activate, balls, multiply, norm
    from enerzyme.certification._orbit.network import degree_linear, product, scalar

    rng = np.random.default_rng(20)
    n = 4

    def rand(*shape):
        return .25*rng.normal(size=shape)

    with flint.ctx.workprec(160):
        world = product(torch.from_numpy(rand(11, 9)), torch.from_numpy(rand(9, 11)))
        up = [Linear(balls(rand(2*n, channels)), balls(rand(2*n)) if i == 0 else None) for i in range(3)]
        down = [Linear(balls(rand(2, n))) for _ in range(3)]
        weight = Linear(balls(rand(n, channels)), balls(rand(n)))
        mod = SimpleNamespace(bias=None)
        x = Jet(balls(rand(5, 9, channels)))
        z = degree_linear(x, mod, up)
        gate = activate(weight(scalar(x)), sigmoid=True)
        lft, rgt = z.part(slice(n)), z.part(slice(n, None))
        y = world.split(z)
        first, maps, off, jac = _variation(world.tensor, up, down, lft, rgt, gate, weight, y)
        exact = degree_linear(multiply(y, gate), mod, down)
        approx = degree_linear(x, mod, [Linear(np.array(w.transpose().tolist(), dtype=object)) for w in maps])
        assert norm(exact.j) <= first*norm(x.j)
        assert norm(exact.j-approx.j) <= off*norm(x.j)
        if channels == 3:
            # The full signed matrix must reproduce each independently
            # computed forward tangent, including the scalar gate.
            cols = np.asarray(jac.tolist(), dtype=object)
            actual = x.j.reshape(4, -1) @ cols.T
            assert norm(actual.reshape(exact.j.shape)-exact.j) < flint.arb("1e-38")
        else:
            assert jac is None


@pytest.mark.parametrize("rotate", [True, False])
@pytest.mark.parametrize("radius", [1.e-6, .025, 1.])
def test_grid_reunites_with_scalar_and_skip_before_weighted_normalization(rotate, radius):
    from enerzyme.certification._orbit.ffn_grid import gated_grid
    from enerzyme.certification._orbit.jets import Jet, Linear, activate, balls, multiply, norm
    from enerzyme.certification._orbit.network import degree_linear, product, scalar, seed
    from enerzyme.certification._orbit.normalization import normalize
    from enerzyme.models.mp.equivariant.s2.grid import SO3Grid

    rng = np.random.default_rng(994)
    n, k = 5, 4
    mod = SimpleNamespace(bias=None)
    grid = SO3Grid(2, 2, resolution_list=[6, 7]).double()

    def arr(*shape):
        return balls(.5*rng.normal(size=shape))

    with flint.ctx.workprec(160):
        world = product(grid.to_grid_mat, grid.from_grid_mat)
        up = [Linear(arr(2*n, k), arr(2*n) if i == 0 else None) for i in range(3)]
        down = [Linear(arr(k, n)) for _ in range(3)]
        weight = Linear(arr(n, k), arr(n))
        branch = Linear(arr(k, k))
        w = balls(np.repeat([.25, .09, .053], [1, 3, 5])[:, None])
        gain = balls(np.repeat(rng.normal(size=(3, k)), [1, 3, 5], axis=0))
        bias = balls(np.zeros((9, k)))
        bias[0] = arr(k)
        action = balls([[1], [-1], [1], [-1], [1], [-1], [1], [-1], [1]])

        def block(source, moved):
            x = normalize(source, w, gain, bias, 1.e-5, scalar_only=True)
            extra = seed(activate(branch(scalar(x))))
            pair = degree_linear(x, mod, up)
            raw = weight(scalar(x))
            h = activate(raw, sigmoid=True)
            if moved and rotate:
                pair.a *= action
            value = world.split(pair, trace=source.traced)
            if moved and rotate:
                value.a *= action
            out = degree_linear(multiply(value, h), mod, down)
            if not moved:
                left, right = pair.part(slice(n)), pair.part(slice(n, None))
                out = gated_grid(x, weight, up, down, left, right, h, raw, world, value, out)
            return source+(out+extra)

        a, delta = arr(6, 9, k), arr(6, 9, k)*radius
        source = Jet(a, norm(delta[0]), norm(delta[1:])).connect((), None, injection=lambda *_: (0, 0))
        ref = block(source, False)
        diff = block(Jet(a+delta), True).a-ref.a
        assert norm(diff[0]) <= ref.r and norm(diff[1:]) <= ref.g
        paths = ref.bands
        assert paths.coupled is not None and paths.domain.x is source
        for weights in (None, w):
            scale = 1 if weights is None else np.vectorize(lambda x: x.sqrt())(w)
            r, g = paths.coupled.bound(paths.domain, weights)
            assert norm(diff[0]*scale) <= r and norm(diff[1:]*scale) <= g
            r, g = paths.bound(weights)
            assert norm(diff[0]*scale) <= r and norm(diff[1:]*scale) <= g


@pytest.mark.parametrize("channels", [3, 25])
def test_motion_of_grid_jacobian_matches_autograd_including_sigmoid(channels):
    from enerzyme.certification._orbit.ffn_grid import _motion
    from enerzyme.certification._orbit.jets import Jet, Linear, activate, balls
    from enerzyme.certification._orbit.network import degree_linear, product, scalar

    rng = torch.Generator().manual_seed(16)

    def draw(*shape):
        return .2*torch.randn(*shape, generator=rng, dtype=torch.double)

    x = draw(4, 9, channels)
    up, down = draw(3, 8, channels), draw(3, 2, 4)
    sample, project = draw(11, 9), draw(9, 11)
    w, bias = draw(4, channels), draw(4)
    degree = torch.tensor([0, 1, 1, 1, 2, 2, 2, 2, 2])

    def block(t):
        pair = torch.einsum("ijk,ik->ij", up[degree], t)
        lft, rgt = (sample @ pair).chunk(2, dim=-1)
        field = (project @ (lft*rgt))*torch.sigmoid(w @ t[0] + bias)
        return torch.einsum("ijk,ik->ij", down[degree], field).flatten()

    def jac(t):
        return torch.autograd.functional.jacobian(block, t, create_graph=True).reshape(18, -1)

    expected = torch.cat([torch.autograd.functional.jvp(jac, x[0], v)[1] for v in x[1:]])
    with flint.ctx.workprec(160):
        src = Jet(balls(x.numpy()))
        affine = Linear(balls(w.numpy()), balls(bias.numpy()))
        gate = activate(affine(scalar(src)), sigmoid=True)
        expand = [Linear(balls(t.numpy())) for t in up]
        contract = [Linear(balls(t.numpy())) for t in down]
        pair = degree_linear(src, SimpleNamespace(bias=None), expand)
        left, right = pair.part(slice(4)), pair.part(slice(4, None))
        world = product(sample, project)
        gain = _motion(world.tensor, expand, contract, left, right, gate, affine, world.split(pair))
        assert flint.ctx.prec == 160
        exact = float(torch.linalg.matrix_norm(expected, 2))
        if channels == 3:
            assert float(gain) == pytest.approx(exact, rel=1.e-12)
        else:
            assert float(gain) >= exact
