"""The same orbit program must cover moving and fixed SiLU transforms."""

import pytest
import torch

from enerzyme.models.mp.recipe import compile_rotation_bounds
from .test_rotation_program import V3, build

V2 = V3.with_name("recipe_equiformer_v2.yaml")


def test_silu_regions_and_windows():
    model = build(V2)
    plan = compile_rotation_bounds(model)
    rules = [step.rule for b in plan.blocks for step in b.steps]
    assert rules.count("s2_silu") == 4
    assert rules.count("so2_modulate") == rules.count("graph_attention") == 2
    assert not any(b.needs_window for b in model.blocks)
    model = build()
    model.blocks[1].needs_window = False
    with pytest.raises(ValueError):
        compile_rotation_bounds(model)


@pytest.mark.parametrize("case", ["image", "molecule"])
def test_complete_silu_response(case):
    ctx = pytest.importorskip("flint").ctx
    from enerzyme.certification._orbit.proof import compiled_reference
    from scripts.rotation_orbit.__main__ import example, probe

    model = build(V2)
    data, report, response = example(case), {}, {}
    with ctx.workprec(160):
        result = compiled_reference(model, data, report, response=response)
    test = probe(model, data, result, 4)
    assert 0 < test["max_energy"] <= report["energy"]["value"]
    assert 0 < test["max_force"] <= report["energy"]["jacobian"]
    assert response["heads"] > 0


def test_silu_reject_split_order():
    ctx = pytest.importorskip("flint").ctx
    from enerzyme.certification._orbit.proof import compiled_reference
    from scripts.rotation_orbit.__main__ import example

    model = build(V2)
    model.blocks[1].fn.op_modulated.index[5] = 0
    with ctx.workprec(160), pytest.raises(ValueError):
        compiled_reference(model, example("image"), {})


def action(t, local):
    if local:
        d = torch.eye(9, dtype=t.dtype)
        for i, j, m in ((3, 5, 1), (4, 6, 1), (7, 8, 2)):
            angle = m*(t+0.47)
            d[i, i] = d[j, j] = angle.cos()
            d[i, j], d[j, i] = -angle.sin(), angle.sin()
        return d
    from enerzyme.certification._orbit.frames import _basis
    from enerzyme.certification._witness import rotations

    b = torch.tensor(_basis().astype(float))
    q = next(rotations(1))
    return torch.block_diag(t.new_ones(1, 1), q, torch.einsum("aij,bij->ab", b, q @ b @ q.T))


@pytest.mark.parametrize("local", [False, True])
@pytest.mark.parametrize("corrupt", [False, True])
@pytest.mark.parametrize("trace", [False, True])
def test_silu_jet(local, corrupt, trace):
    flint = pytest.importorskip("flint")
    from enerzyme.certification._orbit.jets import Jet, balls
    from enerzyme.certification._orbit.silu_grid import GridSiLU

    model = build(V2)
    plan = compile_rotation_bounds(model)
    step, = [s for s in plan.blocks[1].steps if s.rule == "s2_silu" and s.root.literal["local"] == local]
    layer = model.blocks[1].fn
    sample = getattr(layer, "op_" + step.operands["sample"].name).matrix
    project = getattr(layer, "op_" + step.root.name).matrix
    if corrupt:
        project[2, 7] += 0.02
        sample[4, 1] -= 0.01
    rng = torch.Generator().manual_seed(324)
    x, u, e, f = torch.randn(4, 9, 3, dtype=torch.double, generator=rng) * .25
    e, f = e * 1e-5, f * 1e-5

    def moved(t):
        d = action(t, local)
        return d.T @ project @ torch.nn.functional.silu(sample @ d @ (x + e + t*(u + f)))

    with flint.ctx.workprec(160):
        op = GridSiLU(sample, project, step.root.literal)
        a = Jet(balls(torch.stack([x, u]).numpy()), flint.arb(float(e.norm())*1.001), flint.arb(float(f.norm())*1.001))
        out = op(a, flint.arb(1) if local else None, trace=trace)
        value, tangent = torch.autograd.functional.jvp(moved, x.new_zeros(()), x.new_ones(()))
        assert (value - torch.tensor(out.v.astype(float))).norm() <= float(out.r)
        assert (tangent - torch.tensor(out.j[0].astype(float))).norm() <= float(out.g)


@pytest.mark.parametrize("local", [False, True])
@pytest.mark.parametrize("normalization", ["component", "integral"])
def test_large_invariant_field_does_not_set_the_taylor_radius(local, normalization):
    flint = pytest.importorskip("flint")
    from enerzyme.models.mp.equivariant.s2.grid import SO3Grid
    from enerzyme.certification._orbit.jets import Jet, balls
    from enerzyme.certification._orbit.silu_grid import GridSiLU

    grid = SO3Grid(2, 2, normalization=normalization, resolution_list=[24, 25],
                   use_m_primary=local, table_dtype=torch.double)
    sample, project = grid.to_grid_mat, grid.from_grid_mat
    x, u = torch.randn(2, 9, 2, generator=torch.Generator().manual_seed(15), dtype=torch.double)*.05
    x[:3 if local else 1] += 10

    def moved(t):
        d = action(t, local)
        return d.T @ project @ torch.nn.functional.silu(sample @ d @ (x + t*u))

    with flint.ctx.workprec(160):
        op = GridSiLU(sample, project, dict(local=local, normalization=normalization, resolution=[24, 25]))
        out = op(Jet(balls(torch.stack([x, u]).numpy())), flint.arb(1) if local else None)
        value, tangent = torch.autograd.functional.jvp(moved, x.new_zeros(()), x.new_ones(()))
        assert (value - torch.tensor(out.v.astype(float))).norm() <= float(out.r) < 1.e-9
        assert (tangent - torch.tensor(out.j[0].astype(float))).norm() <= float(out.g) < 1.e-8


@pytest.mark.parametrize("local", [True, False])
def test_grid_derivative_and_tangent_match_independent_jacobians(local):
    flint = pytest.importorskip("flint")
    from enerzyme.certification._orbit.jets import balls
    from enerzyme.certification._orbit.silu_grid import GridSiLU
    from enerzyme.models.mp.equivariant.s2.grid import SO3Grid

    grid = SO3Grid(2, 2, normalization="component", resolution_list=[6, 7],
                   use_m_primary=local, table_dtype=torch.double)
    sample, project = grid.to_grid_mat, grid.from_grid_mat
    x = torch.randn(5, 9, 2, generator=torch.Generator().manual_seed(46), dtype=torch.double)

    def field(column):
        return project @ torch.nn.functional.silu(sample @ column)

    def jac(column):
        return torch.autograd.functional.jacobian(field, column, create_graph=True)

    with flint.ctx.workprec(192):
        op = GridSiLU(sample, project, dict(local=local, normalization="component", resolution=[6, 7]))
        y = sample @ x
        lip, speed, band = op._linear(balls(y.numpy()), balls(y[0].sigmoid().numpy()), bands=not local)
        first, moving, residual = [], [], []
        for i in range(x.shape[-1]):
            a = jac(x[0, :, i]).detach()
            tangent = torch.cat([
                torch.autograd.functional.jvp(jac, x[0, :, i], v)[1] for v in x[1:, :, i]
            ])
            first.append(torch.linalg.matrix_norm(a, 2))
            moving.append(torch.linalg.matrix_norm(tangent, 2))
            if band is not None:
                means, off = band
                diag = torch.tensor(means[:, i].astype(float)).repeat_interleave(torch.tensor([1, 3, 5]))
                residual.append(torch.linalg.matrix_norm(a-diag.diag(), 2))
        assert float(lip) == pytest.approx(float(max(first)), rel=1.e-11)
        assert float(speed) == pytest.approx(float(max(moving)), rel=1.e-11)
        if band is not None:
            assert float(off) == pytest.approx(float(max(residual)), rel=1.e-11)


@pytest.mark.parametrize("degree", [1, 2, 5, 11, 16])
@pytest.mark.parametrize("center,radius", [(0, .125), (5, 1.), (-3, 4.)])
def test_interpolation_tail_covers_separate_polynomials(degree, center, radius):
    """Construct both ideal comparators independently in higher precision."""
    flint = pytest.importorskip("flint")
    from enerzyme.certification._orbit.silu_grid import _interpolation_tail

    arb = flint.arb

    def silu(z):
        s = 1/(1 + (-z).exp())
        return z*s, s + z*s*(1-s)

    def values(t):
        ref, slope = silu(arb(center))
        y, j = silu(arb(center) + t)
        return (slope if t.is_zero() else (y-ref)/t), j

    with flint.ctx.workprec(256):
        m = arb(radius)
        bounds = _interpolation_tail(m, degree)
        roots = [m*((2*i+1)*arb.pi()/(2*degree)).cos() if 2*i+1 != degree else arb(0)
                 for i in range(degree)]
        points = [values(t) for t in roots]
        for k in range(-8, 9):
            t = k*m/8
            exact = values(t)
            estimate = [arb(0), arb(0)]
            for i, x in enumerate(roots):
                basis = arb(1)
                for j, y in enumerate(roots):
                    if i != j:
                        basis *= (t-y)/(x-y)
                for j in range(2):
                    estimate[j] += basis*points[i][j]
            for y, p, limit in zip(exact, estimate, bounds, strict=True):
                assert abs(y-p) <= limit
        if degree == 2:
            for col, limit in enumerate((.25, .5)):
                assert abs((points[1][col]-points[0][col])/(roots[1]-roots[0])) <= limit
        assert _interpolation_tail(arb(0), degree) == (0, 0)


@pytest.mark.parametrize("local", [False, True])
def test_invariant_center_interpolation_sharpens_the_full_channel(local):
    flint = pytest.importorskip("flint")
    from enerzyme.models.mp.equivariant.s2.grid import SO3Grid
    from enerzyme.certification._orbit.jets import balls
    from enerzyme.certification._orbit.silu_grid import GridSiLU

    cfg = dict(normalization="component", resolution=[18, 18], local=local)
    grid = SO3Grid(2, 2, normalization=cfg["normalization"], resolution_list=cfg["resolution"],
                   use_m_primary=local, table_dtype=torch.double)
    sample, project = grid.to_grid_mat, grid.from_grid_mat
    x = torch.linspace(-.2, .5, 9, dtype=torch.double)
    x[:3 if local else 1] += 4
    d = action(x.new_zeros(()), local)

    def response(t):
        return project @ torch.nn.functional.silu(sample @ t)

    values = (d.T @ response(d @ x) - response(x)).norm()
    grad = torch.autograd.functional.jacobian
    slopes = torch.linalg.matrix_norm(d.T @ grad(response, d @ x) @ d - grad(response, x), 2)
    with flint.ctx.workprec(192):
        layer = GridSiLU(sample, project, cfg)
        col = balls(x.numpy())
        point, rms, _ = layer._envelope(col, flint.arb(0))
        _, a, p, _, _ = layer.scales
        degree = 7
        old = p*point*(point/flint.arb.pi())**(degree-1)/2
        v, j = layer._defects(col)
        assert values <= float(v) < float(old*rms/60)
        assert slopes <= float(j) < float(old*(degree+1)*a/60)
