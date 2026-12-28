"""Independent mixed-adjoint and finite-replay checks of spherical output bounds."""

import numpy as np
import pytest
import torch

from .test_rotation_program import V3, build

flint = pytest.importorskip("flint")
V2 = V3.with_name("recipe_equiformer_v2.yaml")


def test_moving_projection_combines_fanout_and_charges_cut_radius():
    from enerzyme.certification._orbit.angular_output import projected_error
    from enerzyme.certification._orbit.jets import Jet, balls

    with flint.ctx.workprec(160):
        a = balls([[1., 2.], [2., 3.]])
        seed = balls([[3., 4.], [0., -2.]])
        src = Jet(a, flint.arb(2), flint.arb(3)).connect((), None, injection=lambda *_: (0, 0))
        assert projected_error(src+src.scale(-1), seed) == (0, 0)
        # A cut may hide an injected source. The local remainder alone is zero.
        cut = Jet(a, src.r, src.g).connect((src,), lambda z: (z,), kind="attention")
        assert projected_error(cut, seed) == (10, 19)
        with pytest.raises(ValueError, match="layout"):
            projected_error(src, seed[:, :1])
        with pytest.raises(ValueError, match="tensor trace"):
            projected_error(Jet(a), seed)


@pytest.mark.parametrize("radius", [1.e-5, .2, 20.])
def test_shared_gate_mixed_remainder_including_unused_channels(radius):
    from enerzyme.certification._orbit.jets import Jet, balls, dual_product, norm
    from enerzyme.certification._orbit.network import swiglu

    rng = np.random.default_rng(811)
    with flint.ctx.workprec(192):
        x = balls(rng.normal(size=(6, 12)))
        dx = balls(radius*rng.normal(size=x.shape))
        z = balls(rng.normal(size=(6, 4)))
        src = Jet(x, norm(dx[0]), norm(dx[1:])).connect((), None, injection=lambda *_: (0, 0))
        out = swiglu(src, 4)
        delta = swiglu(Jet(x+dx), 4).a-out.a
        assert norm(delta[0]) <= out.r and norm(delta[1:]) <= out.g
        w, = out.variation.pullback(z)
        assert norm(w[:, 8:]) == 0
        residual = dual_product(z, delta).sum(-1) - dual_product(w, dx).sum(-1)
        r, g = out.variation.local(z)
        assert abs(residual[0]) <= r and norm(residual[1:]) <= g


def test_split_product_only_shares_one_ball_across_disjoint_slices():
    from enerzyme.certification._orbit.angular import Product
    from enerzyme.certification._orbit.jets import Jet, balls, dual_product, norm

    rng = np.random.default_rng(113)
    with flint.ctx.workprec(160):
        # A scalar-only table has no orientation defect.
        s = balls(np.eye(9)[:1])
        product = Product(s, s.T, dict(unit_value_bound=0, band_sizes=[1, 3, 5],
                                       value_by_band=np.zeros((3, 3, 3))))
        x, dx = [balls(rng.normal(size=(3, 9, 6))) for _ in range(2)]
        src = Jet(x, norm(dx[0]), norm(dx[1:]))
        together = product.split(src, trace=True)
        separate = product(src.part(slice(3)), src.part(slice(3, None)), trace=True)
        assert together.r < separate.r and together.g < separate.g
        delta = product.split(Jet(x+dx)).a - together.a
        assert norm(delta[0]) <= together.r and norm(delta[1:]) <= together.g
        cross = product.split(Jet(dx)).a
        assert norm(cross[0]) <= product.gain*src.r**2/2
        assert norm(cross[1:]) <= product.gain*src.r*src.g
        z = balls(rng.normal(size=together.a.shape))
        residual = dual_product(z, cross).sum(axis=(1, 2))
        r, g = together.variation.local(z)
        assert abs(residual[0]) <= r and norm(residual[1:]) <= g
        with pytest.raises(ValueError, match="even"):
            product.split(src.part(slice(5)))


@pytest.mark.parametrize("path", [V2, V3])
def test_projector_scalings_match_coordinate_adjoint_through_two_blocks(path):
    from enerzyme.models.mp.recipe.grid_response import _sites
    from enerzyme.certification._orbit.proof import grid_bounds
    from scripts.rotation_orbit.__main__ import example
    from enerzyme.certification._orbit.angular_output import adjoints
    from enerzyme.certification._orbit.compiled import evaluate
    from enerzyme.certification._orbit.jets import dual_product
    from enerzyme.certification._orbit.proof import enclose
    from enerzyme.certification._witness import rotations

    model, data = build(path), example("molecule")
    sites = list(_sites(model, None))
    # The two local projections and the two global projections are
    # perturbed independently by type. The upstream graph has competing
    # edges, so changing a first-block grid also changes the next logits.
    x = data["Ra"].clone().requires_grad_()
    t = torch.ones(2, dtype=torch.double, requires_grad=True)
    buffers = {s.project: s.live[1]*t[i % 2] for i, s in enumerate(sites)}
    energy = torch.func.functional_call(model, buffers, (dict(data, Ra=x),))["E"]
    a, = torch.autograd.grad(energy.sum(), t, create_graph=True)
    b = [torch.autograd.grad(y, x, retain_graph=True)[0].reshape(-1) for y in a]
    expected = torch.cat((a[:, None], torch.stack(b)), dim=1).detach().numpy()

    with flint.ctx.workprec(192):
        result = evaluate(model, data, trace=True)
        sums = [0, 0]
        seen = set()
        for node, z in adjoints(result):
            if not node.traced:
                continue
            info = node.variation
            seen.add(info.kind)
            if info.injection is not None:
                index = int(info.kind.startswith("world"))
                sums[index] += dual_product(z, node.a).reshape(len(z), -1).sum(-1)
        assert {"attention", "normalization", "activation", "frame"} <= seen
        np.testing.assert_allclose(np.array(sums, dtype=float), expected, rtol=2.e-9, atol=3.e-13)
        report = grid_bounds(result)
        sample = enclose(model, data, torch.stack(list(rotations(2))).numpy())
    for key, metric in (("value", "energy"), ("jacobian", "force")):
        assert sample[metric][1] <= report[key] <= report["forward"][key]
        assert report["reverse"][key] == pytest.approx(
            sum(v[key] for v in report["contributions"].values()), rel=1.e-13, abs=0.)


@pytest.mark.parametrize("scalar_only", [False, True])
@pytest.mark.parametrize("direction", ["generic", "parallel", "tangent", "constant"])
def test_normalization_remainder_includes_denominator_and_moving_cotangent(scalar_only, direction):
    from enerzyme.certification._orbit.jets import Jet, balls, dual_product, norm
    from enerzyme.certification._orbit.normalization import normalize

    rng = np.random.default_rng(321)
    shape = (5, 9, 4) if scalar_only else (5, 4)
    weights = balls(np.repeat([.25, .13, .065], [1, 3, 5])[:, None] if scalar_only else [.25])
    params = weights, balls(rng.normal(size=shape[1:])), balls(rng.normal(size=shape[1:])), 1.e-6
    with flint.ctx.workprec(160):
        x, z = [balls(rng.normal(size=shape)) for _ in range(2)]
        if direction == "constant":
            x[0].fill(flint.arb(0))
        for radius in (.0001, .05, 1., 2.):
            dx = balls(rng.normal(size=shape)*radius)
            if direction == "parallel":
                dx[0] = -x[0]*radius
            if direction == "tangent":
                def center(y):
                    w = y[0] if scalar_only else y
                    w -= w.sum()/w.size
                center(x[0])
                center(dx[0])
                dx[0] -= x[0]*(weights*x[0]*dx[0]).sum()/(weights*x[0]**2).sum()
            src = Jet(x, norm(dx[0]), norm(dx[1:])).connect((), None, injection=lambda *_: (0, 0))
            base = normalize(src, *params, scalar_only=scalar_only)
            moved = normalize(Jet(x+dx), *params, scalar_only=scalar_only)
            tape = base.variation
            w, = tape.pullback(z)
            residual = (dual_product(z, moved.a-base.a)-dual_product(w, dx)).reshape(len(x), -1).sum(-1)
            r, g = tape.local(z)
            assert abs(residual[0]) <= r and norm(residual[1:]) <= g
            assert norm(moved.v-base.v) <= base.r
            assert norm(moved.j-base.j) <= base.g


def test_null_logit_shift_and_message_variation_with_tied_winners():
    from enerzyme.certification._orbit.jets import Jet, balls, dual_product, graph_attention, norm

    rng = np.random.default_rng(112)
    with flint.ctx.workprec(192):
        src, moved, perturb = [], [], []
        for i in range(6):
            shape = (4, 2) if i < 3 else (4, 9, 4)
            a = balls(rng.normal(size=shape))
            if i < 3:
                a[0] = balls([0., 0.])
            delta = balls(.003*rng.normal(size=shape))
            src.append(Jet(a, norm(delta[0]), norm(delta[1:])).connect((), None, injection=lambda *_: (0, 0)))
            moved.append(Jet(a+delta))
            perturb.append(delta)
        windows = [Jet(balls([[1.], [0.], [0.], [0.]])) for _ in range(3)]
        for eps in (flint.arb(.2), flint.arb(1.e-16)):
            x, y = [graph_attention(a[:3], windows, eps, a[3:]) for a in (src, moved)]
            z = balls(rng.normal(size=x.a.shape))
            predicted = sum(dual_product(u, v).reshape(len(z), -1).sum(-1)
                            for u, v in zip(x.variation.pullback(z), perturb, strict=True))
            residual = dual_product(z, y.a-x.a).reshape(len(z), -1).sum(-1) - predicted
            r, g = x.variation.local
            assert abs(residual[0]) <= norm(z[0])*r
            assert norm(residual[1:]) <= norm(z[0])*g + norm(z[1:])*r


def test_equal_world_tables_cancel_across_different_modules():
    from enerzyme.models.mp.equivariant.s2.grid import SO3Grid
    from enerzyme.certification._orbit.angular_output import reverse_remainder
    from enerzyme.certification._orbit.jets import Jet, Linear, balls
    from enerzyme.certification._orbit.network import product

    gen = np.random.default_rng(37)
    grid = SO3Grid(2, 2, resolution=8).double()
    with flint.ctx.workprec(160):
        x, y = [Jet(balls(gen.normal(size=(3, 9, 2)))) for _ in range(2)]
        readout = Linear(balls(gen.normal(size=(1, 18))))

        def run(p):
            f = product(grid.to_grid_mat, p)
            return readout(f(x, y, trace=True).view(-1))

        left = run(grid.from_grid_mat)
        same = run(grid.from_grid_mat.clone())
        other = run(1.01*grid.from_grid_mat)
        assert left.r > 1.e-10
        r, g = reverse_remainder(left+same.scale(-1))
        assert r < 1.e-38 and g < 1.e-38
        r, g = reverse_remainder(left+other.scale(-1))
        assert r > 1.e-10 and g > 1.e-10


def test_tolerance_uses_the_whole_orbit_upper_and_only_a_verified_lower():
    from enerzyme.certification.report import budget as _force_budget

    assert _force_budget(1., 1.)["status"] == "certified"
    assert _force_budget(1., .1)["status"] == "undetermined"
    assert _force_budget(1., .1, [.1, .2])["status"] == "undetermined"
    assert _force_budget(1., .3, [.1, .2])["status"] == "undetermined"
    assert _force_budget(1., .01, [.1, .2])["status"] == "violated"
    with pytest.raises(ArithmeticError):
        _force_budget(.01, 1., [.1, .2])


def test_assessment_replays_a_real_rotation_on_the_same_live_program():
    import json

    from enerzyme import assess, certify

    model = build(V2)
    graph = dict(Za=[8, 1, 1], Ra=[[.1, .1, .2], [.2, 1., .4], [.3, .55, 1.12]])
    screening = assess(model, dataset=graph, limits={"rotation_Fa": 0.})
    row = screening["sample"]["control_maxima"]["rotation"]["Fa"]
    assert screening["exceeded"] == ["rotation_Fa"]
    assert screening["metrics"]["rotation_Fa"] == row["value"] > 0.
    seeds = json.loads(json.dumps(row["poses"]))
    # A replay uses the two matrices only, never a prior estimate of the error.
    observed = row["value"]
    row["value"] = 123.
    report = certify(model, graph, method="rigorous", witness=seeds, bits=192,
                     observables="Fa", tolerance={"Fa": 0.})
    assert report.evidence["witness"]["Fa"]["poses"] == seeds
    assert report.status == report.checks["Fa"]["status"] == "violated"
    assert report.checks["Fa"]["lower"] == pytest.approx(observed, abs=2.e-11)
    with pytest.raises(ValueError, match="witness"):
        certify(model, graph, method="rigorous", witness=row)


def test_pair_only_can_disprove_a_limit_but_never_certify_it(tmp_path, monkeypatch):
    import json
    from enerzyme import certify
    from enerzyme.certification._orbit import proof
    from enerzyme.certification._witness import rotations
    from enerzyme.certification.frames import certify_frames
    from enerzyme.certification.journal import summarize_reports

    model = build(V2)
    graph = dict(Za=[8, 1, 1], Ra=[[.1, .1, .2], [.2, 1., .4], [.3, .55, 1.12]])
    for invalid in ({}, dict(witness=[], max_response=True), dict(search_rotations=0)):
        with pytest.raises(ValueError, match="witness_only"):
            certify(model, graph, method="rigorous", witness_only=True, **invalid)

    def forbidden(*args, **kwargs):
        pytest.fail("A pair replay does not propagate an all-rotation upper bound.")

    monkeypatch.setattr(proof, "compiled_reference", forbidden)
    poses = torch.stack(list(rotations(2))).tolist()
    file = tmp_path / "report.jsonl"
    opts = dict(method="rigorous", witness=poses, witness_only=True, tolerance={"Fa": 0.},
                observables=["E", "Fa"], bits=192)
    row, = certify_frames(model, [graph, graph], indices=[1], output=file, **opts)
    assert row.status == "violated" and row.metadata["frame"] == 1
    assert row.checks["E"]["status"] == "undetermined" and row.checks["Fa"]["upper"] is None
    assert "output" not in row.evidence and "lower bound" in row.summary()
    assert row.compare_rotations({"Fa": 100.})["Fa"]["orbit"] == "undetermined"
    assert row.compare_rotations({"Fa": 0.})["Fa"]["orbit"] == "violated"
    report = summarize_reports(file, rotation_budget={"Fa": 0.}, change_budget={"Fa": 0.})
    assert report["maxima"]["Fa.lower"]["frame"] == 1 and "Fa.upper" not in report["maxima"]
    assert json.loads(file.read_text())["checks"]["Fa"]["upper"] is None
    with pytest.raises(ValueError):
        list(certify_frames(model, [graph, graph], indices=[0], output=file, resume=True, **opts))


def test_reverse_only_path_charges_an_affine_boundary_and_handles_deep_schedules():
    from enerzyme.certification._orbit.angular_output import reverse_remainder
    from enerzyme.certification._orbit.jets import Jet, Source, balls

    with flint.ctx.workprec(160):
        arb = flint.arb
        radius = arb(1)/8
        wave = Jet(balls([[0.], [0.]]), radius, radius).track(
            {Source(radius, radius): balls([[1.], [0.]])}, arb(0), arb(0))
        assert wave.rem.r == 0
        out = Jet(wave.a, wave.r, wave.g).connect(
            (wave,), lambda z: (z,), injection=lambda *_: (arb(0), arb(0)))
        for _ in range(1100):
            out = out.scale(arb(1))
        assert reverse_remainder(out) == (radius, radius)
