"""Independent pose replay and cancellation in an orbit transfer."""

import numpy as np
import pytest
import torch

flint = pytest.importorskip("flint")


def test_batched_search_rotates_image_offsets_and_refines_on_so3():
    from enerzyme.certification._orbit.proof import enclose, rotation
    from enerzyme.certification._witness import evaluate, farthest, rotations, search
    from scripts.rotation_orbit.__main__ import example

    def toy(data):
        x, i, j = (data[k] for k in ("Ra", "idx_i", "idx_j"))
        d = x[i] + data["offsets"] - x[j]
        e = d[:, 0].square().view(-1, 2).sum(1)
        return dict(E=e, Fa=-torch.autograd.grad(e.sum(), x)[0])

    data = example("image")
    qs = torch.stack(list(rotations(4)))
    e, f = evaluate(toy, data, qs)
    d = data["Ra"][0] + data["offsets"][0] - data["Ra"][1]
    torch.testing.assert_close(e, 2*(qs[:, :, 0]@d).square())
    assert (f.view(4, 2, 3).sum(1) == 0).all()
    assert farthest(torch.tensor([[1.], [1.+1.e-13], [1.-1.e-13]], dtype=torch.double)) == [1, 2]
    result = search(toy, data, count=64, steps=10)
    assert result["energy_search"]["refined"] == pytest.approx(float(2*d.dot(d)), rel=.001)
    with pytest.raises(ValueError, match="Degenerate"):
        rotation(np.zeros((3, 3)))
    with pytest.raises(ValueError, match="Degenerate"):
        enclose(toy, data, np.zeros((2, 3, 3)))


@pytest.mark.parametrize("swapped", [True, False])
def test_stored_frame_and_full_differential_match_torch(swapped):
    from enerzyme.certification._orbit.frames import Frame
    from enerzyme.certification._orbit.jets import balls
    from enerzyme.models.mp.equivariant.rotation.so3_rotation import init_edge_rot_mat
    from enerzyme.models.mp.equivariant.rotation.wigner_jd import _Jd, wigner_from_rotation_matrix

    x = torch.tensor([.1, 2., .3] if swapped else [2., .1, .3], dtype=torch.double)

    def actual(v):
        r = init_edge_rot_mat(v[None])
        assert bool(abs(r[0, 1, 1]) > .95) == swapped
        return wigner_from_rotation_matrix(r, 2)[0, [0, 2, 6, 3, 7, 1, 5, 8, 4]]

    with flint.ctx.workprec(192):
        frame = Frame(balls(np.vstack([x.numpy(), np.eye(3)])), flint.arb(1),
                      tables=[balls(t.numpy()) for t in _Jd[1:3]])
        w = torch.tensor(frame.w.astype(float))
        torch.testing.assert_close(w[0], actual(x), rtol=1e-13, atol=1e-13)
        jac = torch.autograd.functional.jacobian(actual, x)
        torch.testing.assert_close(w[1:], jac.movedim(-1, 0), rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize("site", [None, 0, 1])
def test_efa_pose_pair_is_inside_the_orbit_bound(site):
    from enerzyme.certification._orbit.proof import compiled_reference, enclose
    from enerzyme.certification._witness import evaluate, rotations
    from scripts.rotation_orbit.__main__ import build_recipe_model, example
    from scripts.rotation_orbit.directions import EFA, excite, variant

    model = build_recipe_model(EFA)
    excite(model, .01, site=site)
    model = variant(model, 26)
    data = example("image")
    pair = torch.stack(list(rotations(2)))
    e, f = evaluate(model, data, pair)
    with flint.ctx.workprec(192):
        result = enclose(model, data, pair.numpy())
        report = {}
        compiled_reference(model, data, report)
    for i, call in enumerate((1, 3)):
        exit_bound = report[f"{call}.nonlocal{i}.delta"]["jacobian"]
        assert (exit_bound > 0) == (site is None or site == i)
    for name, key, values in (("energy", "value", e), ("force", "jacobian", f)):
        lo, hi = result[name]
        assert 0 < lo <= hi <= report["energy"][key] < 1.e-2
        assert hi-lo < 1.e-20
        assert (values[0]-values[1]).norm().item() == pytest.approx(lo, abs=2.e-14)


def test_shared_score_has_one_signed_coefficient_through_a_smooth_branch():
    from enerzyme.certification._orbit.jets import Jet, Linear, Source, activate, balls, cat, multiply

    with flint.ctx.workprec(160):
        arb = flint.arb
        source = Source(arb(.01), arb(.02))
        a = balls([[1.], [-.5]])
        coeff = balls([[1.], [0.]])
        x = Jet(a, source.r, source.g).track({source: coeff}, arb(0), arb(0))
        affine = Linear(balls([[1., -1.]]), balls([.7]))(cat([x, x]))
        assert affine.r == affine.g == 0
        assert affine.v[0] == arb(.7)

        def branch(t):
            return multiply(activate(t), t) + t.scale(arb(-1))

        center = branch(x)
        for sign in (-1, 1):
            y = branch(Jet(a+balls([[.01], [sign*.02]])))
            assert abs(y.v[0]-center.v[0]) <= center.r
            assert abs(y.j[0, 0]-center.j[0, 0]) <= center.g


def test_regularized_oblique_normalization_keeps_the_identity_term():
    from enerzyme.certification._orbit.jets import Jet, balls, norm
    from enerzyme.certification._orbit.normalization import normalize

    # The rank-one term has norm sqrt(164)/15 < 1. The regularized
    # complement applied to this unit tangent nevertheless expands it.
    with flint.ctx.workprec(160):
        arb = flint.arb
        a = balls([[[0], [1], [1]], [[0], [0], [0]]])
        args = balls([[1], [1], [9]]), balls([1]), balls([0]), 5.
        bound = normalize(Jet(a, arb(0), arb(1)), *args, scalar_only=True)
        a[1, 1, 0], a[1, 2, 0] = arb(4)/5, -arb(3)/5
        actual = normalize(Jet(a), *args, scalar_only=True)
        assert 1/arb(15).sqrt() < norm(actual.j) <= bound.g
