"""Extra checks for the optional Arb proof experiment."""

import numpy as np
import pytest
import torch

from enerzyme.models.mp.equivariant.rotation import init_edge_rot_mat
from enerzyme.models.mp.equivariant.rotation.wigner_jd import _Jd, wigner_from_rotation_matrix
from enerzyme.models.mp.ops.attention import attention_weights

flint = pytest.importorskip("flint")
arb, ctx = flint.arb, flint.ctx


@pytest.mark.parametrize("axis", [[0.3, 0.61, 1.1], [0.03, 0.97, -0.04]])
def test_cartesian_reference_in_both_jd_charts(axis):
    from enerzyme.certification._orbit.frames import Frame, jd_residual
    from enerzyme.certification._orbit.jets import balls

    def wigner(v):
        return wigner_from_rotation_matrix(init_edge_rot_mat(v[None]), 2)[0, [0, 2, 6, 3, 7, 1, 5, 8, 4]]

    with ctx.workprec(128):
        jd = jd_residual(_Jd[1].numpy(), _Jd[2].numpy())
        assert 0 < jd < 1e-14
        frame = Frame(balls(np.vstack([axis, np.eye(3)])), jd)
        v = torch.tensor(axis, dtype=torch.double)
        j = torch.autograd.functional.jacobian(wigner, v)
        np.testing.assert_allclose(frame.w[0].astype(float), wigner(v).numpy(), atol=2e-14)
        np.testing.assert_allclose(frame.w[1:].astype(float), j.movedim(-1, 0).numpy(), atol=3e-14)
        with pytest.raises(ValueError, match="clamp"):
            Frame(balls(np.vstack([np.zeros(3), np.eye(3)])), jd)


@pytest.mark.parametrize("count", [1, 3])
def test_detached_maximum_survives_a_tie_and_nonzero_epsilon(count):
    from enerzyme.certification._orbit.jets import Jet, balls, graph_attention

    rng = np.random.default_rng(159)
    z = rng.normal(size=(2, count, 4))
    z[0, :, 0] = 1
    window = rng.uniform(0.1, 0.8, size=(2, count, 1))
    values = rng.normal(size=(2, count, 2, 8))

    def attention(t, w, v, *, detach=True):
        p = attention_weights(
            t, torch.zeros(count, dtype=torch.long), 1, normalization="graph_softmax", cutoff=w, eps=0.3,
            detach_max=detach,
        )
        return (p[:, None, :, None] * v.reshape(count, 2, 4, 2)).reshape(count, 2, 8).sum(0)

    tensors = [torch.from_numpy(a) for a in (z, window, values)]
    value, tangent = torch.autograd.functional.jvp(
        attention, tuple(a[0] for a in tensors), tuple(a[1] for a in tensors)
    )
    with ctx.workprec(128):
        logits, windows, messages = [
            [Jet(balls(row)) for row in a.swapaxes(0, 1)] for a in (z, window, values)
        ]
        output = graph_attention(logits, windows, arb(0.3), messages)
        np.testing.assert_allclose(
            output.a.astype(float), np.stack([value.numpy(), tangent.numpy()]), atol=1e-14
        )
        branches = []
        total = graph_attention(logits, windows, arb(0.3), messages, max_response=branches)
        assert branches == [count, 1, 1, 1]
        _, true_jvp = torch.autograd.functional.jvp(
            lambda *x: attention(*x, detach=False), tuple(a[0] for a in tensors), tuple(a[1] for a in tensors)
        )
        # At a tie torch uses one convex combination of maximizing branches.
        for ball, ref in zip(total.j.flat, true_jvp.numpy().flat, strict=True):
            assert float(ball.lower()) - 1e-14 <= ref <= float(ball.upper()) + 1e-14
        assert 1e-4 < np.linalg.norm(true_jvp.numpy() - tangent.numpy()) <= float(total.gap)

        # Change the maximizing edge on a tied head. The window is fixed.
        def perturb(rows):
            moved = []
            for row in rows:
                delta = 1e-4 * rng.normal(size=row.a.shape)
                row.r = arb(1.01 * np.linalg.norm(delta[0]))
                row.g = arb(1.01 * np.linalg.norm(delta[1:]))
                moved.append(Jet(row.a + balls(delta)))
            return moved

        moved_logits, moved_messages = perturb(logits), perturb(messages)
        shifted = graph_attention(moved_logits, windows, arb(0.3), moved_messages)
        bounded = graph_attention(logits, windows, arb(0.3), messages)
        assert np.linalg.norm((shifted.v - bounded.v).astype(float)) <= float(bounded.r)
        assert np.linalg.norm((shifted.j - bounded.j).astype(float)) <= float(bounded.g)
        restored = graph_attention(logits, windows, arb(.3), messages, max_response=[])
        moved = graph_attention(moved_logits, windows, arb(.3), moved_messages, max_response=[])
        assert np.linalg.norm((moved.j - restored.j).astype(float)) <= float(restored.g)
        assert np.linalg.norm((moved.j - shifted.j).astype(float)) <= float(restored.gap)
        windows[0].v[0] = arb(0)
        with pytest.raises(ValueError, match="positive"):
            graph_attention(logits, windows, arb(0.3), messages)


@pytest.mark.parametrize("zero_radial", [False, True])
def test_joint_score_includes_radial_tangent_and_head_centering(zero_radial):
    from enerzyme.certification._orbit.jets import Jet, Linear, balls
    from enerzyme.certification._orbit.scores import normalized_scores

    gen = torch.Generator().manual_seed(27)

    def rand(*shape):
        return torch.randn(*shape, generator=gen, dtype=torch.double)

    x, gate = rand(4, 7), rand(4, 7)
    if zero_radial:
        gate[0].zero_()
    weight, offset = rand(12, 7), rand(12)
    gain, bias, score = rand(4), rand(4), rand(3, 4)
    delta = rand(*x.shape) * 1e-5

    def logits(v, w):
        a = torch.nn.functional.linear(v * w, weight, offset).view(3, 4)
        z = torch.nn.functional.layer_norm(a, (4,), gain, bias, 1e-5)
        return ((0.2 * z + 0.8 * torch.nn.functional.silu(z)) * score).sum(-1)

    def reference(v):
        rows = [logits(v[0], gate[0])]
        for dv, dr in zip(v[1:], gate[1:], strict=True):
            rows.append(torch.autograd.functional.jvp(logits, (v[0], gate[0]), (dv, dr))[1])
        return torch.stack(rows).numpy()

    with ctx.workprec(160):

        def convert(t):
            return balls(t.numpy())

        features = Jet(convert(x), arb(1.01 * delta[0].norm().item()), arb(1.01 * delta[1:].norm().item()))
        radial = Jet(convert(gate))
        args = (
            Linear(convert(weight), convert(offset)),
            convert(gain),
            convert(bias),
            1e-5,
            arb(0.2),
            convert(score),
        )
        actual = normalized_scores(features, radial, *args)
        before = reference(x)
        np.testing.assert_allclose(actual.a.astype(float), before, atol=1e-13, rtol=1e-13)
        change = reference(x + delta) - before
        assert np.linalg.norm(change[0]) <= float(actual.r)
        assert 0 < np.linalg.norm(change[1:]) <= float(actual.g)
        if zero_radial:
            # A zero gate can have a nonzero Cartesian derivative.
            assert actual.r == 0
        radial.g = arb(1)
        with pytest.raises(ValueError, match="invariant radial gates"):
            normalized_scores(features, radial, *args)


def test_weighted_normalization_encloses_value_and_jacobian_perturbations():
    from enerzyme.certification._orbit.jets import Jet, balls
    from enerzyme.certification._orbit.normalization import normalize

    rng = np.random.default_rng(13)
    a, e = rng.normal(size=(2, 4, 3, 8))
    e *= 1e-3
    with ctx.workprec(128):
        w = balls([[1 / 8], [1 / 24], [1 / 24]])
        args = w, balls(rng.normal(size=(3, 8))), balls(np.zeros((3, 8))), 1e-5
        center = normalize(Jet(balls(a), arb(0.01), arb(0.02)), *args, scalar_only=True)
        other = normalize(Jet(balls(a + e)), *args, scalar_only=True)
        assert np.linalg.norm(e[0]) < 0.01 and np.linalg.norm(e[1:]) < 0.02
        assert 0 < np.linalg.norm((other.v - center.v).astype(float)) < float(center.r)
        assert 0 < np.linalg.norm((other.j - center.j).astype(float)) < float(center.g)


def test_single_fourier_mode_has_exact_speed_and_amplitude():
    from enerzyme.certification._orbit.angular import Fourier
    from enerzyme.certification._orbit.jets import zeros

    with ctx.workprec(128):
        s, p = zeros((1, 9)), zeros((9, 1))
        s[0, 7], p[0, 0] = arb(1), arb(1)
        x, y = zeros((2, 9, 1)), zeros((2, 9, 1))
        x[0, 7, 0] = y[0, 7, 0] = arb(1)
        x[1, 7, 0] = arb(3)
        # The scalar coefficient is cos(2 theta)^2.
        r, g, speed = Fourier(s, p).bound(x, y)
        for found, exact in zip((r, g, speed), (1, 3, 2), strict=True):
            assert found.upper() >= exact and found.upper() < arb(exact) + arb("1e-24")


@pytest.mark.parametrize("scalar_only", [True, False])
def test_composed_grid_enclosure_with_perturbed_hidden_feature_and_derivative(scalar_only):
    from enerzyme.certification._orbit.jets import Jet, Linear, activate, balls, multiply
    from enerzyme.certification._orbit.network import degree_linear, product, scalar
    from enerzyme.certification._orbit.ffn_grid import gated_grid

    rng = np.random.default_rng(54)

    def rand(*shape):
        return rng.standard_normal(shape) * 0.2

    s, p = rand(14, 9), rand(9, 14)
    if scalar_only:
        s[:, 1:], p[1:] = 0, 0

    class NoBias:
        bias = None

    with ctx.workprec(128):
        world = product(torch.from_numpy(s), torch.from_numpy(p))
        up = [Linear(balls(rand(8, 2))) for _ in range(3)]
        down = [Linear(balls(rand(2, 4))) for _ in range(3)]
        gate = Linear(balls(rand(4, 2)))
        x = Jet(balls(rand(3, 9, 2)), arb(1e-5), arb(2e-5))

        def grid(x):
            a = degree_linear(x, NoBias, up)
            left, right = a.part(slice(4)), a.part(slice(4, None))
            raw = gate(scalar(x))
            h = activate(raw, sigmoid=True)
            y = world(left, right)
            z = degree_linear(multiply(y, h), NoBias, down)
            return gated_grid(x, gate, up, down, left, right, h, raw, world, y, z)

        base = grid(x)
        # A half turn about y, in increasing degree then signed order.
        rot = balls([1, -1, 1, -1, 1, -1, 1, -1, 1])[:, None]
        dx = rand(*x.a.shape) * 1e-6
        assert np.linalg.norm(dx[0]) < float(x.r) and np.linalg.norm(dx[1:]) < float(x.g)
        moved = grid(Jet((x.a + balls(dx)) * rot))
        delta = (moved.a - base.a * rot).astype(float)
        assert 0 < np.linalg.norm(delta[0]) <= float(base.r)
        assert 0 < np.linalg.norm(delta[1:]) <= float(base.g)
