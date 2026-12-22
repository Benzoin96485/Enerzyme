"""SO(2) first-order product against a frame-free Cartesian contraction."""

import numpy as np
import torch

from enerzyme.models.ff import build_model
from enerzyme.models.mp.equivariant.rotation.axial import build_so2_wigner_frames
from enerzyme.models.mp.equivariant.so2.paths import path_layout, wigner_3j_wonorm
from enerzyme.models.mp.recipe.axial import AxialFrame, _product
from enerzyme.diagnostics.audit.forces import _activate_zero_matrices
from enerzyme.diagnostics.harness import forward, make_batch


def _cartesian(x, value):
    paths, _ = path_layout(range(3), 1, range(3))
    terms = []
    for path in paths:
        start = path.start_idx_l1
        part = value[:, start:start + 2 * path.l1 + 1]
        cg = wigner_3j_wonorm(path.l1, 1, path.l3)
        terms.append(torch.einsum("nic,nj,ijk->nkc", part, x.squeeze(-1), cg))
    return torch.cat(terms, dim=1)


def test_axial_products_at_poles_and_short_nonzero_directions():
    frame = AxialFrame(2).double().eval()
    x = torch.tensor([[0., 1., 0.], [0., -1., 0.], [.002, 1., .001], [.002, -1., .001],
                      [.2, 1., .1], [2e-7, 1e-6, 1e-7], [.6, .4, -.5]], dtype=torch.double).unsqueeze(-1)
    value = torch.arange(1, 10, dtype=x.dtype).view(1, 9, 1).expand(len(x), -1, -1)

    def f(pos):
        return _product(pos, value, frame(pos))

    # The sparse path weights are stored in FP32. Include the chart
    # restoration and the shared multiplicity blocks in the comparison.
    for axis in torch.eye(3, dtype=x.dtype):
        v = axis[:, None].expand_as(x)
        result, derivative = torch.autograd.functional.jvp(f, x, v)
        torch.testing.assert_close(result, _cartesian(x, value), atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(derivative, _cartesian(v, value), atol=2e-6, rtol=2e-6)
        step = 1e-6 * x.norm(dim=1, keepdim=True)
        slope = (f(x + step*v) - f(x - step*v)) / (2 * step)
        torch.testing.assert_close(derivative, slope, atol=1e-7, rtol=1e-7)


def test_origin_linear_extension_including_feature_and_mixed_derivatives():
    frame = AxialFrame(2).double()
    origin = torch.zeros(1, 3, 1, dtype=torch.double, requires_grad=True)
    value = torch.arange(1, 10, dtype=origin.dtype).view(1, 9, 1).requires_grad_()

    def derivatives(out):
        dx, dh = torch.autograd.grad(out.sum(), (origin, value), create_graph=True)
        mixed, = torch.autograd.grad(dx.sum(), value)
        return out, dx, dh, mixed

    expected = derivatives(_cartesian(origin, value))
    assert expected[1].abs().max() > .1
    for training in (True, False):
        frame.train(training)
        actual = derivatives(_product(origin, value, frame(origin)))
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-6)
        torch.testing.assert_close(actual[0], expected[0], atol=1e-13, rtol=0)
        torch.testing.assert_close(actual[2], expected[2], atol=1e-13, rtol=0)


def test_equal_independent_positions_keep_their_own_frame_derivatives():
    x = torch.tensor([[.1, 1., -.1]], dtype=torch.double, requires_grad=True)
    y = x.detach().clone().requires_grad_()
    frames = build_so2_wigner_frames(x, y, 2)
    dx, dy = torch.autograd.grad(frames["wigner_exp"].sum(), (x, y), allow_unused=True, create_graph=True)
    assert dx is None and dy.norm() > 0
    assert torch.isfinite(torch.autograd.grad(dy.sum(), y)[0]).all()
    shared = build_so2_wigner_frames(x, x, 2, training=True)
    assert shared["wigner"] is shared["wigner_exp"]


def test_e2former_v2_force_at_and_near_the_axis_and_center():
    # Exactly representable coordinates put atom zero at the intended
    # centered position. Perturb that atom only, allowing the mean to move.
    def evaluate(model, pos):
        sample = dict(Ra=pos, Za=np.array([1, 6, 8, 1, 7]), N=5, Q=0., S=0.)
        result = forward(model, make_batch([sample]), torch.float64)
        return result["E"].sum().item(), result["Fa"][0, 0].item()

    torch.manual_seed(105)
    native = build_model("e2former_v2", build_params={"block_backend": "native"}, verbose=0).double().eval()
    _activate_zero_matrices(native, .02)
    bound = build_model("e2former_v2", build_params={"block_backend": "recipe"}, verbose=0).double().eval()
    bound.load_state_dict(native.state_dict(), strict=True)
    for first in ([2**-9, 1.5, 2**-10], [0., 1.5, 0.], [0., 0., 0.]):
        pos = np.array([first, [1.25, -.5, .375], [-.25, .125, 1.375], [-1.375, -.625, -.25], [0., 0., 0.]])
        pos[-1] = -pos.sum(axis=0)
        step = np.zeros_like(pos)
        step[0, 0] = 2e-6
        energy, force = evaluate(native, pos)
        slope = (evaluate(native, pos + step)[0] - evaluate(native, pos - step)[0]) / (2 * step[0, 0])
        assert abs(force + slope) < 1e-7
        torch.testing.assert_close(evaluate(bound, pos), (energy, force), rtol=1e-11, atol=1e-11)
