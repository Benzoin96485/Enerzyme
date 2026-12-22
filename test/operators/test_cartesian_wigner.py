"""Cartesian Wigner polynomials and implementation selection in the fused backend."""
import pytest
import torch
from e3nn import o3

from enerzyme.models.mp.equivariant.rotation import SO3RotationFused, edge_rotation
from enerzyme.models.mp.equivariant.rotation.wigner_cartesian import CartesianWigner
from enerzyme.models.mp.equivariant.rotation.wigner_cg import wigner_from_cg
from enerzyme.models.mp.equivariant.rotation.wigner_jd import wigner_from_rotation_matrix


devices = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))]


def derivatives(result, inputs, probe):
    g, = torch.autograd.grad(result, inputs, probe, create_graph=True, retain_graph=True)
    mixed = torch.autograd.grad(g.square().mean(), (inputs, probe), retain_graph=True)
    return result, g, mixed


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("degree", [1, 2, 3])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_cartesian_random_frames_poles_and_mixed_derivatives(degree, dtype, device):
    torch.manual_seed(428)
    layer = CartesianWigner(degree).to(device=device, dtype=dtype)
    base = o3.rand_matrix(27, dtype=dtype)
    base[0] = torch.eye(3, dtype=dtype)
    base[1] = torch.diag(torch.tensor([-1., -1., 1.], dtype=dtype))
    base[2:6] = o3.matrix_x(torch.tensor([1e-8, 1e-5, torch.pi - 1e-5, torch.pi - 1e-8], dtype=dtype))
    angles = torch.zeros(3, len(base), device=device, dtype=dtype, requires_grad=True)
    a, b, c = angles.unbind()
    frame = o3.matrix_x(a) @ o3.matrix_y(b) @ o3.matrix_z(c) @ base.to(device)
    reference = wigner_from_rotation_matrix(frame, degree)
    probe = torch.randn_like(reference, requires_grad=True)
    expected = derivatives(reference, angles, probe)
    tol = 4e-5 if dtype == torch.float32 else 2e-12
    for actual in (layer(frame), layer.from_edge_frame(frame), wigner_from_cg(frame, degree)):
        torch.testing.assert_close(derivatives(actual, angles, probe), expected, rtol=tol, atol=tol)


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("degree,order", [(1, 1), (2, 0), (2, 1), (3, 2)])
def test_internal_frame_and_checkpoint(degree, order, device):
    torch.manual_seed(481)
    old = SO3RotationFused(degree, order).double().to(device)
    new = SO3RotationFused(degree, order, use_cartesian=True).double().to(device)
    new.load_state_dict(old.state_dict(), strict=True)
    old.load_state_dict(new.state_dict(), strict=True)
    x = torch.cat((torch.eye(3), -torch.eye(3), torch.randn(17, 3))).double().to(device).requires_grad_()

    def run(op, vectors):
        return edge_rotation(vectors, degree, op, mmax=order)

    expected = run(old, x)
    actual = run(new, x)
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
    probe = torch.randn_like(actual.wigner, requires_grad=True)
    torch.testing.assert_close(derivatives(actual.wigner, x, probe),
                               derivatives(expected.wigner, x, probe), rtol=1e-10, atol=1e-10)
    torch.testing.assert_close(run(new, x[:0]), run(old, x[:0]))
    for length in (0., 1e-30, 1e-10):
        torch.testing.assert_close(run(new, x * length), run(old, x * length), atol=1e-11, rtol=1e-11)


def test_explicit_nonrotations_and_fallbacks():
    torch.manual_seed(482)
    x = torch.randn(8, 3)
    frame = torch.randn(8, 3, 3, requires_grad=True)
    old = SO3RotationFused(2, 1)
    new = SO3RotationFused(2, 1, use_cartesian=True)
    probe = torch.randn(8, 9, 9, requires_grad=True)
    results = [edge_rotation(x, 2, op, frame=frame).wigner for op in (old, new)]
    torch.testing.assert_close(*(derivatives(y, frame, probe) for y in results), rtol=0., atol=0.)
    torch.testing.assert_close(new.for_edges(frame), old.for_edges(frame), rtol=0., atol=0.)
    with torch.autocast("cpu"):
        torch.testing.assert_close(edge_rotation(x, 2, old), edge_rotation(x, 2, new), rtol=0., atol=0.)
    for degree, masked in ((0, False), (4, False), (2, True)):
        ops = [SO3RotationFused(degree, 0, masked, use_cartesian=enabled) for enabled in (False, True)]
        torch.testing.assert_close(*(edge_rotation(x, degree, op) for op in ops), rtol=0., atol=0.)


def test_equiformer_v3_doublet_force_loss():
    from scripts.benchmarks.operators.bench_cartesian_wigner import model_step, models_and_batch

    models, batch = models_and_batch(torch.float64, "cpu")
    for training in (False, True):
        old, new = (model_step(model.train(training), batch) for model in models)
        assert torch.linalg.vector_norm(old[1]) > 0
        assert not training or len(old) > 2
        torch.testing.assert_close(old, new, rtol=2e-9, atol=2e-9)
