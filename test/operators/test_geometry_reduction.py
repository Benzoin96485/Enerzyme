"""Regularized vector lengths retain the analytic contact limit at every orientation."""

from pathlib import Path

import pytest
import torch

from enerzyme.models.layers.geometry import DistanceLayer, radial_distance
from enerzyme.models.mp.basis.envelope import cosine_multiply_first
from enerzyme.models.mp.fusion_cost import program_signature
from enerzyme.models.pipeline import build_model
from enerzyme.models.presets import default_params


def derivatives(x):
    # Evaluate the real-valued derivatives in double, independently of
    # any particular choice of norm, reduction order or autograd graph.
    work = x.detach().double()
    length = (work.square().sum(-1) + 3e-30).sqrt()
    u = work / length[:, None]
    eye = torch.eye(3, dtype=work.dtype, device=x.device)
    h = (eye - u[:, None] * u[:, :, None]) / length[:, None, None]
    t = -(h[:, :, :, None] * u[:, None, None, :] + h[:, :, None, :] * u[:, None, :, None]
          + h[:, None, :, :] * u[:, :, None, None]) / length[:, None, None, None]
    return length, u, h, t


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_regularized_norm_at_contact_and_near_coordinate_planes(device, dtype):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA")
    # Independent per-axis square roots cause large cancelling terms in
    # the third derivative even when the total distance is nearly one.
    x = torch.tensor([[0., 0., 0.], [1e-16, -2e-15, 0.], [1., 0., 0.], [1., 1e-15, 1.],
                      [1e-3, 1e-15, 1.], [-1., 1e-16, 0.], [3., -1., 2.],
                      [0.6e-6, -0.79e-6, 0.], [0.6e-6, -0.81e-6, 0.]],
                     dtype=dtype, device=device, requires_grad=True)

    def diff(y):
        return torch.autograd.grad(y.sum(), x, create_graph=True)[0]

    length = radial_distance(x, "vector_norm")
    u = diff(length)
    h = torch.stack([diff(v) for v in u.unbind(1)], 1)
    t = torch.stack([torch.stack([diff(v) for v in row.unbind(1)], 1) for row in h.unbind(1)], 1)
    tol = 2e-6 if dtype == torch.float32 else 2e-14
    for actual, expected in zip((length, u, h, t), derivatives(x), strict=True):
        assert actual.isfinite().all()
        torch.testing.assert_close(actual.double(), expected, rtol=tol, atol=tol)
    torch.testing.assert_close(length, radial_distance(-x, "vector_norm"), rtol=0, atol=0)
    assert length[0] > 0 and u[0].count_nonzero() == 0
    assert radial_distance(x[:0], "vector_norm").shape == (0,)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_vector_distance_periodic_offsets_and_dtype(dtype):
    x = torch.tensor([[1., 2., 3.], [4., 5., -1.]], dtype=dtype)
    edges = torch.tensor([0, 1])
    shifts = torch.tensor([[-3., 0., 2.], [3., 0., -2.]], dtype=torch.double)
    distance = DistanceLayer("vector_norm")
    distance.with_vector_on()
    assert distance.get_output(x, edges, 1 - edges)["Dij"].dtype == dtype
    fields = distance.get_output(x, edges, 1 - edges, shifts)
    assert fields["Dij"].dtype == torch.double
    torch.testing.assert_close(fields["Dij"], torch.full((2,), 13. ** 0.5, dtype=torch.double))
    torch.testing.assert_close(fields["vij"][0], -fields["vij"][1])


def test_cosine_argument_order_and_both_endpoints():
    d = torch.tensor([-1., 0., 0.1, 2.55, 3.45, 5., 5.1], requires_grad=True)
    values = cosine_multiply_first(d, 5.)
    torch.testing.assert_close(values[2:5], (torch.cos(d[2:5] * torch.pi / 5.) + 1.) / 2., rtol=0, atol=0)
    grad, = torch.autograd.grad(values.sum(), d, create_graph=True)
    mask = (d <= 0) | (d >= 5)
    assert not grad[mask].count_nonzero() and not torch.autograd.grad(grad.sum(), d)[0][mask].count_nonzero()
    torch.testing.assert_close(cosine_multiply_first(d + 1, 6., 1.), values)


@pytest.mark.parametrize("backend", ["native", "recipe"])
def test_reduction_is_a_pipeline_choice_with_distinct_timing_keys(backend):
    old = build_model("et", build_params=dict(block_backend=backend), verbose=0)
    new = build_model("et", build_params=dict(block_backend=backend, distance_reduction="vector_norm"), verbose=0)
    assert old.pre_sequence[0].distance_reduction == "sum_squares"
    assert "distance_reduction" not in vars(old.pre_sequence[0])
    assert new.pre_sequence[0].distance_reduction == "vector_norm"
    new.load_state_dict(old.state_dict(), strict=True)
    params, layers = default_params("et")
    params.update(block_backend=backend, cutoff_fn="cosine_multiply_first")
    layers.insert(0, dict(name="Distance", params=dict(distance_reduction="vector_norm")))
    both = build_model("et", layers, params, verbose=0)
    assert both.pre_sequence[0].distance_reduction == "vector_norm"
    assert both.pre_sequence[1].cutoff_fn is cosine_multiply_first
    assert len({program_signature(net) for net in (old, new, both)}) == 3
    with pytest.raises(ValueError, match="distance_reduction"):
        build_model("et", build_params=dict(distance_reduction="invalid"), verbose=0)


def test_explicit_edge_window_keeps_separate_replay_records():
    from enerzyme.models.mp.recipe import load_recipe

    def signature(kind):
        params, layers = default_params("recipe")
        spec = load_recipe(Path(__file__).parents[2] / "enerzyme/config/recipes/scalar.yaml")
        spec.update(schema=2, channels=8, num_rbf=5, window_input="edge_envelope_weight")
        params.update(recipe=spec, dim_embedding=8, num_rbf=5)
        layers.insert(2, dict(name="EdgeEnvelope", params=dict(kind=kind)))
        return program_signature(build_model("recipe", layers, params, verbose=0))

    assert signature("cosine") != signature("cosine_multiply_first")
