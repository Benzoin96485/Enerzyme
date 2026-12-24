"""Projection-free Euclidean attention and its compatibility with native EFA."""

import math

import pytest
import torch

from enerzyme.models.mp.nonlocal_ import (
    EuclideanAttentionAggregate, EuclideanFastAttention, frequency_init,
    lebedev_tensors, linear_efa_aggregate, validate_efa_aggregate,
)


def _derivatives(output, positions, inputs):
    first = torch.autograd.grad(output.square().sum(), (positions, *inputs), create_graph=True)
    second = torch.autograd.grad(first[0].square().sum(), (positions, *inputs))
    return output, first, second


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_explicit_projections_match_native_forward_and_force_loss(dtype):
    torch.manual_seed(91)
    native = EuclideanFastAttention(7, num_features_qk=6, num_features_v=5, lebedev_num=50).to(dtype)
    aggregate = EuclideanAttentionAggregate(6, lebedev_num=50).to(dtype)
    assert not list(aggregate.parameters())
    assert tuple(aggregate.state_dict()) == ("frequencies",)
    assert tuple(native.state_dict()) == (
        "frequencies", "proj_q.weight", "proj_k.weight", "proj_v.weight",
    )
    # The old checkpoint stores a persistent frequency vector and three
    # bias-free linear maps initialized in Q, K, V order.
    torch.manual_seed(91)
    checkpoint = {"frequencies": frequency_init(6, math.pi, 10).to(dtype)}
    for name, width in (("proj_q", 6), ("proj_k", 6), ("proj_v", 5)):
        checkpoint[name + ".weight"] = torch.nn.Linear(7, width, bias=False).weight.to(dtype)
    torch.testing.assert_close(native.state_dict(), checkpoint, rtol=0, atol=0)
    native.load_state_dict(checkpoint, strict=True)
    aggregate.load_state_dict({"frequencies": native.frequencies}, strict=True)

    features = torch.randn(6, 7, dtype=dtype, requires_grad=True)
    positions = torch.randn(6, 3, dtype=dtype, requires_grad=True)
    batch = torch.tensor([0, 1, 0, 1, 1, 0])
    inputs = (features, *native.parameters())
    expected = _derivatives(native(features, positions, batch, 2), positions, inputs)
    q, k, v = (projection(features) for projection in (native.proj_q, native.proj_k, native.proj_v))
    actual = _derivatives(aggregate(q, k, v, positions, batch, 2), positions, inputs)
    assert actual[0].shape == (6, 5)
    assert actual[0].abs().max() > 0 and actual[1][0].abs().max() > 0
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_compiled_aggregate_matches_relative_pairwise_kernel_and_mixed_gradients():
    # Evaluate relative-coordinate rotations directly for each pair. This
    # reference uses neither linear attention nor the production RoPE helper.
    torch.manual_seed(21)
    aggregate = EuclideanAttentionAggregate(6, lebedev_num=14, max_frequency=2.5, max_length=4).double()
    q, k, v, positions = [
        torch.randn(5, width, dtype=torch.float64, requires_grad=True) for width in (6, 6, 3, 3)
    ]
    batch = torch.tensor([0, 2, 0, 2, 2])
    directions, weights = lebedev_tensors(14, dtype=torch.float64)
    relative = positions[:, None] - positions[None, :]
    phase = torch.einsum("ijd,md,f->ijmf", relative, directions, aggregate.frequencies)
    qe, qo = q[:, None, ::2], q[:, None, 1::2]
    ke, ko = k[None, :, ::2], k[None, :, 1::2]
    dot, cross = qe * ke + qo * ko, qe * ko - qo * ke
    rotated = dot[:, :, None] * phase.cos() + cross[:, :, None] * phase.sin()
    scores = torch.einsum("ijmf,m->ij", rotated, weights) / math.sqrt(6)
    expected = scores.masked_fill(batch[:, None] != batch[None, :], 0) @ v
    compiled = torch.compile(aggregate, backend="eager", fullgraph=True)
    actual = compiled(q, k, v, positions, batch, num_graphs=4)
    torch.testing.assert_close(
        _derivatives(actual, positions, (q, k, v)),
        _derivatives(expected, positions, (q, k, v)),
        atol=1e-10, rtol=1e-10,
    )


def test_interleaved_molecules_are_isolated_and_independently_translation_invariant():
    torch.manual_seed(37)
    aggregate = EuclideanAttentionAggregate(4, lebedev_num=50).double()
    q, k, v, positions = [torch.randn(7, width, dtype=torch.float64) for width in (4, 4, 5, 3)]
    batch = torch.tensor([2, 0, 0, 2, 0, 2, 2])
    baseline = aggregate(q, k, v, positions, batch)
    shifted = positions + torch.randn(3, 3, dtype=positions.dtype)[batch]
    torch.testing.assert_close(aggregate(q, k, v, shifted, batch, 4), baseline)
    for group in (0, 2):
        mask = batch == group
        single = aggregate(q[mask], k[mask], v[mask], positions[mask], torch.zeros_like(batch[mask]))
        torch.testing.assert_close(single, baseline[mask])
    positions[batch == 2] *= 2
    changed = aggregate(q, k, v, positions, batch)
    torch.testing.assert_close(changed[batch == 0], baseline[batch == 0], atol=0, rtol=0)
    assert not torch.allclose(changed[batch == 2], baseline[batch == 2])


def test_grid_widening_and_native_trainable_frequency_autocast():
    torch.manual_seed(19)
    aggregate = EuclideanAttentionAggregate(4, lebedev_num=50)
    inputs = [torch.randn(3, width, dtype=torch.float64) for width in (4, 4, 3, 3)]
    batch = torch.zeros(3, dtype=torch.long)
    widened_call = aggregate(*inputs, batch)
    aggregate.double()
    original_grid = lebedev_tensors(50, dtype=torch.float64)
    torch.testing.assert_close((aggregate._grid_u, aggregate._grid_w), original_grid, atol=0, rtol=0)
    torch.testing.assert_close(widened_call, aggregate(*inputs, batch), atol=0, rtol=0)

    native = EuclideanFastAttention(4, lebedev_num=50, frequencies_trainable=True)
    assert "frequencies" in dict(native.named_parameters())
    features = torch.randn(3, 4)
    positions = inputs[-1].float()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        expected = linear_efa_aggregate(
            native.proj_q(features), native.proj_k(features), native.proj_v(features), positions,
            native.frequencies, *lebedev_tensors(50), batch, num_graphs=1,
        )
        actual = native(features, positions, batch, num_graphs=1)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert torch.autograd.grad(actual.sum(), native.frequencies)[0].abs().max() > 0


@pytest.mark.parametrize("options,field", [
    ({"num_features_qk": n}, "num_features_qk") for n in (0, -2, 3, True, 4.0)
] + [
    ({"lebedev_num": 6000}, "lebedev_num"),  # frequency lookup only, no packaged grid
    ({"lebedev_num": 7, "max_frequency": 1}, "lebedev_num"),
    ({"lebedev_num": 14}, "max_frequency"),
    ({"lebedev_num": 50.0}, "lebedev_num"),
    ({"max_length": 0}, "max_length"),
    ({"max_length": float("inf")}, "max_length"),
    ({"max_length": True}, "max_length"),
    ({"max_frequency": -1}, "max_frequency"),
    ({"max_frequency": float("nan")}, "max_frequency"),
    ({"max_frequency": False}, "max_frequency"),
])
def test_invalid_aggregate_options(options, field):
    kwargs = {"num_features_qk": 4, **options}
    for construct in (validate_efa_aggregate, EuclideanAttentionAggregate):
        with pytest.raises(ValueError, match=field):
            construct(**kwargs)


def test_aggregate_input_contract_and_empty_batch():
    aggregate = EuclideanAttentionAggregate(2, lebedev_num=6, max_frequency=0)
    q = torch.ones(2, 2)
    v, positions, batch = torch.ones(2, 1), torch.zeros(2, 3), torch.zeros(2, dtype=torch.long)
    for args in ((q, v, v, positions, batch), (q, q, v[:1], positions, batch),
                 (q, q, v, positions[:, :2], batch), (q, q, v, positions, batch[:, None]),
                 (q, q, v, positions, batch, 0)):
        with pytest.raises(ValueError):
            aggregate(*args)
    assert aggregate(q[:0], q[:0], v[:0], positions[:0], batch[:0], 0).shape == (0, 1)
