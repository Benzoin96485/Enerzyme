"""Paired score and message kernels against directed PyTorch expressions."""
import os
from importlib.util import find_spec

import pytest
import torch

if find_spec("triton") is not None:
    from enerzyme.models.so3krates.tauri_attention import PairLayout, PairScores
    from enerzyme.models.so3krates.tauri_messages import WeightedMessages
else:
    pytest.skip("requires Triton", allow_module_level=True)


_INTERPRET = os.getenv("TRITON_INTERPRET") == "1"
_DEVICE = "cpu" if _INTERPRET else "cuda"
_kernels = pytest.mark.skipif(
    not (_INTERPRET or torch.cuda.is_available()), reason="requires CUDA or the Triton interpreter",
)


def _graph(pairs, n):
    # Keep sender and receiver strided. Only receiver is sorted.
    both = pairs + [(j, i) for i, j in reversed(pairs)]
    send, recv = torch.tensor(sorted(both, key=lambda p: p[1]), dtype=torch.int64,
                              device=_DEVICE).reshape(-1, 2).T
    return send, recv, PairLayout.from_reciprocal_edges(send, recv, n)


def _strided(*shape, grad=True):
    return torch.randn(*shape, 2, device=_DEVICE, dtype=torch.float32)[..., 1].requires_grad_(grad)


def _direct(inv, angular, values, ids, recv, sh, n):
    degrees = [degree for degree in range(1, 5) for _ in range(angular.shape[1] // 4)]
    weights = torch.cat([angular[:, i:i + 1].expand(-1, 2 * degree + 1) for i, degree in enumerate(degrees)], 1)
    x = sh.new_zeros(n, values.shape[1] * values.shape[2])
    y = sh.new_zeros(n, sh.shape[1])
    return (x.index_add(0, recv, (inv.unsqueeze(-1) * values[ids]).flatten(1)),
            y.index_add(0, recv, weights * sh))


@_kernels
@pytest.mark.parametrize("heads", [4, 8])
@pytest.mark.parametrize("empty", [False, True])
def test_paired_heads_and_first_derivatives(heads, empty):
    torch.manual_seed(9041)
    # The hub spans multiple receiver tiles. Leave the last node isolated.
    pairs = [] if empty else [(0, j) for j in range(1, 18)] + [(4, 11), (2, 6)]
    n = 19
    send, recv, graph = _graph(pairs, n)
    q, k, v, qe, ke = (_strided(n, heads, 32) for _ in range(5))
    wi, we = (_strided(len(pairs), heads * 32) for _ in range(2))
    sh = _strided(len(send), 6 * heads)
    cutoff = _strided(len(send), 1)

    def directed(q, k, w):
        weights = w.view(len(pairs), heads, 32)[graph.edge_to_slot.long() // 2]
        return (q[recv] * (k[send] * weights)).sum(-1) / 13.

    inv = PairScores.apply(q, k, wi, send, graph, 13.)
    angular = PairScores.apply(qe, ke, we, send, graph, 13.)
    ref_inv, ref_angular = directed(q, k, wi), directed(qe, ke, we)
    actual = WeightedMessages.apply(inv * cutoff, angular * cutoff, v, send, recv, sh, graph)
    expected = _direct(ref_inv * cutoff, ref_angular * cutoff, v, send, recv, sh, n)
    torch.testing.assert_close((inv, angular, *actual), (ref_inv, ref_angular, *expected), rtol=4e-5, atol=8e-6)

    inputs = (q, k, v, qe, ke, wi, we, sh, cutoff)
    probes = tuple(_strided(*z.shape, grad=False) for z in expected)
    torch.testing.assert_close(torch.autograd.grad(actual, inputs, probes),
                               torch.autograd.grad(expected, inputs, probes), rtol=5e-5, atol=2e-5)


@_kernels
def test_repeated_degree_tables_and_first_derivatives():
    torch.manual_seed(417)
    send, recv, graph = _graph([(0, 1), (0, 2), (2, 4)], 5)
    species = torch.tensor([1, 0, 0, 1, 0], device=_DEVICE)[send]
    table = _strided(2, 8, 32, grad=False)
    # Independent random components keep swapped copies observable in both VJPs.
    sh = _strided(len(send), 48)
    weights = _strided(len(send), 16)
    inv, angular = weights.chunk(2, -1)
    actual = WeightedMessages.apply(inv, angular, table, species, recv, sh, graph)
    expected = _direct(inv, angular, table, species, recv, sh, 5)
    torch.testing.assert_close(actual, expected)
    probes = tuple(_strided(*z.shape, grad=False) for z in expected)
    torch.testing.assert_close(torch.autograd.grad(actual, (weights, sh), probes),
                               torch.autograd.grad(expected, (weights, sh), probes), rtol=4e-5, atol=8e-6)


def test_reciprocal_key_does_not_wrap_for_int32_endpoints():
    # These two unordered pairs differ by exactly 2**32 in their flattened key.
    send = torch.tensor([80000, 47296, 42950, 0], dtype=torch.int32)
    recv = send.flip(0)
    graph = PairLayout.from_reciprocal_edges(send, recv, 100000)
    assert torch.equal(send[graph.edges[:, 0]], recv[graph.edges[:, 1]])
    assert torch.equal(send[graph.edges[:, 1]], recv[graph.edges[:, 0]])


def test_unsupported_head_shapes_and_pointer_overflow_decline_before_launch():
    indices = torch.empty(0, dtype=torch.long)
    graph = PairLayout.from_reciprocal_edges(indices, indices, 2)
    for shape in [(2, 4, 64), (2, 6, 32), (2, 128)]:
        q = torch.empty(shape, dtype=torch.float32)
        with pytest.raises(ValueError, match="heads"):
            PairScores.apply(q, q, q.new_empty(0, 256), indices, graph, 1.)
    q = torch.empty((2, 8, 32), dtype=torch.float32)
    with pytest.raises(ValueError, match="filters"):
        PairScores.apply(q, q, q.new_empty(0, 128), indices, graph, 1.)
    scores = q.new_empty(0, 8)
    with pytest.raises(ValueError, match="harmonics"):
        WeightedMessages.apply(scores, scores, q, indices, indices, q.new_empty(0, 24), graph)
    huge = q[0:1].expand(2**23 + 1, 8, 32)
    with pytest.raises(ValueError, match="32-bit"):
        PairScores.apply(huge, huge, q.new_empty(0, 256), indices, graph, 1.)
