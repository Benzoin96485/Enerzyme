"""Switch deterministic algorithms on between a frozen forward and its VJP."""

import os
from types import SimpleNamespace

import pytest
import torch

from enerzyme._execution import execution
from enerzyme.models.mp.ops.cartesian_messages import projected_moments, projected_sum, projected_update
from enerzyme.models.mp.ops.csr import FrozenCSR


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required"))])
def test_delayed_deterministic_cartesian_backward(device, monkeypatch):
    pytest.importorskip("triton")
    from enerzyme.models.mp.ops import _cartesian_sum_cuda as sums, _pair_moments_cuda as moments
    from enerzyme.models.mp.ops import _vector_memory_cuda as memory

    i, j = torch.tensor([[0, 0, 0, 2, 2, 2], [3, 2, 2, 1, 0, 1]], device=device)
    graph = FrozenCSR(i, j, 4, triton=device == "cuda")
    reference = FrozenCSR(i, j, 4)
    if device == "cpu":
        # Run the real autograd.Function wrappers and saved-tensor logic.
        # Only the GPU writes are omitted. No VJP depends on those outputs.
        class SkipLaunch:
            def __getitem__(self, grid):
                return lambda *args, **kwargs: None

        graph.backend = SimpleNamespace(DEVICE_TUPLES=True)
        for module, name in ((moments, "_pairs"), (memory, "_update"), (sums, "_quad_sum"),
                             (sums, "_l1_5basis_fwd_kernel")):
            monkeypatch.setattr(module, name, SkipLaunch())
    elif not graph.backend.DEVICE_TUPLES:
        pytest.skip("this Triton version uses tensor forwards")
    elif os.getenv("CUBLAS_WORKSPACE_CONFIG") not in (":4096:8", ":16:8"):
        pytest.skip("Set CUBLAS_WORKSPACE_CONFIG for deterministic CUDA matrix products")

    rng = torch.Generator(device=device).manual_seed(704)

    def field(*shape):
        # Copies in Function.forward run without autograd tracking.
        return torch.randn(*shape, 2, device=device, generator=rng)[..., 0]._neg_view().requires_grad_()

    projection = torch.nn.Linear(8, 2, bias=False, device="meta")
    projection.weight = torch.nn.Parameter(field(2, 8).detach(), requires_grad=False)
    v, q, u = field(4, 3, 12), field(4, 3, 3, 7), field(6, 3)
    b, bn, edge, node = field(6, 3, 2), field(6, 3, 2), field(6, 3, 3), field(4, 3, 2)
    gates, quad, env, fv = field(6, 8), field(6, 11), field(6).detach(), field(6, 14).detach()
    inputs = (v, q, u, b, bn, edge, node, gates, quad)

    def run(g):
        parts = projected_moments(g, v, q, bn, b, u, 1, 1, True)
        update = projected_update(g, b, gates, env, u, node, node, edge, edge, projection)
        _, total = projected_sum(g, u, u, v[..., :3], q[..., :3], edge, b, fv, quad)
        return *parts, update, total

    actual = run(graph)
    assert [type(x.grad_fn).__name__ for x in actual] == [
        *(["PairMomentsBackward"] * 4), "VectorMemoryBackward", "QuadrupoleSumBackward"
    ]
    for module, name in ((moments, "_pairs"), (memory, "_update"), (sums, "_quad_grad")):
        monkeypatch.setattr(module, name, None)  # An atomic pullback would fail.
    with execution(deterministic=True):
        expected = run(reference)
        probes = tuple(field(*out.shape).detach() for out in expected)
        oracle = torch.autograd.grad(expected, inputs, probes)
        with torch.autocast(device):
            grads = torch.autograd.grad(actual, inputs, probes)
        torch.testing.assert_close(grads, oracle, atol=3e-5, rtol=2e-4)
