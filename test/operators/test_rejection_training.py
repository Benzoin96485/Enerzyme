"""The explicit projection trial retains non-unit, channel-independent directions."""

import pytest
import torch

from enerzyme.models.mp.ops.md_rejection import supports_rejection, try_rejection_inner
from enerzyme.models.mp.ops.rejection import vector_rejection


def test_rejection_layout_and_cpu_decline():
    assert all(supports_rejection(m, 512) for m in (3, 5, 7, 8))
    assert not any(supports_rejection(*shape) for shape in ((4, 3), (3, 0), (3, 513)))
    x = torch.randn(4, 3, 7)
    assert try_rejection_inner(x, x, x[:, :, 0].contiguous(), budget=1 << 20) is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA projection")
def test_rejection_multiplies_upstream_before_projection():
    pytest.importorskip("triton")
    # The dot and its VJP are finite. Projecting a second time before
    # applying the small cotangent would overflow the FP32 derivative.
    x, y = (torch.full((1, 3, 1), 1e-4, device="cuda", requires_grad=True) for _ in range(2))
    u = torch.tensor([[1e11, 0., 0.]], device="cuda", requires_grad=True)
    args = (x, y, u)
    assert try_rejection_inner(*args, budget=0) is None
    assert try_rejection_inner(x, y, u.unsqueeze(-1), budget=1 << 20) is None
    actual = try_rejection_inner(*args, budget=1 << 20)
    expected = (vector_rejection(x, u) * vector_rejection(y, -u)).sum(1)
    torch.testing.assert_close(actual, expected)
    g = torch.full_like(expected, 1e-30)
    torch.testing.assert_close(torch.autograd.grad(actual, args, g), torch.autograd.grad(expected, args, g))


def test_rejection_budget_tracks_actual_derivative_order(monkeypatch):
    from enerzyme.models.mp.fusion_cost import trace_fusions
    from enerzyme.models.mp.ops import md_rejection as kernel

    x, y, u = torch.rand(7, 3, 11), torch.rand(7, 3, 11), torch.rand(7, 3, requires_grad=True)
    g = torch.rand(7, 11, requires_grad=True)
    calls = []

    def launch(x, y, u, result, upstream, dx, dy, du, backward):
        calls.append(backward)
        if backward:
            assert dx is dy is None and du is not None
            du.zero_()
        else:
            result.zero_()

    monkeypatch.setattr(kernel, "_launch", launch)
    with trace_fusions() as rows:
        rows.append(dict(workload=dict(rule="recipe_contractions"), selected=True))
        assert kernel._fits((x, y, u), g.nbytes)
        out = kernel._RejectionInner.apply(x, y, u, g.nbytes)
        torch.autograd.grad(out, u, g, retain_graph=True)
        assert rows[0]["selected"] and rows[0]["backend_workspace_bytes"] == g.nbytes
    with trace_fusions() as later:
        later.append(dict(workload=dict(rule="recipe_contractions"), selected=True))
        actual, = torch.autograd.grad(out, u, g, create_graph=True)
        assert later[0]["selected"] and "backend_workspace_bytes" not in later[0]
    assert calls == [False, True]
    assert not rows[0]["selected"] and rows[0]["backend_workspace_bytes"] > g.nbytes
    native = (vector_rejection(x, u) * vector_rejection(y, -u)).sum(1)
    expected, = torch.autograd.grad(native, u, g, create_graph=True)
    torch.testing.assert_close(torch.autograd.grad(actual.sum(), (u, g)), torch.autograd.grad(expected.sum(), (u, g)))
