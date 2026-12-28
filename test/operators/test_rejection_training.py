"""The explicit projection trial retains non-unit, channel-independent directions."""

import pytest
import torch

from enerzyme.models.mp.ops.md_rejection import supports_rejection, try_rejection_inner
from enerzyme.models.mp.ops.rejection import vector_rejection


def test_rejection_layout_and_cpu_decline():
    assert all(supports_rejection(m, 512) for m in (3, 5, 7, 8))
    assert not any(supports_rejection(*shape) for shape in ((0, 3), (4, 3), (3, 0), (3, 513)))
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
    assert try_rejection_inner(x[:0], y[:0], u[:0], budget=1 << 20) is None
    lazy = torch._efficientzerotensor(*x.shape, device=x.device, dtype=x.dtype)
    assert try_rejection_inner(lazy, y, u, budget=1 << 20) is None
    assert try_rejection_inner(x, y, u.unsqueeze(-1), budget=1 << 20) is None
    actual = try_rejection_inner(*args, budget=1 << 20)
    expected = (vector_rejection(x, u) * vector_rejection(y, -u)).sum(1)
    torch.testing.assert_close(actual, expected)
    g = torch.full_like(expected, 1e-30)
    torch.testing.assert_close(torch.autograd.grad(actual, args, g), torch.autograd.grad(expected, args, g))


def _inner(x, y, u):
    return (vector_rejection(x, u) * vector_rejection(y, -u)).sum(1)


@pytest.fixture
def launches(monkeypatch):
    from enerzyme.models.mp.ops import md_rejection as kernel

    # Run the actual autograd nodes without a CUDA device. Leave the terminal
    # mixed launch untouched so any unexpected attempt on CPU fails.
    calls = []

    def launch(x, y, u, result, g, dx, dy, du, backward):
        calls.append(backward)
        if backward:
            for dest, val in zip((dx, dy, du), kernel._native_vjp(x, y, u, g)):
                if dest is not None:
                    dest.copy_(val)
        else:
            result.copy_(_inner(x, y, u))

    monkeypatch.setattr(kernel, "_launch", launch)
    monkeypatch.setattr(kernel, "_unavailable", set())
    monkeypatch.setattr(kernel, "channel_kernel_enabled", lambda *a, **kw: not torch.is_autocast_enabled("cpu"))
    return calls


def test_rejection_budget_tracks_actual_derivative_order(launches):
    from enerzyme.models.mp.fusion_cost import trace_fusions
    from enerzyme.models.mp.ops import md_rejection as kernel

    x, y, u = torch.rand(7, 3, 11), torch.rand(7, 3, 11), torch.rand(7, 3, requires_grad=True)
    g = torch.rand(7, 11, requires_grad=True)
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
    assert launches == [False, True, True]
    assert rows[0]["selected"] and rows[0]["backend_workspace_bytes"] == g.nbytes
    expected, = torch.autograd.grad(_inner(x, y, u), u, g, create_graph=True)
    torch.testing.assert_close(actual, expected)
    # A negative probe would require a new materialization at the second VJP.
    probe = torch._neg_view(torch.rand_like(u))
    torch.testing.assert_close(*(torch.autograd.grad(f, (u, g), probe) for f in (actual, expected)))
    assert not rows[0]["selected"] and rows[0]["backend_workspace_bytes"] == g.nbytes + u.nbytes


@pytest.mark.parametrize("case", ["higher", "batched", "batched_first", "layout", "determinism", "autocast",
                                  "toolchain", "aliased", "wide", "lazy", "md"])
def test_rejection_declines_only_original_trial(case, launches, monkeypatch):
    from contextvars import Context

    from enerzyme.models.mp.fusion_cost import trace_fusions
    from enerzyme.models.mp.ops import md_rejection as kernel

    def unavailable(*args):
        raise FileNotFoundError("ptxas")

    if case == "toolchain":
        monkeypatch.setattr(kernel, "_mixed", unavailable)

    shape = (4, 8, 512) if case == "wide" else (4, 5, 7)
    x, y = (torch.randn(shape, dtype=torch.double, requires_grad=True) for _ in range(2))
    u = torch.randn(shape[:2], dtype=torch.double, requires_grad=True)
    g = torch.randn(shape[::2], dtype=torch.double, requires_grad=True)
    args, active = (x, y, u), (x, y, u)
    if case == "aliased":
        args, active, g = (x, x, u), (x, u), x[:, 0]
    targets = active if case == "aliased" else (*active, g)
    with trace_fusions() as rows:
        rows.append(dict(workload=dict(rule="recipe_contractions"), selected=True))
        out = kernel._RejectionInner.apply(*args, None if case == "md" else 1 << 20)
        rows.append(dict(workload=dict(rule="recipe_contractions"), selected=True))

    probes = tuple(torch.randn_like(t) for t in active)
    if case == "layout":
        probes = tuple(p.transpose(0, 1).contiguous().transpose(0, 1) for p in probes)
    if case == "batched":
        probes = tuple(torch.stack((p, -p)) for p in probes)
    if case == "lazy":
        probes = (*probes[:2], torch._efficientzerotensor(*u.shape, dtype=u.dtype))

    def run(z):
        if case == "batched_first":
            return torch.autograd.grad(z, active, torch.stack((g, -g)), is_grads_batched=True)
        first = torch.autograd.grad(z, active, g, create_graph=True)
        higher = case in ("higher", "aliased")
        if case == "determinism":
            changed = not torch.are_deterministic_algorithms_enabled()
            monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: changed)
        with torch.autocast("cpu", enabled=case == "autocast"):
            second = torch.autograd.grad(first, targets, probes, create_graph=higher, is_grads_batched=case == "batched")
        if higher:
            return second, torch.autograd.grad(second, targets, tuple(torch.ones_like(t) for t in second))
        return second

    torch.testing.assert_close(Context().run(run, out), run(_inner(*args)))
    assert launches == ([False] if case in ("batched_first", "md") else [False, True])
    assert not kernel._unavailable
    assert rows[0]["selected"] == (case == "md") and rows[1]["selected"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA projection")
@pytest.mark.parametrize("angular, width, dtype", [(3, 15, torch.float32), (5, 11, torch.float64),
                                                 (7, 13, torch.float32), (8, 128, torch.float64)])
def test_rejection_tangent_sparse_and_full(angular, width, dtype):
    pytest.importorskip("triton")
    from enerzyme.models.mp.fusion_cost import trace_fusions

    gen = torch.Generator(device="cuda").manual_seed(97)

    def data(*shape):
        return torch.randn(*shape, dtype=dtype, device="cuda", generator=gen).mul_(0.5)

    x, y = (torch._neg_view(data(6, angular + 2, width)[:, 1:-1]).requires_grad_() for _ in range(2))
    u = data(6, angular + 1)[:, 1:]
    u[0].zero_()
    args = (x, y, u.requires_grad_())
    g = torch._neg_view(data(6, 2 * width)[:, ::2]).requires_grad_()
    tol = dict(atol=4e-5, rtol=4e-5) if dtype == torch.float32 else dict(atol=2e-11, rtol=2e-12)

    with trace_fusions() as rows:
        rows.append(dict(workload=dict(rule="recipe_contractions"), selected=True))
        actual = try_rejection_inner(*args, budget=1 << 20)
    expected = _inner(*args)
    torch.testing.assert_close(actual, expected, **tol)
    first = [torch.autograd.grad(v, args, g, create_graph=True) for v in (actual, expected)]
    torch.testing.assert_close(*first, **tol)
    for mask in ((0,), (1,), (2,), (0, 1, 2)):
        probes = [torch._neg_view(data(*args[k].shape)) for k in mask]
        got, ref = [torch.autograd.grad([f[k] for k in mask], (*args, g), probes,
                                        allow_unused=True, retain_graph=True) for f in first]
        torch.testing.assert_close(got, ref, **tol)
        if len(mask) == 1 and mask[0] < 2:
            assert got[mask[0]] is None
    assert rows[0]["selected"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA projection")
def test_rejection_tangent_independent_partial_preserves_adamw():
    pytest.importorskip("triton")
    x = torch.nn.Parameter(torch.randn(3, 3, 5, device="cuda"))
    y, u = torch.randn_like(x), torch.randn(3, 3, device="cuda")
    g = torch.ones(3, 5, device="cuda")
    out = try_rejection_inner(x, y, u, budget=1 << 20)
    dx, = torch.autograd.grad(out, x, g, create_graph=True)
    assert not dx.requires_grad  # independent of the only differentiable argument
    with torch.no_grad():
        x[0].fill_(torch.nan)
    y.requires_grad_()
    out = try_rejection_inner(x, y, u, budget=1 << 20)
    dx, = torch.autograd.grad(out, x, g, create_graph=True)
    dx.backward(torch.ones_like(dx))
    assert x.grad is None and torch.isfinite(y.grad).all()
    before = x.detach().clone()
    torch.optim.AdamW([x, y], weight_decay=0.1).step()
    torch.testing.assert_close(x, before, rtol=0, atol=0, equal_nan=True)

    # An explicit zero is still a path. It yields a zero dx and propagates
    # 0 * NaN in dg, unlike the absent probe above.
    g.requires_grad_()
    out = try_rejection_inner(x, y, u, budget=1 << 20)
    native = _inner(x, y, u)
    for z in (out, native):
        dx, dy = torch.autograd.grad(z, (x, y), g, create_graph=True)
        ddx, dg = torch.autograd.grad((dx, dy), (x, g), (torch.ones_like(dx), torch.zeros_like(dy)))
        assert torch.count_nonzero(ddx) == 0 and torch.isnan(dg[0]).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA projection")
def test_rejection_cancels_before_reducing_the_upstream_derivative():
    pytest.importorskip("triton")
    from enerzyme.models.mp.fusion_cost import trace_fusions

    x, y = (torch.full((1, 8, 1), 1e10, device="cuda", requires_grad=True) for _ in range(2))
    u = torch.zeros(1, 8, device="cuda")
    g = torch.full((1, 1), 1e-20, device="cuda", requires_grad=True)
    p = torch.full_like(x, 1e28)
    old = torch.get_deterministic_debug_mode()
    try:
        torch.use_deterministic_algorithms(True)
        with trace_fusions() as rows:
            rows.append(dict(workload=dict(rule="recipe_contractions"), selected=True))
            actual = try_rejection_inner(x, y, u, budget=1 << 20)
        for z in (actual, _inner(x, y, u)):
            parts = torch.autograd.grad(z, (x, y), g, create_graph=True)
            dg, = torch.autograd.grad(parts, g, (p, -p))
            # Each separate angular sum would overflow in FP32.
            torch.testing.assert_close(dg, torch.zeros_like(g))
        assert rows[0]["selected"]
    finally:
        torch.set_deterministic_debug_mode(old)
