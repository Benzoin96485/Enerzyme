"""Explicit angular transport preserves the support of a force-loss pullback."""

from types import SimpleNamespace

import pytest
import torch

from enerzyme.models.mp.fusion_cost import BackendTrial, trace_fusions
from enerzyme.models.mp.ops.gated_vector import gated_vector_sum, supports_transport, try_gated_vector_sum


def _fields(device, components=3, heads=3):
    n, edges, width = 7, 13, 15
    rng = torch.Generator(device=device).manual_seed(87)

    def rand(*shape):
        return torch.randn(*shape, dtype=torch.double, device=device, generator=rng, requires_grad=True)

    v = rand(n, components + 1, width)[:, 1:]
    d = torch._neg_view(rand(edges, components + 1)[:, 1:])
    packed = rand(edges, heads, 3 * (width // heads)) if heads else rand(edges, 3 * width)
    _, a, b = packed.chunk(3, -1)
    i, j = torch.randint(n - 1, (2, edges), device=device, generator=rng)
    return v, d, a, torch._neg_view(b), torch._neg_view(-i), j, n


def test_transport_candidate_is_explicit():
    assert supports_transport(3, 15) and supports_transport(8, 256)
    assert not any(supports_transport(*shape) for shape in ((5, 15), (3, 0), (8, 257)))
    assert try_gated_vector_sum(*_fields("cpu"), budget=1 << 20) is None


def test_transport_unsupported_vjp_declines_and_stays_differentiable(monkeypatch):
    pytest.importorskip("triton")
    from enerzyme.models.mp.ops import _gated_vector_cuda as kernel

    def unavailable(*args):
        raise FileNotFoundError("ptxas")

    monkeypatch.setattr(kernel, "_cuda_vjp", unavailable)
    monkeypatch.setattr(kernel, "_failed", set())
    *values, n = _fields("cpu")
    ctx = SimpleNamespace(budget=1 << 20, saved_tensors=values, needs_input_grad=(True,) * 4)
    g = torch.randn_like(values[0], requires_grad=True)
    reference = gated_vector_sum(*values, n, training=True)
    expected = torch.autograd.grad(reference, values[:4], g, create_graph=True)
    with trace_fusions() as rows:
        rows.append(dict(workload=dict(rule="recipe_contractions"), selected=True))
        ctx.trial = BackendTrial("recipe_contractions")
        rows.append(dict(workload=dict(rule="recipe_contractions"), selected=True))
        actual = kernel._GatedVectorSum.backward(ctx, g)[:4]
        assert rows[1]["selected"] and "backend_workspace_bytes" not in rows[1]
    assert not rows[0]["selected"] and kernel._failed
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual[2].sum(), values[1]),
                               torch.autograd.grad(expected[2].sum(), values[1]))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA transport")
@pytest.mark.parametrize("components,heads", [(3, 3), (8, 0)])
def test_planned_transport_partial_and_batched_pullbacks(components, heads):
    pytest.importorskip("triton")
    fields = _fields("cuda", components, heads)
    assert try_gated_vector_sum(*fields, budget=0) is None
    actual = try_gated_vector_sum(*fields, budget=1 << 20)
    assert actual is not None
    expected = gated_vector_sum(*fields, training=True)
    torch.testing.assert_close(actual, expected)
    inputs = fields[:4]
    g = torch.randn_like(actual, requires_grad=True)
    grads = [torch.autograd.grad(y, inputs, g, retain_graph=True, create_graph=True)
             for y in (actual, expected)]
    assert type(grads[0][0].grad_fn).__name__ == "_TransportVJPBackward"
    torch.testing.assert_close(*grads)
    for probes, outputs in [((g.expand(2, *g.shape),), [(actual,), (expected,)]),
                            ((inputs[1].expand(2, *inputs[1].shape),), [(gs[1],) for gs in grads])]:
        pair = [torch.autograd.grad(y, (*inputs, g), probes, is_grads_batched=True, allow_unused=True,
                                    retain_graph=True) for y in outputs]
        torch.testing.assert_close(*pair)
    assert pair[0][0] is pair[0][1] is pair[0][3] is None
    torch.testing.assert_close(*(torch.autograd.grad(gs, (*inputs, g), inputs) for gs in grads))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA transport")
def test_planned_transport_partial_has_no_spurious_graph():
    pytest.importorskip("triton")
    v, d, a, b, i, j, n = _fields("cuda")
    y = try_gated_vector_sum(v, d, a, b.detach(), i, j, n, budget=1 << 20)
    dv, dd = torch.autograd.grad(y.sum(), (v, d), create_graph=True)
    assert not dv.requires_grad and dd.requires_grad


def test_transport_mixed_budget_declines_before_cuda_vjp(monkeypatch):
    pytest.importorskip("triton")
    from enerzyme.models.mp.ops import _gated_vector_cuda as kernel

    *values, n = _fields("cpu")
    v = values[0]
    budget = v.numel() * v.element_size() + sum(t.nbytes for t in values if t.is_neg())
    ctx = SimpleNamespace(budget=budget, saved_tensors=values, needs_input_grad=(True,) * 4)
    monkeypatch.setattr(kernel, "_cuda_vjp", lambda *a: pytest.fail("over-budget CUDA VJP"))
    with trace_fusions() as rows:
        rows.append(dict(workload=dict(rule="recipe_contractions"), selected=True))
        assert kernel._fits(values, budget)
        assert rows[0]["backend_workspace_bytes"] == budget
        g = torch.randn_like(v, requires_grad=True)
        ctx.trial = BackendTrial("recipe_contractions")
        rows.append(dict(workload=dict(rule="recipe_contractions"), selected=True))
        actual = kernel._GatedVectorSum.backward(ctx, g)[:4]
        assert rows[1]["selected"] and "backend_workspace_bytes" not in rows[1]
    assert not rows[0]["selected"] and rows[0]["backend_workspace_bytes"] > budget
    expected = torch.autograd.grad(gated_vector_sum(*values, n, training=True), values[:4], g, create_graph=True)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(*(torch.autograd.grad(gs, (*values[:4], g), values[:4]) for gs in (actual, expected)))
