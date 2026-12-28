"""The lift is a local bilinear map, including inside a force loss."""

import os

import pytest
import torch
from e3nn import o3

from enerzyme.diagnostics.harness import forward, make_batch, random_molecules
from enerzyme.models.mp.equivariant.e3nn.channel_product import WeightedSphericalChannels
from enerzyme.models.mp.fusion import compile_layers
from enerzyme.models.mp.fusion_cost import FusionPolicy, trace_fusions
from enerzyme.models.mp.nn.md_kernels import channel_product_kernels, md_inference_kernels
from enerzyme.models.mp.ops._weighted_lift import weighted_lift
from enerzyme.models.mp.recipe import moment_bmm
from scripts.benchmarks.architectures.bench_references import _require_dispatch
from .test_polynomial_schedule import _quadrupoles, allegro


cuda = pytest.mark.skipif(not torch.cuda.is_available() or not torch.version.cuda, reason="CUDA")


def test_compiler_reuses_lift_without_requiring_a_receiver_sum():
    for model in (_quadrupoles(), allegro(num_tensor_features=16, l_max=2)[1]):
        compile_layers(model, policy=FusionPolicy(algebra=True))
        search = model.layer_plan.recipe_search
        assert not any("weighted_lift" in c.key["operations"] for c in search.candidates)
        trial = moment_bmm.moment_choice(search.reference, 1 << 20, per_row=True)
        assert trial.atomic_products and trial.edge_kernel and not trial.node_local
        assert trial.key["operations"] == ["weighted_lift"]
        assert all(k.endswith(":weighted_lift") for k in trial.key["sites"])
        if hasattr(model.embed, "weighter"):
            assert len(trial.key["sites"]) == len(model.blocks) + 1  # initial features and all messages
        assert any(n.target is moment_bmm._lift for b in trial.blocks for n in b.fn.graph.nodes)
        assert not any(n.target is moment_bmm._lift for b in search.reference.blocks for n in b.fn.graph.nodes)
    small = compile_layers(allegro(num_tensor_features=8, l_max=2)[1], policy=FusionPolicy(algebra=True))
    assert moment_bmm.moment_choice(small.layer_plan.recipe_search.reference, 1 << 20, per_row=True) is None


def test_declined_adjoint_disqualifies_an_explicit_receiver_benchmark():
    counts = dict(attempts=1, executed=1, launches=1, backward_fallback=1)
    with pytest.raises(ValueError, match="Incomplete direct"):
        _require_dispatch("direct", counts)


def test_unavailable_lift_is_not_a_successful_benchmark():
    layer = WeightedSphericalChannels(o3.Irreps.spherical_harmonics(2), 16)
    b, w = torch.randn(3, 9), torch.randn(3, 48)
    expected = layer(b, w)
    with channel_product_kernels("polynomial_lift") as counts:
        torch.testing.assert_close(layer(b, w), expected)
        assert counts["lift_attempts"] == 1 and "lift" not in counts
    counts.update(attempts=2, executed=2, polynomial=2)
    for applied in (0, 2):
        with pytest.raises(ValueError, match="lift"):
            _require_dispatch("polynomial_lift", dict(counts, lift=applied))
    _require_dispatch("polynomial_lift", dict(counts, lift=1))
    with pytest.raises(ValueError, match="lift"):
        _require_dispatch("polynomial_lift", dict(counts, lift=1, lift_fallback=1))


@cuda
@pytest.mark.parametrize("levels,channels", [(1, 16), (2, 32), (3, 64), (4, 128), (3, 256)])
def test_strided_cotangents_and_partial_mixed_derivatives(levels, channels):
    pytest.importorskip("triton")
    torch.manual_seed(65)
    layer = WeightedSphericalChannels(o3.Irreps.spherical_harmonics(levels - 1), channels)
    widths = tuple(range(1, 2 * levels, 2))

    def make(width):
        return torch.randn(7, width * 2, device="cuda")[:, ::2].requires_grad_()

    b, w, g = make(levels**2), make(channels * levels), make(channels * levels**2)
    p, q = torch._neg_view(make(b.shape[1])), make(w.shape[1])[:1].expand_as(w)

    def evaluate(y, cotangents):
        first = torch.autograd.grad(y, (b, w), grad_outputs=g, create_graph=True)
        loss = sum((a * v).sum() for a, v in zip(first, cotangents) if v is not None)
        return first, torch.autograd.grad(loss, (b, w, g), allow_unused=True)

    for pair in ((p, None), (None, q), (p, q)):
        actual = weighted_lift(b, w, widths, channels)
        expected = layer(b, w)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(evaluate(actual, pair), evaluate(expected, pair), rtol=2e-5, atol=2e-5)


@cuda
def test_lift_tangent_combines_only_two_unbatched_terminal_terms(monkeypatch):
    pytest.importorskip("triton")
    from enerzyme.models.mp.ops import _weighted_lift_cuda as impl

    torch.manual_seed(436)
    b, w, g = (torch.randn(7, k, device="cuda", requires_grad=True) for k in (4, 32, 64))
    p, q = (torch.randn_like(x) for x in (b, w))
    y = weighted_lift(b, w, (1, 3), 16)
    pullback = torch.autograd.grad(y, (b, w), g, create_graph=True)
    run = impl._run
    calls = []

    def watch(*args, **kwargs):
        if len(args) == 4 or "plus" in kwargs:
            calls.append(True)
            if len(calls) > 1:
                raise FileNotFoundError("ptxas")
        return run(*args, **kwargs)

    monkeypatch.setattr(impl, "_run", watch)

    def tangent(*terms, **kwargs):
        return torch.autograd.grad(pullback[:len(terms)], g, terms, retain_graph=True, **kwargs)[0]

    left, right = run(p, w), run(b, q)
    torch.testing.assert_close(tangent(p), left, rtol=0, atol=0)
    more = tangent(p, q, create_graph=True)
    torch.testing.assert_close(torch.autograd.grad(more.sum(), b)[0], run(b, q, torch.ones_like(g))[0])
    batch = tangent(torch.stack([p, -p]), torch.stack([q, q]), is_grads_batched=True)
    torch.testing.assert_close(batch, torch.stack([left + right, right - left]))
    assert not calls
    with channel_product_kernels("polynomial_lift") as counts:
        y = weighted_lift(b, w, (1, 3), 16)
    pullback = torch.autograd.grad(y, (b, w), g, create_graph=True)
    with channel_product_kernels("polynomial_lift") as later:
        torch.testing.assert_close(tangent(p, q), left + right, rtol=0, atol=0)
        assert len(calls) == 1 and "lift_fallback" not in counts
        torch.testing.assert_close(tangent(p, q), left + right, rtol=0, atol=0)
        assert len(calls) == 2 and counts["lift_fallback"] == 1
        assert "lift_fallback" not in later


@cuda
def test_late_lift_failure_belongs_to_its_own_forward(monkeypatch):
    pytest.importorskip("triton")
    from enerzyme.models.mp.ops import _weighted_lift_cuda as impl

    def fail(*args):
        raise FileNotFoundError("ptxas")

    b, w = (torch.randn(7, k, device="cuda", requires_grad=True) for k in (4, 32))
    with trace_fusions() as rows:
        for _ in range(2):
            rows.append(dict(workload=dict(rule="recipe_contractions"), selected=True))
            out = weighted_lift(b, w, (1, 3), 16, budget=1 << 20)
            if len(rows) == 1:
                first = out
    monkeypatch.setattr(impl, "_run", fail)
    with trace_fusions() as later:
        later.append(dict(workload=dict(rule="recipe_contractions"), selected=True))
        torch.autograd.grad(first.sum(), (b, w))
    assert not rows[0]["selected"] and rows[0]["reason"] == "backend declined"
    assert rows[1]["selected"] and later[0]["selected"]


@cuda
def test_vetoes_and_late_compiler_failure(monkeypatch):
    pytest.importorskip("triton")
    from enerzyme.models.mp.ops import _weighted_lift_cuda as impl

    def run(b, w, **kwargs):
        return weighted_lift(b, w, (1, 3), 16, **kwargs)

    b, w = (torch.randn(7, k, device="cuda", requires_grad=True) for k in (4, 32))
    assert run(b, w, budget=1) is None and run(b[:0], w[:0]) is None
    assert run(b.double(), w.double()) is None and run(b, w[:, :16]) is None
    assert weighted_lift(b, w, (3, 1), 16) is None
    with md_inference_kernels(False):
        assert run(b, w) is None
    with torch.autocast("cuda"):
        assert run(b, w) is None
    with torch.autograd.forward_ad.dual_level():
        assert run(b, w) is None
    with torch.inference_mode():
        assert run(b.clone(), w.clone()) is None
    # The older autograd batched VJP API also wraps cotangents.
    probes = torch.randn(2, 7, 64, device="cuda")
    batched = torch.autograd.grad(run(b, w), (b, w), probes, is_grads_batched=True)
    reference = [torch.autograd.grad(run(b, w), (b, w), g) for g in probes]
    torch.testing.assert_close(batched, tuple(torch.stack(t) for t in zip(*reference)))
    y = run(b, w)
    layer = WeightedSphericalChannels(o3.Irreps.spherical_harmonics(1), 16)

    def fail(*args):
        raise FileNotFoundError("ptxas")

    def mixed(output):
        first, = torch.autograd.grad(output.square().sum(), (b,), create_graph=True)
        return torch.autograd.grad(first.square().sum(), (b, w))

    monkeypatch.setattr(impl, "_run", fail)
    assert run(b, w) is None
    torch.testing.assert_close(mixed(y), mixed(layer(b, w)))


@cuda
@pytest.mark.parametrize("shared", [True, False])
@pytest.mark.parametrize("deterministic", [False, True])
def test_fused_force_training_and_atomic_retry(monkeypatch, shared, deterministic):
    from enerzyme._execution import execution

    pytest.importorskip("triton")
    if deterministic and os.getenv("CUBLAS_WORKSPACE_CONFIG") not in (":4096:8", ":16:8"):
        pytest.skip("Set CUBLAS_WORKSPACE_CONFIG for deterministic CUDA matrix products")
    with execution(deterministic=deterministic):
        _force_training_and_retry(monkeypatch, shared, deterministic)


def _force_training_and_retry(monkeypatch, shared, deterministic):
    torch.manual_seed(49)
    model = (allegro(num_tensor_features=16, l_max=2)[1] if shared else _quadrupoles()).float().cuda().train()
    data = make_batch(random_molecules(35, [6, 3]), dtype=torch.float32)
    data = {k: v.cuda() if torch.is_tensor(v) else v for k, v in data.items()}
    policy = FusionPolicy(algebra=True, max_variants=24, workspace_bytes=64 << 20)
    compile_layers(model, policy=policy)
    if deterministic:
        assert all("receiver_moments_bmm" not in c.key["operations"] and "angular_bmm" not in c.key["operations"]
                   for c in model.layer_plan.recipe_search.candidates)

    def evaluate(ops):
        model.zero_grad(set_to_none=True)
        with trace_fusions() as events:
            out = forward(model, data, torch.float32, train=True)
            (out["E"].square().mean() + out["Fa"].square().mean()).backward()
        event, = (e for e in events if e["workload"].get("operations") == ops)
        return (out["E"], out["Fa"], {name: p.grad for name, p in model.named_parameters()}), event

    for operations in (["weighted_lift"], ["polynomial_channel_products", "weighted_lift"]):
        policy._trial = None
        expected, trial = evaluate(operations)
        policy._trial = trial["workload"]
        actual, event = evaluate(operations)
        assert event["selected"] and event["backend_workspace_bytes"] > 0 and event["edge_kernel"]
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)
        if deterministic:
            repeated, selected = evaluate(operations)
            assert selected["selected"]
            torch.testing.assert_close(repeated, actual, rtol=0, atol=0)
        with monkeypatch.context() as patch:
            patch.setattr(moment_bmm, "channel_lift" if shared else "weighted_lift", lambda *a, **kw: None)
            retried, rejected = evaluate(operations)
        assert not rejected["selected"] and rejected["reason"] == "backend declined"
        torch.testing.assert_close(retried, expected)
