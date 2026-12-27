"""Spherical edge fusion and realification of complex SO(2) weights."""

import json
from pathlib import Path

import pytest
import torch

from enerzyme.models.mp.equivariant.so2.program import OrderLinear
from enerzyme.models.mp.equivariant.so2.radial import gather_degree_rotate
from enerzyme.models.mp.equivariant.so2.utils import packed_complex_pair, complex_pair, so3_expand_index
from enerzyme.models.mp.recipe import build_recipe, load_recipe

HERE = Path(__file__).resolve().parents[2] / "enerzyme/config/recipes"
CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _compare_gather(device, dtype, n_edges, lmax, local, channels, pair, require, expect_cuda, *, signed=False):
    torch.manual_seed(314)
    n, full = 53, (lmax + 1) ** 2
    width = channels * (1 + int(pair))
    ids = [torch.randint(n, (n_edges,), device=device) for _ in range(2 if pair else 1)]
    index = so3_expand_index(lmax, lmax)[1].to(device)

    # Include strided slices, a rectangular matrix, repeated endpoints and a
    # non-Wigner matrix. Gradients must agree even outside diagonal blocks.
    def tensor(*shape):
        return torch.randn(*shape, device=device, dtype=dtype) / 4

    x = tensor(n, full, channels * 2)[:, :, ::2]
    g = tensor(n_edges, lmax + 1, width + 2)[..., 1:-1]
    a = tensor(n_edges, full, local).transpose(1, 2)
    upstream = tensor(n_edges, local, width).requires_grad_()
    if signed:
        x, g, a, upstream = (torch._neg_view(t.contiguous()).detach() for t in (x, g, a, upstream))
        upstream.requires_grad_()
    fields = tuple(t.requires_grad_() for t, needed in zip((x, g, a), require) if needed)
    probes = tuple(tensor(*t.shape) for t in fields)
    if signed:
        probes = tuple(map(torch._neg_view, probes))

    def run(fast):
        out = gather_degree_rotate(x, g, a, index, *ids, optimize=fast)
        assert (fast and expect_cuda) == ("GatherRotate" in type(out.grad_fn).__name__)
        grad = torch.autograd.grad(out, fields, upstream, create_graph=True)
        # x, g and A enter linearly, so an individual second derivative can be zero.
        mixed = torch.autograd.grad(grad, (*fields, upstream), probes, allow_unused=True, materialize_grads=True)
        return out, grad, mixed

    tol = 3e-5 if dtype == torch.float32 else 1e-12
    torch.testing.assert_close(run(True), run(False), rtol=tol, atol=tol)


@pytest.mark.parametrize("edges", [0, 17])
def test_gather_fallback(edges):
    _compare_gather("cpu", torch.double, edges, 3, 10, 13, True, (True, True, True), False)


@CUDA
@pytest.mark.parametrize(
    "lmax,local,channels,pair,require",
    [
        (2, 9, 64, True, (True, True, True)),
        (2, 7, 33, False, (True, True, True)),
        (3, 10, 32, False, (True, True, True)),
        (2, 9, 64, True, (False, True, True)),
        (2, 9, 64, True, (True, False, False)),
        (2, 9, 64, True, (True, True, False)),
    ],
)
def test_gather_cuda(lmax, local, channels, pair, require):
    pytest.importorskip("triton")
    _compare_gather("cuda", torch.float32, 1031, lmax, local, channels, pair, require, True)


def test_gather_launch_uses_logical_sign_and_dense_rows(monkeypatch):
    from contextlib import nullcontext

    pytest.importorskip("triton")
    from enerzyme.models.mp.equivariant.so2 import _radial_cuda as kernel

    # Check the raw inputs to a second pullback, including restored index views.
    x = torch._neg_view(torch.ones(2, 2, 1))
    idx = torch._neg_view(torch.tensor([0, 2, -1, 2])[::2])
    inputs = (x, x.expand(2, 2, 2), x.expand(2, 2, 2), idx, idx, idx)
    grad = torch._neg_view(torch.ones(2, 2, 2))

    class Check:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                values = (*args[:6], args[7], *args[11:14])
                for t, expected in zip(values, (*inputs, grad, *inputs[:3]), strict=True):
                    assert t.is_contiguous() and not t.is_neg()
                    torch.testing.assert_close(t, expected)

            return launch

    monkeypatch.setattr(torch.cuda, "device", lambda _: nullcontext())
    monkeypatch.setattr(kernel, "_radial", Check())
    kernel._launch(inputs, grad, (True,) * 3, inputs[:3], True)


@CUDA
def test_gather_lazy_signs_including_cotangents():
    pytest.importorskip("triton")
    _compare_gather("cuda", torch.float32, 512, 1, 3, 32, True, (True,) * 3, True, signed=True)


@CUDA
def test_gather_third_derivative():
    pytest.importorskip("triton")
    torch.manual_seed(97)
    edges = 512
    fields = tuple(
        (torch.randn(*shape, device="cuda") / 8).requires_grad_()
        for shape in ((27, 9, 32), (edges, 3, 64), (edges, 7, 9))
    )
    idx = so3_expand_index(2, 2)[1].cuda()
    ids = torch.randint(27, (2, edges), device="cuda")
    probes = [torch.randn_like(t) / 8 for t in fields]

    def evaluate(fast):
        out = gather_degree_rotate(*fields, idx, *ids, optimize=fast)
        assert ("GatherRotate" in type(out.grad_fn).__name__) == fast
        first = torch.autograd.grad(out.square().sum(), fields, create_graph=True)
        second = torch.autograd.grad(first, fields, probes, create_graph=True)
        return torch.autograd.grad(second, fields, probes)

    torch.testing.assert_close(evaluate(True), evaluate(False), atol=1e-5, rtol=1e-5)


@CUDA
def test_deterministic_and_double_fallback():
    _compare_gather("cuda", torch.double, 1024, 2, 9, 64, True, (True, True, True), False)
    initial = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        _compare_gather("cuda", torch.float32, 1024, 2, 9, 64, True, (True, True, True), False)
    finally:
        torch.use_deterministic_algorithms(initial, warn_only=warn_only)


def test_realification_matches_complex_weights():
    torch.manual_seed(71)
    x = torch.randn(41, 2, 11, dtype=torch.double, requires_grad=True)
    weights = torch.randn(28, 11, dtype=torch.double, requires_grad=True)

    def evaluate(packed):
        y = packed_complex_pair(x, weights) if packed else complex_pair(torch.nn.functional.linear(x, weights))
        grad = torch.autograd.grad(y.square().sum(), (x, weights), create_graph=True)
        mixed = torch.autograd.grad(grad[0].square().mean(), weights)
        return y, grad, mixed

    torch.testing.assert_close(evaluate(False), evaluate(True), rtol=1e-12, atol=1e-12)


@CUDA
def test_order_linear_keeps_fc_hooks_and_checkpoint():
    torch.manual_seed(32)
    plain, packed = (OrderLinear(64, 64, 2, 2, pack=flag).cuda() for flag in (False, True))
    packed.load_state_dict(plain.state_dict(), strict=True)
    x = torch.randn(1100, 9, 64, device="cuda", requires_grad=True)
    expected, actual = plain(x), packed(x)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
    calls = []
    hook = packed.so2_m_linear[0].fc.register_forward_hook(lambda *args: calls.append(True))
    packed(x)
    hook.remove()
    assert calls == [True]
    calls.clear()
    fc = packed.so2_m_linear[0].fc

    def record(module, *args):
        if module is fc:
            calls.append(True)

    with torch.nn.modules.module.register_module_forward_hook(record):
        packed(x)
    assert calls == [True]


@pytest.mark.parametrize("file", ["equivariant_attention", "focus_attention", "so2_transport"])
def test_ir_fusion_and_checkpoint(file):
    spec = load_recipe(HERE / (file + ".yaml"))
    old = build_recipe(spec, fuse_edges=False)
    fused = build_recipe(spec)
    assert old.recipe_plan["fuse_edges"] is False and fused.recipe_plan["fuse_edges"] is True
    old.load_state_dict(fused.state_dict(), strict=True)
    fused.load_state_dict(old.state_dict(), strict=True)
    plans = [core.recipe_plan["blocks"][spec["schedule"][0]] for core in (old, fused)]
    assert plans[0]["parameters"] == plans[1]["parameters"]
    assert not plans[0]["order_packing_candidates"]
    assert plans[1]["order_packing_candidates"]
    assert list(dict(old.named_parameters())) == list(dict(fused.named_parameters()))
    ops = [op["kind"] for op in json.loads(json.dumps(plans[1]))["program"]["ops"]]
    assert "gather_degree_rotate" in ops
    assert "rotate" not in ops and "degree_gate" not in ops
    if file != "so2_transport":
        assert "rotated_sum" in ops and "head_mul" not in ops and "rotate_inv" not in ops


@pytest.mark.parametrize("shared", ["src", "pair", "gated"])
def test_observed_radial_intermediate_survives(shared):
    spec = load_recipe(HERE / "equivariant_attention.yaml")
    block = spec["blocks"]["message"]
    block["ops"].extend(
        [
            ["observe", "sum_receiver", shared],
            ["project_observed", "so3_linear", "observe", "C"],
            ["combined", "add", "proj", "project_observed"],
        ]
    )
    block["returns"]["s"] = "combined"
    ops = build_recipe(spec).recipe_plan["blocks"]["message"]["program"]["ops"]
    assert not any(op["kind"] == "gather_degree_rotate" for op in ops)
    assert any(shared in op["outputs"] for op in ops)
