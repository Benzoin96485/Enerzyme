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


def _compare_gather(device, dtype, n_edges, lmax, local, channels, pair, require, expect_cuda, *, signed=False, first_layer=False):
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
        start = 1 if first_layer else 0
        mixed = torch.autograd.grad(grad[start:], (*fields, upstream), probes[start:],
                                    allow_unused=True, materialize_grads=True)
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
        (4, 19, 128, True, (True, True, True)),
        (4, 13, 53, False, (True, True, True)),
        (4, 25, 64, True, (False, True, True)),
        (2, 9, 64, True, (False, True, True)),
        (2, 9, 64, True, (True, False, False)),
        (2, 9, 64, True, (True, True, False)),
        (3, 14, 64, False, (True, True, True)),
    ],
)
def test_gather_cuda(lmax, local, channels, pair, require):
    pytest.importorskip("triton")
    _compare_gather("cuda", torch.float32, 1031, lmax, local, channels, pair, require, True)


@CUDA
def test_gather_mixed_first_layer():
    pytest.importorskip("triton")
    # Initial node embeddings are trainable but independent of coordinates.
    _compare_gather("cuda", torch.float32, 1031, 3, 10, 64, False, (True,) * 3, True, first_layer=True)


@CUDA
@pytest.mark.parametrize("first_layer", [False, True])
def test_gather_split_preserves_rotation_residual(monkeypatch, first_layer):
    pytest.importorskip("triton")
    from enerzyme.models.mp.equivariant.so2 import _radial_cuda as kernel

    # Test an off-diagonal entry of the l=1 block. The two halves nearly
    # cancel. Rounding the second dot before adding it loses the last 16 terms.
    ids = torch.arange(512, device="cuda")
    degree = so3_expand_index(2, 2)[1].cuda()
    x = torch.zeros(512, 9, 64, device="cuda")
    x[:, 1] = 4 if first_layer else 2
    g = torch.full((512, 3, 64), 1.0 if first_layer else 2.0, device="cuda")
    a = torch.eye(9, device="cuda").expand(512, -1, -1).contiguous()
    grad = torch.zeros_like(x)
    grad[:, 2, :16] = 4 if first_layer else 2
    grad[:, 2, 32:48] = -grad[:, 2, :16]
    grad[:, 2, 48:] = 2.0 ** (-21 if first_layer else -20)
    probes = (x.detach(), torch.full_like(g, 4 if first_layer else 2), torch.zeros_like(a))
    fields = tuple(t.requires_grad_() for t in (x, g, a))
    y = gather_degree_rotate(*fields, degree, ids)
    assert "GatherRotate" in type(y.grad_fn).__name__
    vjp = torch.autograd.grad(y, fields, grad.requires_grad_(), create_graph=True)
    start = int(first_layer)
    launches = []
    run = kernel._radial.run

    def record(*args, **kwargs):
        result = run(*args, **kwargs)
        launches.append((args[-2], kwargs["STEPS"], kwargs["grid"], args[11] is not None))
        return result

    monkeypatch.setattr(kernel._radial, "run", record)
    for block in (64, 32):
        monkeypatch.setattr(kernel, "_mixed_tile", lambda *args: block)
        *_, da = torch.autograd.grad(vjp[start:], (grad, *fields), probes[start:], retain_graph=block == 64)
        assert launches == [(block, 64 // block, (512, 1, 1), not first_layer)]
        launches.clear()
        # 16 * 8 * 2**-20, or 16 * 16 * 2**-21 without the node tangent.
        torch.testing.assert_close(da[:, 2, 1], da.new_full((512,), 2.0 ** -13), rtol=0, atol=0)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="two CUDA devices required")
def test_gather_rechecks_resources_on_device_switch(monkeypatch):
    pytest.importorskip("triton")
    from enerzyme.models.mp.equivariant.so2 import _radial_cuda as kernel

    home = torch.cuda.current_device()
    other = (home + 1) % torch.cuda.device_count()
    warmup = kernel._radial.warmup
    queries = []

    def record(*args, **kwargs):
        queries.append(torch.cuda.current_device())
        return warmup(*args, **kwargs)

    monkeypatch.setattr(kernel, "_last_mixed", [None, None])
    monkeypatch.setattr(kernel._radial, "warmup", record)
    for device in (home, other, other, home):
        _compare_gather(torch.device("cuda", device), torch.float32, 1031, 2, 9, 64, True, (True,) * 3, True)
        assert torch.cuda.current_device() == home
    assert queries == [home, other, home]


def test_mixed_tile_tracks_specialization_without_caching_tensors(monkeypatch):
    from types import SimpleNamespace

    pytest.importorskip("triton")
    from enerzyme.models.mp.equivariant.so2 import _radial_cuda as kernel

    # The loader can expose metadata lazily. Missing information must not
    # force the narrower launch or prevent a later query.
    compiled = SimpleNamespace(run=object())
    calls = []

    def warmup(*args, **kwargs):
        calls.append(args[-2:])
        return compiled

    monkeypatch.setattr(kernel, "_last_mixed", [None, None])
    monkeypatch.setattr(kernel, "_radial", SimpleNamespace(warmup=warmup))
    x = torch.empty(17)

    def tile(t, edges=17, local=9, second=None, node=True):
        return kernel._mixed_tile((t, second), (8, 9, local, 3, 64, 64), (edges, 1, 1), node)

    assert tile(x) == 64
    compiled.n_spills = 64
    assert tile(x) == 32
    compiled.n_spills = 0
    assert tile(x, node=False) == 64
    assert tile(torch.empty_like(x), edges=31) == 32
    assert tile(x[1:]) == 64
    compiled.n_spills = 64
    assert tile(x[1:], local=7) == 32
    compiled.n_spills = 63
    assert tile(x[1:], local=7, second=x) == 64
    assert calls == [(64, True)] * 6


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
def test_gather_degree_reduction_ignores_padding():
    pytest.importorskip("triton")
    # There are no degree-0 coefficients. A non-finite cotangent must not
    # propagate through padded rows and into that unused gate.
    x = torch.ones(8, 25, 8, device="cuda")
    g = torch.ones(512, 5, 8, device="cuda", requires_grad=True)
    a = torch.ones(512, 19, 25, device="cuda")
    degree = torch.arange(25, device="cuda") % 4 + 1
    first = torch.arange(512, device="cuda") % 8

    def gradient(fast):
        y = gather_degree_rotate(x, g, a, degree, first, optimize=fast)
        assert ("GatherRotate" in type(y.grad_fn).__name__) == fast
        v = torch.ones_like(y)
        v[0, 0, 0] = torch.inf
        return torch.autograd.grad(y, g, v)[0]

    torch.testing.assert_close(gradient(True), gradient(False))


@CUDA
def test_gather_batched_cotangents():
    pytest.importorskip("triton")
    torch.manual_seed(23)
    fields = tuple(
        (torch.randn(*shape, device="cuda") / 8).requires_grad_()
        for shape in ((37, 32, 8), (512, 5, 16), (512, 32, 32))
    )
    degree = torch.arange(32, device="cuda") % 5
    ids = torch.randint(37, (2, 512), device="cuda")
    v = torch.randn(2, 512, 32, 16, device="cuda").requires_grad_()
    probes = tuple(torch.randn(2, *x.shape, device="cuda") / 8 for x in fields)

    def run(fast):
        y = gather_degree_rotate(*fields, degree, *ids, optimize=fast)
        assert ("GatherRotate" in type(y.grad_fn).__name__) == fast
        batch = torch.autograd.grad(y, fields, v, is_grads_batched=True, retain_graph=True)
        first = torch.autograd.grad(y, fields, v[0], create_graph=True)
        mixed = torch.autograd.grad(first, (*fields, v), probes, is_grads_batched=True)
        return batch, mixed

    torch.testing.assert_close(run(True), run(False), atol=3e-5, rtol=3e-5)


@CUDA
def test_gather_no_false_gradient_for_a_linear_argument():
    pytest.importorskip("triton")
    torch.manual_seed(584)
    x, g, a = fields = tuple(
        (torch.randn(*shape, device="cuda") / 8).requires_grad_()
        for shape in ((43, 25, 8), (512, 5, 8), (512, 19, 25))
    )
    degree = torch.arange(25, device="cuda") % 5
    ids = torch.arange(512, device="cuda") % len(x)
    v = torch.randn(512, 19, 8, device="cuda")

    # The force-like derivative in x can update g and A but not x itself.
    # Materializing a zero on this absent path would still apply AdamW decay.
    for higher in (False, True):
        y = gather_degree_rotate(*fields, degree, ids)
        assert "GatherRotate" in type(y.grad_fn).__name__
        dx = torch.autograd.grad(y, x, v, create_graph=True)[0]
        xx, xg, xa = torch.autograd.grad(dx.sum(), fields, create_graph=higher, allow_unused=True)
        assert xx is None and xg is not None and xa is not None
        if higher:
            xgx, xgg, xga = torch.autograd.grad(xg.sum(), fields, allow_unused=True)
            assert xgx is None and xgg is None and xga is not None
    y = gather_degree_rotate(x, g.detach(), a.detach(), degree, ids)
    assert not torch.autograd.grad(y, x, v, create_graph=True)[0].requires_grad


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
