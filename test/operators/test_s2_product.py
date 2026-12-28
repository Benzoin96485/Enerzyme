"""S² product, non-contiguous channel slices and differentiable adjoints."""

import pytest
import torch

from enerzyme.models.mp.equivariant.s2.grid import SO3Grid
from enerzyme.models.mp.equivariant.s2.product import grid_product


def derivatives(x, grid, probe, optimize):
    y = grid_product(x, grid, optimize=optimize)
    g = torch.autograd.grad(y.square().mean(1).sum(), x, create_graph=True)[0]
    h = torch.autograd.grad(g, x, probe)[0]
    return y, g, h


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA kernel")
@pytest.mark.parametrize(
    "lmax,mmax,resolution,channels", [
        (2, 2, [8, 8], 64), (3, 1, [8, 5], 37), (3, 3, [8, 8], 16),
        (3, 3, [10, 9], 37), (4, 2, [14, 8], 32), (4, 4, [10, 11], 17),
    ]
)
def test_grid_product_cuda(lmax, mmax, resolution, channels):
    pytest.importorskip("triton")
    from enerzyme.models.mp.equivariant.s2._product_cuda import fused_product

    grid = SO3Grid(lmax, mmax, resolution_list=resolution, use_m_primary=True).cuda()
    gen = torch.Generator(device="cuda").manual_seed(44)
    x = torch.randn(261, grid.n_coeff, channels * 2 + 1, generator=gen, device="cuda")[:, :, 1:].requires_grad_()
    probe = torch.randn(x.shape, generator=gen, device="cuda")
    if channels == 37:
        x, probe = x._neg_view(), probe._neg_view()
    assert fused_product(x, grid) is not None
    actual = derivatives(x, grid, probe, True)
    expected = derivatives(x, grid, probe, False)
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-5)
    # A zero stride on the upstream gradient must work too.
    dy = torch.autograd.grad(fused_product(x, grid).sum(), x)[0]
    ref = torch.autograd.grad(grid_product(x, grid, optimize=False).sum(), x)[0]
    torch.testing.assert_close(dy, ref, rtol=2e-5, atol=2e-5)
    assert fused_product(x.double(), grid) is None


def test_grid_product_cpu_and_empty():
    grid = SO3Grid(2, 1, resolution_list=[8, 6], use_m_primary=True).double()
    for rows in (0, 19):
        x = torch.randn(rows, grid.n_coeff, 12, dtype=torch.double, requires_grad=True)
        a, b = grid.to_grid(x).chunk(2, -1)
        torch.testing.assert_close(grid_product(x, grid), grid.from_grid(a * b))


@pytest.mark.parametrize("memory", [False, True])
def test_fused_grid_opt_in_preserves_native_state(memory):
    from enerzyme.models.presets.so2 import equiformer_v3

    options = dict(dim_embedding=16, num_rbf=8, num_layers=1, attn_grid_resolution=[8, 8])
    if memory:
        options["attn_activation"] = "sep-merge_gates2_swiglu_mem"
    default = equiformer_v3(**options)
    fused = equiformer_v3(**options, use_fused_grid=True)
    fused.load_state_dict(default.state_dict(), strict=True)
    a, b = (model.blocks[0].module.ga.act for model in (default, fused))
    assert b.optimize_grid and not a.optimize_grid
    inputs = torch.randn(20, 9, 128)
    scalars = torch.randn(20, 192)
    torch.testing.assert_close(b(inputs, scalars), a(inputs, scalars))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA kernel")
@pytest.mark.parametrize("enabled", [True, False])
def test_checkpointed_grid_keeps_its_forward_choice(monkeypatch, enabled):
    pytest.importorskip("triton")
    from enerzyme.models.mp.equivariant.s2 import activation_v3 as act
    from enerzyme.models.mp.nn.md_kernels import md_inference_kernels

    layer = act.get_activation("sep-merge_gates2_swiglu_mem", 4, 2, [14, 8], True).cuda()
    gen = torch.Generator(device="cuda").manual_seed(93)
    x = torch.randn(101, 19, 64, generator=gen, device="cuda", requires_grad=True)
    s = torch.randn(101, 96, generator=gen, device="cuda", requires_grad=True)
    probe = torch.randn(101, 19, 32, generator=gen, device="cuda")
    calls = []
    product = act.try_grid_product

    def observe(*args):
        result = product(*args)
        calls.append(result is not None)
        return result

    monkeypatch.setattr(act, "try_grid_product", observe)

    def run(fuse):
        layer.optimize_grid = fuse
        with md_inference_kernels(enabled):
            value = layer(x, s)
        with md_inference_kernels(not enabled):
            grad = torch.autograd.grad(value, (x, s), probe, create_graph=True)
            mixed = torch.autograd.grad(sum(g.sum() for g in grad), (x, s))
        return value, *grad, *mixed

    expected = run(False)
    actual = run(True)
    assert calls == [enabled]
    torch.testing.assert_close(actual, expected, rtol=3e-5, atol=3e-5)

    calls.clear()
    with layer.grid_drop.register_forward_hook(lambda module, args, result: 2 * result):
        torch.testing.assert_close(run(True), run(False))
    assert not calls


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA kernel")
def test_grid_product_respects_edited_transforms_and_launch_bounds():
    pytest.importorskip("triton")
    from enerzyme.models.mp.equivariant.s2._product_cuda import fused_product

    grid = SO3Grid(4, 2, resolution_list=[14, 8], use_m_primary=True).cuda()
    x = torch.randn(61, 19, 64, device="cuda")
    assert fused_product(x, grid) is not None
    # The expanded views need no large allocation and must never launch.
    channels = x.new_empty(1, 1, 2**22)
    assert fused_product(x[:1].expand(2**31, -1, -1), grid) is None
    assert fused_product(channels.expand(1, 19, -1), grid) is None
    original = grid.to_grid
    grid.to_grid = lambda y: 2 * original(y)
    assert fused_product(x, grid) is None
    torch.testing.assert_close(grid_product(x, grid), grid_product(x, grid, optimize=False))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA kernel")
def test_grid_product_replays_live_strided_cotangents():
    pytest.importorskip("triton")
    from enerzyme.models.mp.equivariant.s2._product_cuda import fused_product

    grid = SO3Grid(4, 2, resolution_list=[14, 8], use_m_primary=True).cuda()
    gen = torch.Generator(device="cuda").manual_seed(304)
    x = torch.randn(61, 19, 65, device="cuda", generator=gen)[..., 1:]._neg_view().requires_grad_()
    v = torch.randn(61, 19, 64, device="cuda", generator=gen)[..., ::2]._neg_view()
    with grid.register_forward_hook(lambda *_: None):
        assert fused_product(x, grid) is None
    grid.from_grid_mat.requires_grad_()
    assert fused_product(x, grid) is None
    grid.from_grid_mat.requires_grad_(False)
    # Exercise strided, logically negated tables in both transposed pullbacks.
    for key in ("from_grid_mat", "to_grid_mat"):
        table = getattr(grid, key)
        setattr(grid, key, table.repeat_interleave(2, dim=1)[:, 1::2]._neg_view())

    def run(fused):
        y = fused_product(x, grid) if fused else grid_product(x, grid, optimize=False)
        return y, torch.autograd.grad(y, x, v)[0]

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            run(True)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        live = run(True)
    for scale in (1.0, -0.5):
        with torch.no_grad():
            x.mul_(scale)
            v.mul_(0.6)
        graph.replay()
        torch.testing.assert_close(live, run(False), atol=3e-5, rtol=3e-5)


def test_grid_checkpoint_keeps_custom_dropout_draws():
    from enerzyme.models.mp.equivariant.s2.activation_v3 import get_activation

    layer = get_activation("sep-merge_gates2_swiglu_mem", 2, 2, [8, 8], True)
    layer.optimize_grid = True
    layer.grid_drop = torch.nn.Dropout(0.25)
    x = torch.randn(7, 9, 8, requires_grad=True)
    s = torch.randn(7, 12, requires_grad=True)

    def run(fn):
        torch.manual_seed(110)
        y = fn(x, s)
        return y, *torch.autograd.grad(y.square().sum(), (x, s)), torch.rand(1)

    torch.testing.assert_close(run(layer), run(layer.kernel), atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA Graph capture")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_deterministic_grid_checkpoint_replays_without_rng_state(dtype):
    from enerzyme.models.mp.equivariant.s2.activation_v3 import get_activation

    layer = get_activation("sep-merge_gates2_swiglu_mem", 4, 2, [14, 8], True).to("cuda", dtype)
    x = torch.randn(53, 19, 64, device="cuda", dtype=dtype, requires_grad=True)
    s = torch.randn(53, 96, device="cuda", dtype=dtype, requires_grad=True)

    def run():
        y = layer(x, s)
        return y, *torch.autograd.grad(y.square().sum(), (x, s))

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            run()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        live = run()
    with torch.no_grad():
        x.mul_(.5)
        s.neg_()
    graph.replay()
    torch.testing.assert_close(live, run())
