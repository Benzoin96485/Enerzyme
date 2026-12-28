"""Cross-check the batched signed-order map against independent degree projections."""

from copy import deepcopy
from unittest.mock import patch

import pytest
import torch

from enerzyme.models.mp.equivariant.so2 import focus
from enerzyme.models.mp.equivariant.so2.focus import FocusSO2Linear
from enerzyme.models.mp.equivariant.so2.utils import packed_complex_pair
from enerzyme.models.mp.nn.md_kernels import md_inference_kernels

DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA"))]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize(
    "n_focus,edges,lmax,mmax,cin,cout,bias",
    [
        (1, 512, 2, 1, 32, 64, False),
        (2, 173, 3, 2, 5, 9, True),
        (3, 79, 4, 4, 3, 2, False),
    ],
)
def test_focus_orders_and_mixed_derivatives(device, dtype, n_focus, edges, lmax, mmax, cin, cout, bias):
    torch.manual_seed(304)
    native = FocusSO2Linear(lmax, mmax, cin, cout, n_focus, bias).to(device=device, dtype=dtype)
    layer = deepcopy(native)
    layer.pack = True
    layer.load_state_dict(native.state_dict(), strict=True)
    assert list(layer.state_dict()) == list(native.state_dict())
    # A gap between edge rows is permitted. Both sign groups still form one row.
    base = torch.randn(n_focus, edges, layer.reduced_dim + 1, cin, dtype=dtype, device=device)
    x = base[:, :, 1:].requires_grad_()
    v = torch.randn_like(x)

    def derivatives(op):
        y = op(x)
        params = tuple(op.parameters())
        grads = torch.autograd.grad(y.square().sum(), (x, *params), create_graph=True)
        mixed = torch.autograd.grad(grads[0], (x, *params), v)
        return y, grads, mixed

    reference = derivatives(native)
    with patch.object(focus, "packed_complex_pair", wraps=packed_complex_pair) as call:
        actual = derivatives(layer)
    assert call.call_count == mmax
    for call_args in call.call_args_list:
        pair = call_args.args[0]
        assert pair.data_ptr() == pair.flatten(-2).data_ptr()
        assert pair.untyped_storage().data_ptr() == base.untyped_storage().data_ptr()
    tol = 2.0e-4 if dtype == torch.float32 else 1.0e-10
    torch.testing.assert_close(actual, reference, atol=tol, rtol=tol)
    native.requires_grad_(False)
    layer.requires_grad_(False)
    torch.testing.assert_close(layer(x), native(x), atol=tol, rtol=tol)


def test_fallbacks_and_old_modules():
    layer = FocusSO2Linear(2, 2, 3, 4, pack=True)
    x = torch.randn(25, 7, 9, 3).transpose(0, 1)[:1]
    assert layer._can_pack(x)
    with patch.object(focus, "packed_complex_pair", side_effect=AssertionError("unexpected packing")):
        for input in (x[:, :0], x[:, :17], torch.randn(1, 25, 9, 6)[..., ::2]):
            assert layer(input).shape == (*input.shape[:-1], 4)
        with layer.register_forward_hook(lambda *args: None):
            caught = layer(x)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            assert layer(x).dtype == torch.bfloat16
        with md_inference_kernels(False):
            torch.testing.assert_close(caught, layer(x))
        del layer.pack
        torch.testing.assert_close(caught, layer(x))


def test_focus_compiled_fallback():
    layer = FocusSO2Linear(2, 2, 3, 4, pack=True).double()
    x = torch.randn(1, 32, 9, 3, dtype=torch.double)
    compiled = torch.compile(layer, fullgraph=True, backend="eager")
    torch.testing.assert_close(compiled(x), layer(x))


@pytest.mark.parametrize("device", DEVICES)
def test_dpa4_force_loss(device):
    from enerzyme.diagnostics.harness import build
    from enerzyme.models.presets import default_params

    torch.manual_seed(21)
    params, layers = default_params("dpa4")
    for entry in layers:
        if entry["name"] == "Core":
            entry["params"].update(channels=8, n_focus=2, focus_dim=4, n_blocks=1, mmax=2, ffn_neurons=16)
    native = build("dpa4", layers, params).double().to(device)
    model = build("dpa4", layers, dict(params, use_fused_edges=True)).double().to(device)
    assert not native.blocks[0].module.so2_conv.so2_layers[0].pack
    with torch.no_grad():
        native.blocks[0].module.so2_conv.post_mix.weight.normal_(std=0.04)
    model.load_state_dict(native.state_dict(), strict=True)
    n = 12
    i, j = torch.where(~torch.eye(n, dtype=torch.bool, device=device))
    batch = dict(
        idx_i=i,
        idx_j=j,
        Za=torch.arange(n, device=device) % 7 + 1,
        N=[n],
        Ra=2.5 * torch.rand(n, 3, dtype=torch.double, device=device),
        batch_seg=torch.zeros(n, dtype=torch.long, device=device),
    )

    def run(op):
        out = op({**batch, "Ra": batch["Ra"].clone().requires_grad_()})
        loss = out["Fa"].square().mean()
        grads = torch.autograd.grad(loss, tuple(op.parameters()), allow_unused=True)
        named = {k: g for (k, _), g in zip(op.named_parameters(), grads)}
        assert any(g is not None and g.abs().max() > 0 for k, g in named.items() if ".weight_m." in k)
        return out["E"], out["Fa"], named

    expected = run(native)
    with patch.object(focus, "packed_complex_pair", wraps=packed_complex_pair) as call:
        actual = run(model)
    assert call.call_count == 6
    # DPA4 degree normalization uses float32 statistics in both modes.
    torch.testing.assert_close(actual, expected, atol=1.0e-7, rtol=1.0e-5)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("convolution", [False, True])
def test_gapped_order_projection_without_packing(device, convolution):
    from enerzyme.models.mp.equivariant.so2 import ops

    make = ops.SO2_m_Convolution if convolution else ops.SO2MLinear
    limits = ([4], [2]) if convolution else (4, 2)
    channels = 64 if device == "cuda" else 7
    layer = make(1, channels, channels, *limits).double().to(device).eval().requires_grad_(False)
    assert not getattr(layer, "pack", False)
    n = 1024 if device == "cuda" else 17
    grid = torch.randn(n, 19, channels, dtype=torch.double, device=device)
    x = torch._neg_view(grid[:, 5:13].view(n, 2, 4 * channels)).requires_grad_()
    assert not x.is_contiguous()
    seen = []

    original = ops.frozen_order_input

    def project(fc, inputs, **options):
        value = original(fc, inputs, **options)
        seen.append(value.is_contiguous())
        return value

    def run():
        y = layer(x)
        dx, = torch.autograd.grad(y.square().sum(), x, create_graph=True)
        return y, dx, torch.autograd.grad(dx.square().sum(), x)[0]

    with patch.object(ops, "frozen_order_input", project):
        with md_inference_kernels(False):
            expected = run()
        torch.testing.assert_close(run(), expected, rtol=1e-11, atol=1e-11)
        with layer.fc.register_forward_pre_hook(lambda _, args: None):
            layer(x)
        layer.requires_grad_(True)
        layer(x)
    assert seen == [False, True, False, False]
    layer.requires_grad_(False)
    with patch.object(ops, "frozen_order_input", project):
        layer(x[:-1])
        narrow = make(1, channels, channels - 1, *limits).double().to(device).eval().requires_grad_(False)
        narrow(x)
        with patch.object(layer, "pack", True, create=True):
            layer(x[:17])  # too few rows for packing on either device
    assert seen[-3:] == [device == "cpu", device == "cpu", True]
    with torch.autocast(device):
        assert ops.frozen_order_input(layer.fc, x) is x
    with patch.object(torch, "are_deterministic_algorithms_enabled", return_value=True):
        assert ops.frozen_order_input(layer.fc, x) is x
    if not convolution:
        layer.optimize = False
        with patch.object(ops, "frozen_order_input", side_effect=AssertionError):
            torch.testing.assert_close(run(), expected)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_unbatched_packing_follows_view_and_weight_shape(device, dtype):
    from enerzyme.models.mp.equivariant.so2 import ops
    from enerzyme.models.mp.equivariant.so2.utils import can_pack_frozen_pair, frozen_order_input

    layer = ops.SO2MLinear(1, 13, 7, 2, 2).to(device=device, dtype=dtype)
    inputs = layer.in_features
    x = torch.randn(3 * inputs, 7, inputs, dtype=dtype, device=device)[:, 2:4].requires_grad_()
    assert not can_pack_frozen_pair(layer.fc, x)
    layer.requires_grad_(False)
    assert can_pack_frozen_pair(layer.fc, x)
    assert not can_pack_frozen_pair(layer.fc, x[:-1])
    assert frozen_order_input(layer.fc, x[:-1]).is_contiguous()
    spaced = torch.randn(len(x), 4, inputs, dtype=dtype, device=device)[:, ::2]
    assert not can_pack_frozen_pair(layer.fc, spaced)
    assert can_pack_frozen_pair(layer.fc, x.contiguous())
    with layer.fc.register_forward_hook(lambda *args: None):
        assert not can_pack_frozen_pair(layer.fc, x)
        assert frozen_order_input(layer.fc, x) is x
    with md_inference_kernels(False):
        assert not can_pack_frozen_pair(layer.fc, x)
        assert frozen_order_input(layer.fc, x) is x

    def run(packed):
        layer.pack = packed
        y = layer(x)
        (vjp,) = torch.autograd.grad(y.sin().sum(), x, create_graph=True)
        return y, vjp, torch.autograd.grad(vjp.square().sum(), x)[0]

    with patch.object(ops, "packed_complex_pair", wraps=packed_complex_pair) as op:
        expected = run(False)
        actual = run(True)
        op.assert_called_once()
    torch.testing.assert_close(
        actual,
        expected,
        rtol=1.0e-5 if dtype == torch.float32 else 1.0e-12,
        atol=2.0e-6 if dtype == torch.float32 else 1.0e-12,
    )
