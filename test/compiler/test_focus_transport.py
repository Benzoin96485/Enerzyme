"""Joint radial mixing, SO(2) transport and envelope-gated reduction in DPA4."""
from copy import deepcopy
from unittest.mock import patch

import pytest
import torch

from enerzyme.models.dpa4 import so2
from enerzyme.models.mp.nn.md_kernels import md_inference_kernels

DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA"))]


def _inputs(layer, edges, device, dtype):
    nodes, dim = 13, layer.ebed_dim
    options = dict(dtype=dtype, device=device)

    def feature(*shape):
        return (torch.randn(*shape, **options) * 0.4).requires_grad_()

    cutoff = torch.rand(edges, 1, **options)
    cutoff[::5] = 0
    empty = torch.empty(0, **options)
    cache = so2.EdgeCache(
        src=torch.randint(nodes - 1, (edges,), device=device),
        dst=torch.randint(nodes - 1, (edges,), device=device),
        edge_vec=empty,
        edge_rbf=empty,
        edge_env=cutoff.requires_grad_(),
        deg=empty,
        inv_sqrt_deg=empty,
        D_full=feature(edges, dim, dim),
        Dt_full=feature(edges, dim, dim),
    )
    x = feature(nodes, dim, layer.channels)
    radial = feature(edges, layer.lmax + 1, layer.channels)
    return x, cache, radial


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize(
    "mode,rank,lmax,mmax,focus,width,heads,edges",
    [
        ("degree_channel", 1, 2, 1, 4, 16, 2, 911),  # shared rotated_sum CUDA specialization
        ("degree_channel", 2, 3, 2, 2, 5, 3, 57),
        ("degree_channel", 0, 2, 2, 1, 7, 0, 79),
        ("degree", 1, 2, 0, 2, 4, 1, 53),
        ("none", 0, 2, 1, 3, 3, 2, 62),
    ],
)
def test_focus_transport_derivatives(device, dtype, mode, rank, lmax, mmax, focus, width, heads, edges):
    torch.manual_seed(44)
    native = so2.SO2Convolution(
        lmax, mmax, 7, n_focus=focus, focus_dim=width, n_atten_head=heads,
        mixing_layers=1, radial_so2_mode=mode, radial_so2_rank=rank,
    ).to(device=device, dtype=dtype)
    assert not native.fuse_edges
    with torch.no_grad():
        native.post_mix.weight.normal_(std=0.1)
        native.degree_index_m[:lmax + 1] = native.degree_index_m[:lmax + 1].flip(0)
        native.inv_rescale_full.uniform_(0.3, 1.6)
        if heads:
            native.z_bias.normal_()
    candidate = deepcopy(native)
    candidate.fuse_edges = True
    candidate.load_state_dict(native.state_dict(), strict=True)
    x, cache, radial = _inputs(native, edges, device, dtype)
    inputs = (x, cache.edge_env, radial, cache.D_full, cache.Dt_full)

    def derivatives(layer):
        y = layer(x, cache, radial)
        variables = (*inputs, *layer.parameters())
        grad = torch.autograd.grad(y.square().sum(), variables, create_graph=True)
        mixed = torch.autograd.grad(sum(g.square().sum() for g in grad[:len(inputs)]), variables)
        return y, grad, mixed

    ref = derivatives(native)
    with patch.object(so2, "rotated_sum", wraps=so2.rotated_sum) as reduction:
        result = derivatives(candidate)
    assert reduction.call_count == 1
    assert reduction.call_args.args[0].shape == (edges, focus if heads else 1)
    assert result[0][-1].count_nonzero() == 0
    tol = 1e-4 if dtype == torch.float32 else 1e-10
    torch.testing.assert_close(result[0], ref[0], rtol=tol, atol=tol)
    if heads and dtype == torch.float64:
        # DPA4 normalizes in float32, so its backward pass rounds again
        # after the contraction order changes, even for a double model.
        torch.testing.assert_close(result[1:], ref[1:], rtol=3e-6, atol=1e-8)
    else:
        torch.testing.assert_close(result[1:], ref[1:], rtol=tol, atol=tol)


def test_focus_transport_hooks_and_fallbacks():
    layer = so2.SO2Convolution(2, 1, 5, mixing_layers=1)
    with torch.no_grad():
        layer.post_mix.weight.normal_(std=0.1)
    args = _inputs(layer, 24, "cpu", torch.float32)
    ref = layer(*args)
    layer.fuse_edges = True
    shapes = []

    def watch(_module, inputs):
        shapes.append(inputs[1].shape)

    with layer.radial_mixer.register_forward_pre_hook(watch):
        torch.testing.assert_close(layer(*args), ref)
    assert shapes == [(24, layer.D_m_trunc, layer.hidden_channels)]
    with patch.object(so2, "rotated_sum", side_effect=AssertionError("unexpected reduction")):
        with layer.aggregate.register_forward_hook(lambda *args: None):
            torch.testing.assert_close(layer(*args), ref)
        with layer.attn_radial_bias.register_forward_hook(lambda *args: None):
            torch.testing.assert_close(layer(*args), ref)
        with md_inference_kernels(False):
            torch.testing.assert_close(layer(*args), ref)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            assert layer(*args).dtype == torch.bfloat16
        del layer.fuse_edges
        torch.testing.assert_close(layer(*args), ref)


def test_focus_transport_compile_and_empty():
    layer = so2.SO2Convolution(2, 1, 5, mixing_layers=1).double()
    with torch.no_grad():
        layer.post_mix.weight.normal_(std=0.1)
    layer.fuse_edges = True
    args = _inputs(layer, 32, "cpu", torch.float64)
    compiled = torch.compile(layer, fullgraph=True, backend="eager")
    torch.testing.assert_close(compiled(*args), layer(*args))
    empty = _inputs(layer, 0, "cpu", torch.float64)
    assert layer(*empty).count_nonzero() == 0
