"""Dual-endpoint reductions, global density, updated endpoints and their derivatives."""

from contextlib import ExitStack
from types import SimpleNamespace

import pytest
import torch

from enerzyme.models.geodite import interaction as geodite
from enerzyme.models.mp.message import angular_tiles
from enerzyme.models.mp.nn import md_kernels
from enerzyme.models.quinnet import interaction as quinnet


def _block(kind, last=False):
    if kind == "quinnet":
        return quinnet.QuinNetInteraction(8, 2, "both", last)
    return geodite.InteractionBlock(
        channels=8, num_rbf=5, lmax=2, num_heads=2, dropout=0.2, epsilon=1e-6,
        edge_spec=geodite.parse_edge_updates("linw_mlpa_ln" if kind == "geodite" else "norej"),
        update_edges=not last, evec_dim=12 if kind == "geodite" else 8, emlp_dim=16,
    )


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))])
@pytest.mark.parametrize("kind,last", [
    ("quinnet", False), ("quinnet", True),
    ("geodite", False), ("geodite", True), ("geodite_norej", False),
])
def test_angular_tiles_preserve_residuals_and_pullback(monkeypatch, kind, last, device):
    torch.manual_seed(722)
    layer = _block(kind, last).to(device=device, dtype=torch.float64).eval().requires_grad_(False)
    # Both endpoints occur in multiple tiles. Include duplicated ordered pairs,
    # self edges, unequal degrees, no reverse edge for 3 -> 1, and an isolated atom.
    i = torch.tensor([2, 0, 3, 2, 4, 3, 2, 1, 2, 5, 1], device=device)
    j = torch.tensor([1, 2, 3, 5, 0, 2, 4, 3, 1, 5, 4], device=device)

    def values(*shape):
        return torch.randn(*shape, device=device, dtype=torch.float64, requires_grad=True)

    x, v, f = values(7, 8), values(7, 8, 8), values(len(i), 8)
    axis = values(len(i), 8)
    if kind == "quinnet":
        api = quinnet
        args = (x, v, f, i, j, values(len(i)), axis)
    else:
        api = geodite
        # Geodite's original advanced indexing also accepts negative senders.
        args = (x, v, f, axis, values(len(i), 5), i, j - len(x))
    reference = layer(*args)
    monkeypatch.setattr(api, "angular_tile_size", lambda *args: 3)
    with md_kernels.md_inference_kernels():
        tiled = layer(*args)
    # Recompute outside MD. Compare each observable and an independent
    # cotangent per edge and atom, including the last partial tile.
    torch.testing.assert_close(tiled, reference, rtol=1e-10, atol=1e-11)
    live = tuple(x for x in reference if x is not None)
    cotangents = tuple(torch.randn_like(x) for x in live)
    inputs = tuple(x for x in args if x.requires_grad)
    expected = torch.autograd.grad(live, inputs, cotangents)
    actual = torch.autograd.grad(tuple(x for x in tiled if x is not None), inputs, cotangents)
    torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-11)


def test_angular_tiles_only_replay_plain_frozen_md(monkeypatch):
    monkeypatch.setattr(md_kernels, "md_cuda_enabled", lambda _: True)
    monkeypatch.setattr(angular_tiles, "md_cuda_enabled", lambda _: True)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: SimpleNamespace(total_memory=32 << 30))
    layer = _block("quinnet").double().eval()
    vector = torch.zeros(4, 8, 8, dtype=torch.float64)
    index = torch.zeros(12, dtype=torch.long)
    classes = (quinnet.QuinNetInteraction, torch.nn.Linear, torch.nn.LayerNorm)

    def limit():
        return angular_tiles.angular_tile_size(layer, vector, index, classes)

    with md_kernels.md_inference_kernels(edge_limit=3):
        assert not limit()
        layer.requires_grad_(False)
        assert limit() == 3
        assert layer._node_projections(vector, vector)[2].shape == (4, 8)
        with layer.f_proj1.register_forward_hook(lambda *args: None):
            assert not limit()
            assert layer._node_projections(vector, vector) is None
        layer.train()
        assert not limit()
        layer.eval()
    assert not limit()  # Below the automatic workspace threshold.


def test_quinnet_hoisting_matches_observed_projection_force_gradients():
    from enerzyme.models.ff import build_model
    from enerzyme.models.presets import default_params

    torch.manual_seed(201)
    params, layers = default_params("quinnet")
    params.update(dim_embedding=8, num_rbf=5)
    next(s for s in layers if s["name"] == "Core")["params"].update(num_layers=2, num_heads=2)
    model = build_model("quinnet", layers, params, verbose=0).double().train()
    # A directed PBC image duplicates the endpoints of the first edge.
    offsets = torch.zeros(6, 3, dtype=torch.float64)
    offsets[-1, 0] = 1.7
    inputs = dict(
        Ra=torch.rand(4, 3, dtype=torch.float64), Za=torch.tensor([1, 6, 7, 8]),
        idx_i=torch.tensor([0, 2, 1, 2, 0, 0]), idx_j=torch.tensor([1, 1, 3, 0, 2, 1]),
        offsets=offsets, batch_seg=torch.zeros(4, dtype=torch.long), N=[4],
    )

    def run():
        out = model(dict(inputs, Ra=inputs["Ra"].clone().requires_grad_()))
        grads = torch.autograd.grad(out["Fa"].square().sum(), tuple(model.parameters()), allow_unused=True)
        return out["E"], out["Fa"], out["atom_vector_feature"], out["atom_l2_feature"], grads

    optimized = run()
    rows = []
    with ExitStack() as stack:
        for block in model.blocks:
            stack.enter_context(block.module.src_proj.register_forward_hook(
                lambda layer, args, out: rows.append(len(args[0]))
            ))
        observed = run()
    # The projection hooks still see all six directed edges plus the four self edges.
    assert rows == [10, 10]
    torch.testing.assert_close(optimized, observed, atol=1e-10, rtol=1e-9)


def test_quinnet_preserves_custom_vector_messages(monkeypatch):
    torch.manual_seed(67)
    layer = _block("quinnet").double().eval()
    i = torch.tensor([0, 0, 1, 3])
    j = torch.tensor([1, 2, 0, 2])
    x, v = torch.randn(4, 8).double(), torch.randn(4, 8, 8).double()
    fields = (x, v, x, i, j, x[:, 0], v[:, 0])
    original = layer._vector_message
    expected = layer(*fields)[1]
    monkeypatch.setattr(layer, "_vector_message", lambda *args: original(*args) + 1)
    observed = layer(*fields)[1]
    torch.testing.assert_close(observed, expected + torch.bincount(i)[:, None, None])
