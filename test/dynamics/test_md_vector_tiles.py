"""Receiver tiling preserves the complete node, edge and input derivatives."""
from types import SimpleNamespace

import pytest
import torch

from enerzyme.models.et.interaction import EquivariantMultiHeadAttention
from enerzyme.models.freecg.interaction import FreeCGInteraction
from enerzyme.models.mp.message.vector_tiles import VectorReceiverTiles
from enerzyme.models.mp.nn.md_kernels import md_inference_kernels
from enerzyme.models.visnet.interaction import ViSInteraction


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))])
@pytest.mark.parametrize("model,vertex,last", [
    ("visnet", "none", False), ("visnet", "node", True), ("visnet", "edge", False),
    ("freecg", "edge", False), ("et", "none", False),
])
def test_receiver_tiles_match_native_values_and_vjp(model, vertex, last, device):
    torch.manual_seed(741)
    n, width = 7, 8
    receiver = torch.tensor([2, 0, 3, 2, 4, 3, 2, 1, 2, 5, 1, 2], device=device)
    sender = torch.tensor([1, 2, 3, 5, 0, 2, 4, 0, 1, 5, 4, 4], device=device)
    # Includes duplicate edges, self pairs, an isolated node, and more edges
    # for node 2 than fit in the nominal tile budget.
    if model == "et":
        layer = EquivariantMultiHeadAttention(width, 5, 2, "both", False)
        angular, edge_width = 3, 5
    else:
        args = (width, 2, vertex, "max_min", False, last)
        layer = ViSInteraction(*args) if model == "visnet" else FreeCGInteraction(*args, num_groups=2)
        angular, edge_width = 8, width
    layer.to(device=device, dtype=torch.float64).eval().requires_grad_(False)

    def values(*shape):
        return torch.randn(*shape, dtype=torch.float64, device=device, requires_grad=True)

    scalar, vector = values(n, width), values(n, angular, width)
    edge = values(len(sender), edge_width)
    window, direction = values(len(sender)), values(len(sender), angular)
    fields = (scalar, vector, edge, window, direction)
    plan = VectorReceiverTiles(receiver, sender, vector, workspace_bytes=2 * width * angular * 8)
    assert len(plan.tiles) >= 3
    # The pullback may execute after leaving the calculator kernel scope.
    with md_inference_kernels(True):
        tiled = plan.update(layer, *fields)
    if model == "et":
        native = layer(scalar, vector, receiver, sender, edge, window, direction)
    else:
        native = layer(scalar, vector, edge, receiver, sender, window, direction)
    live_tiled, live_native, gradients = [], [], []
    for a, b in zip(tiled, native):
        if b is None:
            assert a is None
        else:
            torch.testing.assert_close(a, b)
            live_tiled.append(a)
            live_native.append(b)
            gradients.append(torch.randn_like(b))
    dt = torch.autograd.grad(live_tiled, fields, gradients)
    dn = torch.autograd.grad(live_native, fields, gradients)
    for a, b in zip(dt, dn):
        torch.testing.assert_close(a, b)


def test_tile_dispatch_on_frozen_unobserved_layers(monkeypatch):
    from enerzyme.models.mp.message import vector_tiles
    monkeypatch.setattr(vector_tiles, "_MIN_MESSAGE_BYTES", 0)
    monkeypatch.setattr(vector_tiles, "md_cuda_enabled", lambda _vector: True)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _device: SimpleNamespace(total_memory=32 << 30))
    vector = torch.zeros(4, 8, 8, dtype=torch.float64)
    edges = torch.tensor([0, 1])
    for layer in (ViSInteraction(8, 2, "none", "none", False, False),
                  FreeCGInteraction(8, 2, "none", "none", False, False, num_groups=2),
                  EquivariantMultiHeadAttention(8, 5, 2, "both", False)):
        layer.eval()
        assert not vector_tiles.use_vector_tiles(layer, vector, edges)
        layer.requires_grad_(False)
        assert vector_tiles.use_vector_tiles(layer, vector, edges)
        with layer.q_proj.register_forward_hook(lambda *args: None):
            assert not vector_tiles.use_vector_tiles(layer, vector, edges)
        if isinstance(layer, FreeCGInteraction):
            layer.group_cg.tp = torch.nn.Identity()
            assert not vector_tiles.use_vector_tiles(layer, vector, edges)


def test_tile_dispatch_accounts_for_gpu_capacity(monkeypatch):
    from enerzyme.models.mp.message import vector_tiles
    monkeypatch.setattr(vector_tiles, "md_cuda_enabled", lambda _vector: True)
    layer = EquivariantMultiHeadAttention(128, 32, 8, "both", True).eval().requires_grad_(False)
    vector = torch.empty(1, 3, 128, dtype=torch.float32)
    edges = torch.empty(1, dtype=torch.long).expand(280_000)
    # An ET message of about 410 MiB fits the native budget at 32 GiB.
    for gib, tiled in ((16, True), (24, True), (32, False), (80, False)):
        props = SimpleNamespace(total_memory=gib << 30)
        monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _device: props)
        assert vector_tiles.use_vector_tiles(layer, vector, edges) is tiled
