"""Check complete receiver neighborhoods and coordinate derivatives across MD tiles."""
from functools import partial
from importlib import import_module

import pytest
import torch


@pytest.mark.parametrize("name", ["escn", "equiformer_v2", "equiformer_v3", "tece"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_tiled_spherical_forces(name, dtype, monkeypatch):
    from enerzyme.models.ff import build_model
    from enerzyme.models.mp.message import receiver_tiles as md

    torch.manual_seed(31)
    model = build_model(name, verbose=0).to(dtype=dtype).eval().requires_grad_(False)
    positions = torch.randn(7, 3, dtype=dtype)
    # Keep atom 6 isolated. Shuffle the directed edges so tiles must preserve
    # both the local sender indices and each receiver's softmax denominator.
    edges = torch.combinations(torch.arange(6), r=2)
    edges = torch.cat((edges, edges.flip(1)))
    edges = edges[torch.randperm(len(edges))]

    def evaluate():
        batch = dict(Ra=positions.clone().requires_grad_(True), Za=torch.tensor([1, 6, 7, 8, 1, 6, 8]),
                     idx_i=edges[:, 0], idx_j=edges[:, 1], batch_seg=torch.zeros(7, dtype=torch.long))
        result = model(batch)
        return result["E"].detach(), result["Fa"].detach()

    reference = evaluate()
    interaction = import_module(f"enerzyme.models.{name}.interaction")
    target_names = {"MessageBlock", "EquivariantGraphAttention", "SO2EquivariantGraphAttention",
                    "UvSO2TensorProduct"}
    layer = next(layer for layer in model.modules() if type(layer).__name__ in target_names)
    monkeypatch.setattr(md, "md_cuda_enabled", lambda _: True)
    large = torch.empty(32768, 1, dtype=dtype)
    assert md.use_receiver_tiles(layer, large)
    hook = next(layer.children()).register_forward_hook(lambda *_: None)
    assert not md.use_receiver_tiles(layer, large)
    hook.remove()
    monkeypatch.setattr(interaction, "use_receiver_tiles", lambda _module, _radial: True)
    tiled = partial(md.receiver_tiles, edge_limit=4)
    monkeypatch.setattr(md, "receiver_tiles", tiled)
    if hasattr(interaction, "receiver_tiles"):
        monkeypatch.setattr(interaction, "receiver_tiles", tiled)
    actual = evaluate()
    rtol, atol = (2e-4, 2e-5) if dtype == torch.float32 else (2e-9, 1e-10)
    for output, expected in zip(actual, reference):
        torch.testing.assert_close(output, expected, rtol=rtol, atol=atol)
