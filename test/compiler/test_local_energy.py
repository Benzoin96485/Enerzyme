"""Locality is a property of the scheduled dependencies, including carried state."""

from pathlib import Path

import pytest
import torch

from enerzyme.diagnostics.harness import build, make_batch, random_molecules, recipe_pipeline
from enerzyme.models.mp.fusion import compile_layers
from enerzyme.models.mp.recipe import local_energy_forces, require_center_local
from ..bindings.test_recipe_allegro_binding import _pair

FIRST = Path(__file__).resolve().parents[2] / "example/compiler/first_network.yaml"


def network(kind):
    if kind == "bound":
        return _pair(l_max=2, num_tensor_features=8)[1]
    layers, params = recipe_pipeline(FIRST)
    spec = params["recipe"]
    if kind != "first":
        block = spec["blocks"]["exchange"]
        # The first layer reads atomic embeddings, the second reads a
        # separate state populated either before or after the first sum.
        spec["schema"] = 2
        spec["state"] = {"saved": {"domain": "node", "irrep": "0e", "width": "C"}}
        block["returns"] = {"x": "next_x", "saved": "next_x" if kind == "two_hop" else "x"}
        spec["blocks"]["read"] = dict(
            ops=[["s", "sender", "saved"], ["message", "mul", "s", "window"],
                 ["a", "sum_receiver", "message"], ["out", "add", "a", "x"]],
            returns={"x": "out", "saved": "saved"})
        spec["schedule"] += ["read", "exchange" if kind == "tied" else "read"]
    return build("recipe", layers, params)


def batch(device, dtype):
    d = make_batch(random_molecules(43, [4, 3, 1]), dtype)
    i, j = d["idx_i"], d["idx_j"]
    # Unsorted repeated images, one reverse pair outside the cutoff and an isolate.
    offsets = torch.zeros(len(i) + 4, 3, dtype=dtype)
    offsets[-4:, 2] = torch.tensor([.7, -.7, 22., -22.], dtype=dtype)
    order = torch.randperm(len(offsets), generator=torch.Generator().manual_seed(52))
    d.update(idx_i=torch.cat([i, i[:1], j[:1], i[1:2], j[1:2]])[order],
             idx_j=torch.cat([j, j[:1], i[:1], j[1:2], i[1:2]])[order], offsets=offsets[order])
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in d.items()}


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("kind", ["first", "saved", "bound"])
def test_all_neighbor_forces_contribute_before_loss_and_mixed_derivatives(kind, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA")
    torch.manual_seed(81)
    dtype = torch.double
    model = compile_layers(network(kind).to(dtype=dtype, device=device).train())
    data = batch(device, dtype)

    def step(limit=None):
        model.zero_grad(set_to_none=True)
        fields = dict(data, Ra=data["Ra"].detach().requires_grad_())
        result = model(fields) if limit is None else local_energy_forces(model, fields, tile_edges=limit)
        e, f = result["E"], result["Fa"]
        ((e - .5).square().mean() + (f - fields["Ra"].cos()).square().mean()).backward()
        return result["Ea"], e, f, fields["Ra"].grad, {k: p.grad for k, p in model.named_parameters()}

    full = step()
    assert full[2].abs().max() > 0
    torch.testing.assert_close(step(3), full, rtol=1e-9, atol=1e-10)
    with torch.autograd.graph.saved_tensors_hooks(lambda x: x.detach().clone(), lambda x: x):
        torch.testing.assert_close(step(7), full, rtol=1e-9, atol=1e-10)
    for k in ("idx_i", "idx_j", "offsets"):
        data[k] = data[k][:0]
    torch.testing.assert_close(step(7), step(), rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("kind, step", [("two_hop", 1), ("tied", 2)])
def test_sender_must_not_read_another_receivers_reduction(kind, step):
    with pytest.raises(ValueError, match=f"step {step} .*aggregated sender"):
        require_center_local(network(kind))


def test_eligibility_checks_the_actual_gradient_and_inputs():
    model = network("bound").train()
    data = batch("cpu", torch.double)
    require_center_local(model)
    with pytest.raises(ValueError, match="raw graph fields"):
        local_energy_forces(model, dict(data, Ea=0.), tile_edges=6)
    with pytest.raises(ValueError, match="cell alone"):
        cell_only = dict(data, cell=torch.eye(3))
        del cell_only["offsets"]
        local_energy_forces(model, cell_only, tile_edges=6)
    for bad in (None, data["offsets"][:1], data["offsets"].long()):
        with pytest.raises(ValueError, match="raw graph"):
            local_energy_forces(model, dict(data, offsets=bad), tile_edges=6)
    x = data["Ra"].detach().requires_grad_()
    with x.register_hook(lambda g: g * 0), pytest.raises(ValueError, match="coordinate gradient hook"):
        local_energy_forces(model, dict(data, Ra=x), tile_edges=6)
    with pytest.raises(ValueError, match="constant image"):
        local_energy_forces(model, dict(data, Ra=x, offsets=data["offsets"] * x[0]), tile_edges=6)
    with pytest.raises(ValueError, match="edge indices"):
        local_energy_forces(model, dict(data, idx_i=data["idx_i"] - 1), tile_edges=6)
    with model.post_sequence[-1].register_forward_hook(lambda *_: None), pytest.raises(ValueError, match="Force"):
        require_center_local(model)
    # This flag changes only the embedding pullback. Forward and forces can still agree.
    model.pre_sequence[-1].center.scale_grad_by_freq = True
    with pytest.raises(ValueError, match="frequency-dependent"):
        require_center_local(model)


def test_assessment_shows_storage_options_separately_from_quality():
    from enerzyme import assess
    from enerzyme.diagnostics.assessment import _summary

    one = assess(FIRST, init_seed=5)
    assert one["local_energy_tiles"]["eligible"]
    assert "local_energy_forces" in _summary(one)
    two = assess(network("two_hop"))
    assert not two["local_energy_tiles"]["eligible"]
    assert "aggregated sender" in two["local_energy_tiles"]["reason"]
    assert "local_energy_tiles" not in two["review"]
