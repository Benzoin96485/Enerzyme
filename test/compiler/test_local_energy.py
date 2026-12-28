"""Locality is a property of the scheduled dependencies, including carried state."""

from dataclasses import replace
from pathlib import Path

import pytest
import torch

from enerzyme.diagnostics.harness import build, make_batch, random_molecules, recipe_pipeline
from enerzyme.models import layers as L
from enerzyme.models.mp.fusion import compile_layers
from enerzyme.models.mp.precision_core import CoreRegion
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


def _step(model, data, limit=None):
    model.zero_grad(set_to_none=True)
    fields = dict(data, Ra=data["Ra"].detach().requires_grad_())
    result = model(fields) if limit is None else local_energy_forces(model, fields, tile_edges=limit)
    e, f = result["E"], result["Fa"]
    ((e - .5).square().mean() + (f - fields["Ra"].cos()).square().mean()).backward()
    return result["Ea"], e, f, fields["Ra"].grad, {k: p.grad for k, p in model.named_parameters()}


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("kind", ["first", "saved", "bound", "screened"])
def test_all_neighbor_forces_contribute_before_loss_and_mixed_derivatives(kind, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA")
    torch.manual_seed(81)
    dtype = torch.double
    model = network("first" if kind == "screened" else kind)
    if kind == "screened":
        model.post_sequence.insert(-2, L.ScreenedZBLRepulsionEnergyLayer())
    model = compile_layers(model.to(dtype=dtype, device=device).train())
    data = batch(device, dtype)

    def step(limit=None):
        return _step(model, data, limit)

    full = step()
    assert full[2].abs().max() > 0
    torch.testing.assert_close(step(3), full, rtol=1e-9, atol=1e-10)
    with torch.autograd.graph.saved_tensors_hooks(lambda x: x.detach().clone(), lambda x: x):
        torch.testing.assert_close(step(7), full, rtol=1e-9, atol=1e-10)
    for k in ("idx_i", "idx_j", "offsets"):
        data[k] = data[k][:0]
    torch.testing.assert_close(step(7), step(), rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("wide_inputs", [False, True])
@pytest.mark.parametrize("repulsion", [False, True])
def test_local_pair_precision_and_energy_terms(wide_inputs, repulsion):
    from enerzyme.models.presets import default_params

    torch.manual_seed(8)
    params, layers = default_params("allegro")
    params.update(dim_edge=8, num_rbf=5, avg_num_neighbors=3.7, e3nn_codegen="fx", block_backend="recipe")
    layers[1]["params"].update(trainable=True, polynomial_p=8)
    layers[3]["params"] = dict(num_scalar_features=8, num_tensor_features=4, parity=False)
    layers[-3]["params"].update(order="scale_then_shift", shifts={"Ea": {"values": -1., "learnable": False}},
                                scales={"Ea": {"values": 1.3, "learnable": False}})
    if repulsion:
        layers.insert(-2, {"name": "StandardZBLRepulsionEnergy",
                           "params": {"flavor": "lammps_metal", "envelope_p": 8}})
    model = build("allegro", layers, params).float().train()
    model.pre_sequence[2].double()
    model.post_sequence[2].double()
    dtype = torch.float64 if wide_inputs else torch.float32
    if wide_inputs:
        model.precision_input_dtype = dtype
    else:
        CoreRegion(("radial",), radial=True).install(model)
    compile_layers(model)
    # Two images of atom 0, a shared neighbor, an isolate and an oversized center.
    i, j = torch.tensor([[0, 1, 2, 0, 1, 2, 0, 0], [1, 0, 1, 2, 2, 0, 0, 0]])
    offsets = torch.zeros(len(i), 3, dtype=dtype)
    offsets[-2:, 2] = torch.tensor([4.5, -4.5], dtype=dtype)
    pos = torch.tensor([[0., 0., 0.], [1.8, .1, .2], [1., 1.8, .3], [6., 5., 4.]], dtype=dtype)
    data = dict(Ra=pos, Za=torch.tensor([1, 8, 6, 1]), idx_i=i, idx_j=j, offsets=offsets,
                batch_seg=torch.tensor([0, 0, 0, 1]), N=[3, 1])
    # Discover the reduction fields first in tiled execution, then reuse them.
    cold = _step(model, data, 3)
    full = _step(model, data)
    assert full[0][-1] == -1 and not full[2][-1].any()
    assert full[-1]["pre_sequence.2.bessel_weights"] is not None
    for result in (cold, _step(model, data, 4)):
        torch.testing.assert_close(result, full, rtol=5e-5, atol=3e-5)
    empty = dict(data, idx_i=i[:0], idx_j=j[:0], offsets=offsets[:0])
    full = _step(model, empty)
    assert not full[2].any() and all(g is None for g in full[-1].values())
    torch.testing.assert_close(_step(model, empty, 1), full, rtol=0, atol=0)


def test_local_loss_backward_inside_inference_mode():
    torch.manual_seed(81)
    model = compile_layers(network("first").double().train())
    fields = batch("cpu", torch.double)
    x = fields["Ra"].detach().requires_grad_()
    out = local_energy_forces(model, dict(fields, Ra=x), tile_edges=3)
    loss = out["E"].square().sum() + out["Fa"].square().sum()
    targets = (x, *model.parameters())
    expected = torch.autograd.grad(loss, targets, retain_graph=True, allow_unused=True)
    assert expected[0].abs().max() > 0
    with torch.inference_mode():
        actual = torch.autograd.grad(loss, targets, allow_unused=True)
    torch.testing.assert_close(actual, expected)


def test_empty_edge_reduction_has_only_the_coordinate_zero_path():
    from enerzyme.models.mp.recipe.sparse_symmetry import layer_contract

    layer = L.EdgeEnergyReduceLayer()
    z = torch.tensor([6, 8])
    empty = torch.empty(0, requires_grad=True)
    idx = z[:0]
    fields = dict(Za=z, Eij=empty, idx_i_sr=idx)
    assert not layer(fields)["Ea"].requires_grad
    x = torch.randn(2, 3, requires_grad=True)
    assert not layer(dict(fields, Ra=x.detach()))["Ea"].requires_grad
    frozen = layer(dict(fields, Eij=empty.detach(), Ra=x))["Ea"]
    assert not torch.autograd.grad(frozen.sum(), x)[0].any()
    energy = layer(dict(fields, Ra=x))["Ea"]
    dx, de = torch.autograd.grad(energy.sum(), (x, empty), allow_unused=True)
    assert not dx.any() and de is None
    layer.reset_field_name(Ra="positions")
    assert not layer_contract(layer)


def test_rejects_changed_radial_path_or_crossing_projection():
    model = network("bound").train()
    CoreRegion(("radial",), radial=True).install(model)
    compile_layers(model)
    require_center_local(model)
    for name, value in (("_precision_steps", (0, 1)), ("_precision_after_geometry", torch.tensor(0.)),
                        ("_precision_joined", True)):
        setattr(model, name, value)
        with pytest.raises(ValueError, match="mixed precision"):
            require_center_local(model)
        delattr(model, name)
    with model.pre_sequence[2].register_forward_hook(lambda *_: None), pytest.raises(ValueError, match="mixed precision"):
        require_center_local(model)
    model.layer_plan = replace(model.layer_plan, boundary_projection=True)
    with pytest.raises(ValueError, match="Projection crosses a precision boundary"):
        require_center_local(model)


def test_rejects_unchecked_or_stale_energy_terms():
    model = network("bound").train()
    reduce = model.post_sequence[-2]
    model.post_sequence.insert(-2, L.StandardZBLRepulsionEnergyLayer())
    require_center_local(model)
    # A reduction warmed without the prior would silently ignore the new term.
    reduce(dict(Ea=torch.ones(1), N=[1], Za=torch.tensor([1]), batch_seg=torch.tensor([0])))
    with pytest.raises(ValueError, match="postprocessing"):
        require_center_local(model)
    model.post_sequence[-2] = L.EnergyReduceLayer()
    model.post_sequence[-3] = L.ZBLRepulsionEnergyLayer(cutoff_sr=5., cutoff_fn="smooth")
    with pytest.raises(ValueError, match="postprocessing"):
        require_center_local(model)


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
    assert "local_energy_forces" not in _summary(one)
    frame = dict(Za=[1, 1], Ra=[[0., 0., 0.], [.8, 0., 0.]])
    training = assess(FIRST, init_seed=5, dataset=frame, mode="train")
    assert "local_energy_forces" in _summary(training)
    two = assess(network("two_hop"), dataset=frame)
    assert "aggregated sender" not in _summary(two)
    assert not two["local_energy_tiles"]["eligible"]
    assert "aggregated sender" in two["local_energy_tiles"]["reason"]
    assert "local_energy_tiles" not in two["review"]


def test_assess_reuses_only_the_complete_source_proof(monkeypatch):
    from enerzyme import assess
    from enerzyme.models.mp.recipe import locality

    def unexpected(*args, **kwargs):
        pytest.fail("Repeated a completed source or lowering check")

    with monkeypatch.context() as patch:
        patch.setattr(locality, "analyze_model", unexpected)
        patch.setattr(locality, "analyze_rewrites", unexpected)
        assert assess(FIRST)["local_energy_tiles"]["eligible"]
    # A request that omits inversion has not checked the full contract.
    with monkeypatch.context() as patch:
        def unverified(*args, **kwargs):
            raise ValueError("missing source check")

        patch.setattr(locality, "analyze_model", unverified)
        partial = assess(FIRST, symmetry="SE(3)")
        assert partial["local_energy_tiles"] == dict(eligible=False, reason="missing source check")
        with pytest.raises(ValueError, match="missing source check"):
            require_center_local(network("first").eval())
    # An invalid lowering still blocks the recommendation.
    model = network("first").eval()
    model.blocks[0].register_forward_hook(lambda *_: None)
    assert not assess(model)["local_energy_tiles"]["eligible"]
