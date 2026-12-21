"""Periodic stress is the joint derivative of positions, lattice and Cartesian images."""

import json

import pytest
import torch

from enerzyme.models import layers as L
from enerzyme.models.mp.recipe import analyze_symmetry, require_symmetry
from example.compiler.verify_periodic import deform, evaluate, finite_difference, model_with_ewald, periodic_batch


@pytest.fixture()
def models():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(105)
        ref, fused = model_with_ewald(False), model_with_ewald(True)
    fused.load_state_dict(ref.state_dict(), strict=True)
    return ref, fused


def _step(model, data):
    energy, force, stress = evaluate(model, data)
    loss = energy.sum() + force.square().sum() + stress.square().sum()
    params = {k: v for k, v in model.named_parameters() if v.requires_grad}
    grad = torch.autograd.grad(loss, tuple(params.values()), allow_unused=True)
    return energy.detach(), force.detach(), stress.detach(), dict(zip(params, grad, strict=True))


def test_ewald_and_all_stress_components(models):
    data = periodic_batch()
    assert (data["idx_i"] == data["idx_j"]).any() and data["Q"].item() != 0
    results = []
    for fused, model in enumerate(models):
        assert "stress" not in analyze_symmetry(model)["outputs"]
        report = analyze_symmetry(model, stress=True)
        assert json.loads(json.dumps(report)) == report
        require_symmetry(report, "E(3)", "permutation", output="stress")
        layer = next(layer for layer in report["layers"] if "reciprocal_modes" in layer)
        assert layer["reciprocal_modes"] == ("conjugate_pairs" if fused else "full")
        assert report["values"][layer["outputs"]["E_ele_a"]]["rule"] == "ewald"
        assert report["representations"]["stress"]["rotation"] == "conjugation"
        assert report["outputs"]["stress"]["derived"]
        ad = report["derivatives"]
        assert ad["gradient_consistency"] == ad["stress"]["gradient_consistency"] == "certified"
        assert ad["stress"]["leaves"] == ["input.Ra", "input.cell", "input.offsets"]
        assert {ad["stress"]["activity"][key] for key in ad["stress"]["leaves"]} == {"tracked"}
        assert ad["coordinate_activity"]["input.cell"] == "fixed"
        assert layer["outputs"]["E_ele_a"] in ad["continuity"]["sites"]
        values = _step(model, data)
        stress = values[2]
        torch.testing.assert_close(stress, stress.T, rtol=1e-10, atol=1e-12)
        torch.testing.assert_close(stress, finite_difference(model, data), rtol=1e-7, atol=1e-9)
        results.append(values)
        model.eval()
        require_symmetry(analyze_symmetry(model, stress=True), "E(3)", output="stress")
        torch.testing.assert_close(evaluate(model, data)[2], stress, rtol=1e-10, atol=1e-12)
    torch.testing.assert_close(*results, rtol=1e-10, atol=1e-11)


def test_triclinic_images_orthogonal_action_and_stress_loss(models):
    model, data = models[1], periodic_batch()
    e, f, s, g = _step(model, data)
    shift = torch.zeros_like(data["Ra"])
    shift[2] = data["cell"][1]
    translated = dict(data, Ra=data["Ra"] + shift,
                      offsets=data["offsets"] + shift[data["idx_i"]] - shift[data["idx_j"]])
    torch.testing.assert_close(_step(model, translated), (e, f, s, g), atol=1e-10, rtol=1e-9)
    for sign in (1, -1):
        rot = sign * s.new_tensor([[2, -1, 2], [2, 2, -1], [-1, 2, 2]]) / 3
        moved = deform(data, rot)
        perm = torch.tensor([2, 0, 3, 1])
        moved.update(Ra=moved["Ra"][perm] + s.new_tensor([.31, -.56, .17]), Za=data["Za"][perm],
                     offsets=moved["offsets"].flip(0))
        for key in ("idx_i", "idx_j"):
            moved[key] = perm.argsort()[data[key]].flip(0)
        torch.testing.assert_close(_step(model, moved), (e, f[perm] @ rot, rot.T @ s @ rot, g),
                                   atol=1e-10, rtol=1e-9)


def test_stress_rejects_missing_derivative_or_lattice(models):
    model = models[0]
    with pytest.raises(ValueError, match="built model"):
        analyze_symmetry(model.recipe_spec, stress=True)
    ewald = next(layer for layer in model.post_sequence if type(layer) is L.EwaldElectrostaticEnergyLayer)
    ewald._name_mapping["cell"] = "offsets"
    with pytest.raises(ValueError, match="lattice"):
        require_symmetry(analyze_symmetry(model, stress=True), "E(3)")
    ewald._name_mapping["cell"] = "cell"
    ewald._reciprocal_graph = lambda *args: None
    with pytest.raises(ValueError, match="No verified layer contract"):
        require_symmetry(analyze_symmetry(model, stress=True), "E(3)", output="stress")
    del ewald._reciprocal_graph
    del model.post_sequence[-1]
    with pytest.raises(ValueError, match="force layer"):
        require_symmetry(analyze_symmetry(model, stress=True), "E(3)")
