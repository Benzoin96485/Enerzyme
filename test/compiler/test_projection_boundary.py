"""Read the same live basis across input layers, seeds and message blocks."""

from copy import deepcopy
from unittest.mock import patch

import pytest
import torch

from enerzyme.models.mp import fusion
from enerzyme.models.mp.fusion import compile_layers, explain_layers
from enerzyme.models.mp.fusion_cost import FusionPolicy, trace_fusions
from enerzyme.diagnostics.audit.forces import _activate_zero_matrices, step
from enerzyme.diagnostics.harness import build, make_batch, random_molecules


def _model(name):
    if name == "xpainn":
        pytest.importorskip("xequinet.nn.xpainn")
    torch.manual_seed(142)
    model = build(name)
    _activate_zero_matrices(model, .04)
    return model.double()


@pytest.mark.parametrize("name,count", [("geodite", 3), ("xpainn", 3), ("dpa4", 2)])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_grouped_projection_and_hook_fallback(name, count, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    model = _model(name).to(device)
    batch = make_batch(random_molecules(107, [5, 4, 1], density=.12))
    batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
    (paths,) = explain_layers(model)["projections"]
    assert len(paths) == count
    if name == "dpa4":
        assert paths[0].startswith("pre_sequence.") and paths[1].startswith("embed.")
    weights = list(model.state_dict())
    expected = step(model, compile_layers(model, enabled=False), batch, torch.double)
    compile_layers(model)
    assert list(model.state_dict()) == weights
    assert fusion.plan_layers(deepcopy(model)) == model.layer_plan
    with patch.object(fusion, "project_radial_group", wraps=fusion.project_radial_group) as packed:
        actual = step(model, model, batch, torch.double)
        packed.assert_called_once()
    torch.testing.assert_close(actual, expected, atol=1.e-8, rtol=1.e-8)
    for path in paths:
        assert actual[path + ".weight"].abs().max() > 0
    calls = []
    with model.get_submodule(paths[0]).register_forward_hook(lambda *args: calls.append(True)):
        result = step(model, model, batch, torch.double)
    assert calls == [True]
    torch.testing.assert_close(result, expected, atol=1.e-8, rtol=1.e-8)
    compile_layers(model.float(), policy=FusionPolicy())
    with trace_fusions() as events:
        step(model, model, batch, torch.float32, "inference")
    assert any(e["workload"]["rule"] == "radial_projection" for e in events)


def test_pre_core_pair_requires_the_same_field_and_unobserved_containers():
    model = compile_layers(_model("dpa4"))
    projection = model.pre_sequence[-1]
    assert model.layer_plan.boundary_projection
    projection.reset_field_name(rbf="other")
    assert not fusion.plan_layers(model).projections
    projection.reset_field_name(rbf="rbf")
    batch = make_batch(random_molecules(107, [4]))
    with projection.register_forward_hook(lambda *_: None):
        assert not fusion.plan_layers(model).projections
        with patch.object(fusion, "project_radial_group") as packed:
            step(model, model, batch, torch.double)
            packed.assert_not_called()
    with model.embed.env_embed.rbf_proj.register_forward_pre_hook(lambda *_: None):
        assert not fusion.plan_layers(model).projections
    with patch.object(fusion, "project_radial_group", wraps=fusion.project_radial_group) as packed:
        step(model.float(), model, batch, torch.float32)
        packed.assert_not_called()


@pytest.mark.parametrize("name", ["dpa4", "geodite", "xpainn"])
def test_projection_limits_and_empty_neighborhood(name):
    from enerzyme.models.mp.nn.radial_projection import _Project

    model = compile_layers(_model(name))
    paths, = model.layer_plan.projections
    modules = [model.get_submodule(path) for path in paths]
    basis = modules[0].weight.new_ones(8, modules[0].in_features)
    with patch.object(_Project, "apply", side_effect=AssertionError("unsafe grouped projection")):
        with torch.autocast("cpu"):
            assert model.layer_plan._project(model, "rbf", basis, 4, modules) is None
        with torch.autograd.forward_ad.dual_level():
            assert model.layer_plan._project(model, "rbf", basis, 4, modules) is None
        assert fusion.project_radial_group(basis, [m.weight for m in modules], max_output_bytes=1) is None
        batch = make_batch(random_molecules(107, [1, 1]))
        actual = step(model, model, batch, torch.double)
        expected = step(model, compile_layers(model, enabled=False), batch, torch.double)
        torch.testing.assert_close(actual, expected)


def test_dpa4_double_inductor_with_live_attention():
    """A zero post-mix would hide the FP32 envelope normalization entirely."""
    from enerzyme.diagnostics.audit.forces import check

    torch.compiler.reset()
    result = check("dpa4", torch.double, 1.e-8, 1.e-8, torch.device("cpu"),
                   mode="inference", match_rng=True, activate_zero_matrices=.04)
    assert not result["outside_tolerance"], result["errors"]
    assert "repeated_energy_coordinate_gradient" in result["errors"]
    assert any("linear" in graph["learned_operators"] for graph in result["graphs"])
