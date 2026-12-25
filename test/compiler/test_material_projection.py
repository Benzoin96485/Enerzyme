"""Grouped bond-basis projections in native M3GNet and MatterSim blocks."""

from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from enerzyme.models.ff import build_model
from enerzyme.models.mp import fusion
from enerzyme.models.presets import default_params


@pytest.fixture(params=("m3gnet", "mattersim"))
def model(request):
    name = request.param
    params, layers = default_params(name)
    params.update(dim_embedding=8, num_rbf=2, max_l=2)
    for layer in layers:
        # Equal input widths must not merge the two different radial bases.
        if layer["name"] == "GaussianRBF":
            layer["params"]["num_rbf"] = 4
        if layer["name"] == "Core":
            layer["params"]["dim_edge_embedding"] = 7
            if name == "mattersim":
                layer["params"]["graphormer_num_basis"] = 4
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(235)
        return build_model(name, layers, params, verbose=0).double()


def _train(model, n=4):
    model.zero_grad(set_to_none=True)
    i, j = torch.where(~torch.eye(n, dtype=torch.bool))
    pos = torch.tensor([[0, 0, 0], [1.3, 0, 0], [0, 1.1, 0], [0.4, 0.2, 1]], dtype=torch.double)
    z = torch.tensor([1, 6, 8, 7])[:n]
    out = model(dict(Ra=pos[:n].requires_grad_(), Za=z, idx_i=i, idx_j=j, N=[n], batch_seg=torch.zeros_like(z)))
    (out["E"].square().mean() + out["Fa"].square().mean()).backward()
    return out["E"], out["Fa"], {k: p.grad for k, p in model.named_parameters()}


def test_material_projection_plan(model):
    assert getattr(model, "layer_plan", None) is None
    checkpoint = model.state_dict()
    expected = _train(model)
    fusion.compile_layers(model)
    paths = tuple(f"blocks.{i}.{role}_weight" for i in range(3) for role in ("edge", "node"))
    extra = tuple(f"blocks.{i}.distance_bias" for i in range(3, len(model.blocks)))
    expected_groups = (paths, extra) if extra else (paths,)
    assert model.layer_plan.projections == expected_groups
    assert model.layer_plan.projection_fields == (("rbf", "graphormer_rbf") if extra else ("rbf",))
    model.load_state_dict(checkpoint, strict=True)
    with (
        patch.object(fusion, "project_radial_group", wraps=fusion.project_radial_group) as group,
        patch.object(F, "linear", wraps=F.linear) as linear,
    ):
        actual = _train(model)
    assert group.call_count == len(expected_groups)
    individual = {id(call.args[1]) for call in linear.call_args_list}
    for call, paths in zip(group.call_args_list, expected_groups, strict=True):
        weights = [id(model.get_submodule(p).weight) for p in paths]
        assert [id(w) for w in call.args[1]] == weights
        assert individual.isdisjoint(weights)
    if extra:
        first, second = [call.args[0] for call in group.call_args_list]
        assert first.shape == second.shape and first is not second
        assert fusion.explain_layers(model)["layers"][extra[0]]["basis"] == "graphormer_rbf"
    torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-9)


def test_material_late_hook(model):
    fusion.compile_layers(model)
    calls = []

    def shift(module, args, output):
        calls.append(module)
        return output + 0.25

    with model.blocks[1].node_weight.register_forward_hook(shift):
        actual = _train(model)
        expected = _train(fusion.compile_layers(model, enabled=False))
    assert calls == [model.blocks[1].node_weight] * 2
    torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-9)


def test_material_no_bonds(model):
    expected = _train(model, n=1)
    actual = _train(fusion.compile_layers(model), n=1)
    for paths in model.layer_plan.projections:
        for path in paths:
            assert actual[2][path + ".weight"] is None
    torch.testing.assert_close(actual, expected)


def test_material_compiled(model):
    expected = _train(model)
    fusion.compile_layers(model)
    # Ordinary compilation prepares the integer triplet tables outside the trace.
    e, f, grads = _train(torch.compile(model, backend="eager"))
    grads = {k.removeprefix("_orig_mod."): g for k, g in grads.items()}
    torch.testing.assert_close((e, f, grads), expected)
