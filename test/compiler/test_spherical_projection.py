"""Shared radial projections in the invariant and spherical So3krates filters."""

from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from enerzyme.models.ff import build_model
from enerzyme.models.mp import fusion
from enerzyme.models.mp.fusion_cost import FusionPolicy, trace_fusions
from enerzyme.models.mp.nn.md_kernels import md_inference_kernels
from enerzyme.models.presets import default_params
from enerzyme.models.so3krates import interaction


def _model(preset="so3krates", backend="native"):
    params, layers = default_params(preset)
    params["block_backend"] = backend
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(792)
        model = build_model(preset, layers, params, verbose=0).double()
        # The default LeCun initialization zeroes every bias.
        with torch.no_grad():
            for block in model.blocks:
                for layer in block.radial_projections():
                    layer.bias.normal_(0, 0.1)
    return model


def _forward(model, n=4):
    i, j = torch.where(~torch.eye(n, dtype=torch.bool))
    pos = torch.tensor([[0, 0, 0], [1.3, 0, 0], [0, 1.1, 0], [0.4, 0.2, 1]], dtype=torch.double)
    z = torch.tensor([1, 6, 8, 7])[:n]
    return model(dict(Ra=pos[:n].requires_grad_(), Za=z, idx_i=i, idx_j=j, N=[n],
                      batch_seg=torch.zeros_like(z), Q=pos.new_zeros(1), S=pos.new_ones(1)))


def _train(model, n=4):
    model.zero_grad(set_to_none=True)
    out = _forward(model, n)
    (out["E"].square().mean() + out["Fa"].square().mean()).backward()
    return out["E"], out["Fa"], {k: p.grad for k, p in model.named_parameters()}


@pytest.mark.parametrize("preset", ("so3krates", "so3lr", "efa", "so3lr_efa"))
@pytest.mark.parametrize("backend", ("native", "recipe"))
def test_spherical_projection_plan(preset, backend):
    model = _model(preset, backend)
    assert getattr(model, "layer_plan", None) is None
    checkpoint = model.state_dict()
    reference = _train(model)
    isolated = _train(model, 1)
    fusion.compile_layers(model)
    model.load_state_dict(checkpoint, strict=True)
    paths = tuple(f"blocks.{i}.filter_net_{kind}.mlp_rbf.0" for i in range(3) for kind in ("inv", "ev"))
    assert model.layer_plan.projections == (paths,)
    layers = [model.get_submodule(path) for path in paths]
    with (
        patch.object(fusion, "project_radial_group", wraps=fusion.project_radial_group) as grouped,
        patch.object(F, "linear", wraps=F.linear) as linear,
    ):
        actual = _train(model)
    grouped.assert_called_once()
    assert [id(w) for w in grouped.call_args.args[1]] == [id(m.weight) for m in layers]
    assert [id(b) for b in grouped.call_args.kwargs["biases"]] == [id(m.bias) for m in layers]
    called = {id(call.args[1]) for call in linear.call_args_list if len(call.args) > 1}
    assert all(id(m.weight) not in called for m in layers)
    torch.testing.assert_close(actual, reference, rtol=1e-9, atol=1e-9)
    torch.testing.assert_close(_train(model, 1), isolated, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("path", (
    "blocks.0.filter_net_inv.mlp_rbf.0",
    "blocks.1.filter_net_ev.mlp_rbf",
    "blocks.2.filter_net_inv",
))
@pytest.mark.parametrize("backend", ("native", "recipe"))
def test_spherical_projection_late_hook(path, backend):
    model = fusion.compile_layers(_model(backend=backend))
    calls = []

    def shift(layer, args, output):
        calls.append(layer)
        return output + 0.25

    layer = model.get_submodule(path)
    with layer.register_forward_hook(shift):
        actual = _train(model)
        reference = _train(fusion.compile_layers(model, enabled=False))
    assert calls == [layer, layer]
    torch.testing.assert_close(actual, reference, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("backend", ("native", "recipe"))
def test_spherical_projection_md_tiles(backend):
    model = _model(backend=backend).eval().requires_grad_(False)
    reference = _forward(model)
    fusion.compile_layers(model)
    with (
        patch.object(interaction, "receiver_tiles", wraps=interaction.receiver_tiles) as tiles,
        patch.object(fusion, "project_radial_group", wraps=fusion.project_radial_group) as grouped,
    ):
        with md_inference_kernels(edge_limit=3):
            tiled = _forward(model)
        grouped.assert_not_called()
        assert tiles.call_count == len(model.blocks)
        with md_inference_kernels(edge_limit=12):
            full = _forward(model)
        grouped.assert_called_once()
        assert tiles.call_count == len(model.blocks)
    for field in ("E", "Fa"):
        torch.testing.assert_close(tiled[field], reference[field], atol=1e-9, rtol=1e-9)
        torch.testing.assert_close(full[field], reference[field], atol=1e-9, rtol=1e-9)


def test_spherical_projection_policy_and_compilation():
    model = _model()
    reference = _train(model)
    fusion.compile_layers(model, policy=FusionPolicy())
    with trace_fusions() as events:
        torch.testing.assert_close(_train(model), reference)
    (event,) = [row for row in events if row["workload"]["rule"] == "radial_projection"]
    assert event["reason"] == "no measurements"
    assert event["workload"]["widths"] == [132] * 6
    fusion.compile_layers(model)
    e, f, grads = _train(torch.compile(model, backend="eager"))
    grads = {k.removeprefix("_orig_mod."): g for k, g in grads.items()}
    torch.testing.assert_close((e, f, grads), reference)
