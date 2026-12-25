"""Check radial projection eligibility for spherical and channelwise convolutions."""

from functools import partial
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from enerzyme.models.ff import build_model
from enerzyme.models.mp import fusion
from enerzyme.models.mp.nn.md_kernels import md_inference_kernels
from enerzyme.models.presets import default_params


_PREFIXES = {
    "escn": "module.message_block.edge_block.fc1_dist",
    "equflashv2": "interaction.conv.radial",
}


def _model(name, **options):
    params, layers = default_params(name)
    core = next(layer for layer in layers if layer["name"] == "Core")
    core["params"].update(options)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(163)
        return build_model(name, layers, params, verbose=0).double()


def _evaluate(model, n=4):
    model.zero_grad(set_to_none=True)
    p = next(model.parameters())
    pos = p.new_tensor([[0, 0, 0], [1.1, 0.2, 0.3], [0.3, 1.3, 0.1], [0.4, 0.3, 1.2]])[:n]
    z = torch.tensor([1, 6, 8, 7], device=p.device)[:n]
    i, j = torch.where(~torch.eye(n, dtype=torch.bool, device=p.device))
    out = model(dict(Ra=pos.requires_grad_(), Za=z, idx_i=i, idx_j=j, batch_seg=torch.zeros_like(z), N=[n]))
    if model.training:
        (out["E"].square().mean() + out["Fa"].square().mean()).backward()
    return (
        out["E"].detach(),
        out["Fa"].detach(),
        {k.removeprefix("_orig_mod."): p.grad for k, p in model.named_parameters()},
    )


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"))],
)
@pytest.mark.parametrize(
    "name,options",
    [
        ("escn", {}),
        ("escn", dict(mmax=1)),
        ("equflashv2", {}),
        (
            "equflashv2",
            dict(interaction_type="nequip", sc_type="linear", radial_hidden=[], train_denominator=True),
        ),
    ],
)
def test_projection_planning_preserves_force_training(name, options, device):
    model = _model(name, **options).to(device)
    checkpoint = model.state_dict()
    reference, isolated = _evaluate(model), _evaluate(model, 1)
    fusion.compile_layers(model)
    model.load_state_dict(checkpoint, strict=True)
    if name == "equflashv2":
        # The e3nn radial net includes its own normalization, so a plain
        # nn.Linear group cannot replace the first layer.
        assert not model.layer_plan.projections
        with patch.object(fusion, "project_radial_group", wraps=fusion.project_radial_group) as grouped:
            torch.testing.assert_close(_evaluate(model), reference, rtol=1e-9, atol=1e-9)
            torch.testing.assert_close(_evaluate(model, 1), isolated, rtol=1e-9, atol=1e-9)
        grouped.assert_not_called()
        return
    paths = tuple(f"blocks.{i}.{_PREFIXES[name]}" for i in range(2))
    assert model.layer_plan.projections == (paths,)
    layers = [model.get_submodule(path) for path in paths]
    with (
        patch.object(fusion, "project_radial_group", wraps=fusion.project_radial_group) as grouped,
        patch.object(F, "linear", wraps=F.linear) as linear,
    ):
        actual = _evaluate(model)
    grouped.assert_called_once()
    assert [id(w) for w in grouped.call_args.args[1]] == [id(m.weight) for m in layers]
    assert [id(b) for b in grouped.call_args.kwargs["biases"]] == [id(m.bias) for m in layers]
    called = {id(call.args[1]) for call in linear.call_args_list if len(call.args) > 1}
    assert all(id(m.weight) not in called and m.weight.grad.norm() > 0 for m in layers)
    torch.testing.assert_close(actual, reference, rtol=1e-9, atol=1e-9)
    torch.testing.assert_close(_evaluate(model, 1), isolated, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize(
    "name,path,position,nargs",
    [
        ("escn", "module.message_block.edge_block", 0, 3),
        ("escn", _PREFIXES["escn"], 0, 1),
        ("equflashv2", "interaction.conv", 3, 5),
        ("equflashv2", _PREFIXES["equflashv2"], 0, 1),
    ],
)
def test_hooks_keep_original_arguments_after_planning(name, path, position, nargs):
    model = fusion.compile_layers(_model(name))
    layer = model.blocks[0].get_submodule(path)

    def shift(module, args, kwargs):
        assert len(args) == nargs and not kwargs
        values = list(args)
        values[position] = values[position] + 0.25
        return tuple(values), kwargs

    with layer.register_forward_pre_hook(shift, with_kwargs=True):
        with patch.object(fusion, "project_radial_group", wraps=fusion.project_radial_group) as grouped:
            actual = _evaluate(model)
        grouped.assert_not_called()
        expected = _evaluate(fusion.compile_layers(model, enabled=False))
    torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-9)


def test_projected_rows_follow_receiver_tiles_and_respect_edge_budget():
    from enerzyme.models.escn import interaction
    from enerzyme.models.mp.message import receiver_tiles

    model = _model("escn").eval().requires_grad_(False)
    expected = _evaluate(model)
    fusion.compile_layers(model)
    # Exercise the CUDA tiling path on a tiny CPU graph with interleaved receivers.
    with (
        patch.object(interaction, "use_receiver_tiles", return_value=True),
        patch.object(receiver_tiles, "receiver_tiles", partial(receiver_tiles.receiver_tiles, edge_limit=3)),
        patch.object(fusion, "project_radial_group", wraps=fusion.project_radial_group) as grouped,
    ):
        with md_inference_kernels(edge_limit=3):
            limited = _evaluate(model)
        grouped.assert_not_called()
        full = _evaluate(model)
        grouped.assert_called_once()
    for actual in (limited, full):
        torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("name", _PREFIXES)
def test_compiled_fallback(name):
    model = _model(name)
    reference = _evaluate(model)
    fusion.compile_layers(model)
    actual = _evaluate(torch.compile(model, backend="eager"))
    torch.testing.assert_close(actual, reference, rtol=1e-9, atol=1e-9)
