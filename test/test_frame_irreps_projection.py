"""Shared radial basis reads in local frames and tensor products."""

from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from enerzyme.models.ff import build_model
from enerzyme.models.mp import fusion
from enerzyme.models.mp.fusion_cost import FORMAT, FusionPolicy, trace_fusions
from enerzyme.models.presets import default_params


_NAMES = ("leftnet", "alphanet", "nequip")


def _model(name, depth=1):
    params, layers = default_params(name)
    params.update(dim_embedding=16, num_rbf=6)
    core = next(layer for layer in layers if layer["name"] == "Core")["params"]
    if name == "alphanet":
        core.update(head=4, hidden_channels_chi=8, main_chi1=4, mp_chi1=4, chi2=2)
    elif name == "nequip":
        core.update(num_features=6, radial_mlp_width=12, radial_mlp_depth=depth)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(312)
        return build_model(name, layers, params, verbose=0).double()


def _train(model, n=4):
    model.zero_grad(set_to_none=True)
    device = next(model.parameters()).device
    i, j = torch.where(~torch.eye(n, dtype=torch.bool))
    pos = torch.tensor(
        [[0, 0, 0], [1.1, 0, 0], [0.2, 1.3, 0], [0.4, 0.2, 1]], dtype=next(model.parameters()).dtype
    )
    z = torch.tensor([1, 6, 8, 7])[:n]
    with torch.random.fork_rng(devices=[device.index] if device.type == "cuda" else []):
        torch.manual_seed(311)  # Keep AlphaNet's training dropout identical.
        order = torch.randperm(len(i))
        batch = dict(Ra=pos[:n], Za=z, idx_i=i[order], idx_j=j[order], batch_seg=torch.zeros_like(z))
        batch = {key: value.to(device) for key, value in batch.items()}
        batch["Ra"].requires_grad_()
        out = model({**batch, "N": [n]})
        (out["E"].square().mean() + out["Fa"].square().mean()).backward()
    return out["E"], out["Fa"], {k.removeprefix("_orig_mod."): p.grad for k, p in model.named_parameters()}


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"))],
)
@pytest.mark.parametrize("name,depth", [(name, 1) for name in _NAMES] + [("nequip", 0), ("nequip", 2)])
def test_projected_prefix_runs_once(name, depth, device):
    model = _model(name, depth).to(device)
    checkpoint = model.state_dict()
    expected = _train(model)
    empty = _train(model, 1)
    fusion.compile_layers(model)
    model.load_state_dict(checkpoint, strict=True)
    if name == "nequip":
        paths = [f"blocks.{i}.module.interaction.radial_mlp.net.0" for i in range(4)]
    else:
        paths = ["embed.radial.net.0"]
        paths += [f"blocks.{i}.message.embed.rbf_proj" for i in range(4 if name == "leftnet" else 3)]
    assert model.layer_plan.projections == (tuple(paths),)
    weights = [model.get_submodule(k).weight for k in paths]
    with (
        patch.object(fusion, "project_radial_group", wraps=fusion.project_radial_group) as grouped,
        patch.object(F, "linear", wraps=F.linear) as linear,
    ):
        actual = _train(model)
    grouped.assert_called_once()
    assert [id(w) for w in grouped.call_args.args[1]] == [id(w) for w in weights]
    called = {id(call.args[1]) for call in linear.call_args_list if len(call.args) > 1}
    assert all(id(w) not in called and w.grad.norm() > 0 for w in weights)
    torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-9)
    torch.testing.assert_close(_train(model, 1), empty, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("name", _NAMES)
def test_fp32_phase_projections_require_calibration(name):
    model = fusion.compile_layers(_model(name)).float()
    with patch.object(fusion, "project_radial_group", wraps=fusion.project_radial_group) as grouped:
        actual = _train(model)
    if name == "alphanet":
        grouped.assert_not_called()
        assert fusion.explain_layers(model)["projection_requires_calibration"] == ("float32",)
        torch.testing.assert_close(actual, _train(fusion.compile_layers(model, enabled=False)), rtol=0, atol=0)
        # A verified policy for this exact workload can still select the group.
        with trace_fusions() as events:
            _train(fusion.compile_layers(model, policy=FusionPolicy()))
        event = next(e for e in events if e["workload"]["rule"] == "radial_projection")
        row = dict(event, verified=True, plain_ms=[2.0] * 3, candidate_ms=[1.0] * 3, first_ms=1.0)
        policy = FusionPolicy(dict(format=FORMAT, records=[row]))
        with patch.object(fusion, "project_radial_group", wraps=fusion.project_radial_group) as calibrated:
            _train(fusion.compile_layers(model, policy=policy))
        calibrated.assert_called_once()
    else:
        grouped.assert_called_once()


@pytest.mark.parametrize("name", _NAMES)
def test_late_hooks_keep_original_basis_and_call_signatures(name):
    model = fusion.compile_layers(_model(name))
    (paths,) = model.layer_plan.projections
    if name == "nequip":
        owner = model.blocks[0].module.interaction
        basis_index, nargs = 5, 6
    else:
        owner = model.blocks[0].message.embed
        basis_index, nargs = 1, 3
    projection = model.get_submodule(paths[-1])
    calls = []

    def shift_input(module, args):
        calls.append(module)
        assert len(args) == nargs
        values = list(args)
        values[basis_index] = args[basis_index] + 0.1
        return tuple(values)

    def shift_output(module, args, output):
        calls.append(module)
        return output + 0.2

    with owner.register_forward_pre_hook(shift_input), projection.register_forward_hook(shift_output):
        with patch.object(fusion, "project_radial_group", wraps=fusion.project_radial_group) as grouped:
            actual = _train(model)
        assert len(grouped.call_args.args[1]) == len(paths) - 2
        expected = _train(fusion.compile_layers(model, enabled=False))
    assert calls == [owner, projection] * 2
    torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-9)


def test_filter_tail_keeps_a_private_input_for_hooks_and_in_place_activations():
    embed = _model("leftnet").embed
    first, activation, _ = embed.radial.net
    assert embed.radial_projection() is first
    with activation.register_forward_pre_hook(lambda *_: None):
        assert embed.radial_projection() is None
    activation.inplace = True
    assert embed.radial_projection() is None


@pytest.mark.parametrize("name", _NAMES)
def test_compiled_native_fallback(name):
    model = _model(name)
    expected = _train(model)
    fusion.compile_layers(model)
    actual = _train(torch.compile(model, backend="eager"))
    torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-9)
