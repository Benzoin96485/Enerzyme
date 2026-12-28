"""A force state and an irreps transformer can share the same radial projection plan."""

from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from enerzyme.models.ff import build_model
from enerzyme.models.mp import fusion
from enerzyme.models.presets import default_params


def _model(variant, shared=False):
    name = "newtonnet" if variant in ("paper", "repo") else "equiformer"
    params, layers = default_params(name)
    params.update(dim_embedding=16, num_rbf=6)
    core = next(layer for layer in layers if layer["name"] == "Core")["params"]
    if name == "newtonnet":
        core.update(variant=variant, layer_norm=variant == "repo", shared_interactions=shared)
        paths = [f"blocks.{i}.module.phi_rbf" for i in range(3)]
    else:
        direct = variant == "linear"
        irreps = "8x0e+4x1e+2x2e"
        params.update(irreps_node_embedding=irreps)
        embed = next(layer for layer in layers if layer["name"] == "EquiformerNodeEmbedding")
        embed["params"]["irreps_node_embedding"] = irreps
        core.update(
            irreps_node_embedding=irreps,
            irreps_mlp_mid=irreps,
            irreps_feature="16x0e",
            irreps_head="4x0e+2x1o+1x2e",
            fc_neurons=[] if direct else [12, 12],
            nonlinear_message=not direct,
            use_attn_head=direct,
            output_mode="direct" if direct else "feature",
        )
        suffix = "sep.dtp_rad.net.0" if direct else "sep_act.dtp_rad.net.0"
        paths = ["embed.degree.rad.net.0", *(f"blocks.{i}.module.ga.{suffix}" for i in range(2))]
        if direct:
            remove = {"SimpleReadout", "AtomicAffine", "ChargeConservation", "AtomicCharge2Dipole"}
            layers = [layer for layer in layers if layer["name"] not in remove]
            paths.append(f"head.readout.{suffix}")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(123)
        return build_model(name, layers, params, verbose=0).double(), tuple(paths)


def _train(model, n=4):
    model.zero_grad(set_to_none=True)
    p = next(model.parameters())
    pos = p.new_tensor([[0, 0, 0], [1.1, 0, 0], [0.2, 1.3, 0], [0.4, 0.2, 1]])
    z = torch.tensor([1, 6, 8, 7], device=p.device)[:n]
    i, j = torch.where(~torch.eye(n, dtype=torch.bool, device=p.device))
    out = model(dict(Ra=pos[:n].requires_grad_(), Za=z, idx_i=j, idx_j=i, batch_seg=torch.zeros_like(z), N=[n]))
    loss = out["E"].square().mean() + out["Fa"].square().mean()
    if "latent_force" in out:
        loss = loss + out["latent_force"].square().mean()
    loss.backward()
    fields = {k: out[k].detach() for k in ("E", "Fa", "latent_force", "Qa") if k in out}
    return fields, {k.removeprefix("_orig_mod."): p.grad for k, p in model.named_parameters()}


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"))],
)
@pytest.mark.parametrize("variant", ["paper", "repo", "nonlinear", "linear"])
def test_one_projection_preserves_force_training(variant, device):
    model, paths = _model(variant)
    model.to(device)
    checkpoint = model.state_dict()
    expected, empty = _train(model), _train(model, 1)
    fusion.compile_layers(model)
    model.load_state_dict(checkpoint, strict=True)
    assert model.layer_plan.projections == (paths,)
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


@pytest.mark.parametrize("variant", ["paper", "repo"])
def test_shared_interactions_are_not_counted_as_separate_projections(variant):
    model, _ = _model(variant, shared=True)
    expected = _train(model)
    fusion.compile_layers(model)
    assert not model.layer_plan.projections
    torch.testing.assert_close(_train(model), expected)


@pytest.mark.parametrize("variant", ["paper", "nonlinear"])
def test_late_interaction_hooks_receive_the_original_basis(variant):
    model, paths = _model(variant)
    fusion.compile_layers(model)
    calls = []

    def shift(module, args, kwargs):
        calls.append(module)
        if variant == "paper":
            assert len(args) == 10 and not kwargs
            return (*args[:4], args[4] + 0.1, *args[5:]), kwargs
        assert "radial_weight" not in kwargs
        return args, dict(kwargs, edge_scalars=kwargs["edge_scalars"] + 0.1)

    owner = model.blocks[0].module
    if variant == "nonlinear":
        owner = owner.ga
    with owner.register_forward_pre_hook(shift, with_kwargs=True):
        with patch.object(fusion, "project_radial_group", wraps=fusion.project_radial_group) as grouped:
            actual = _train(model)
        # A hook on this interaction could also edit later projections.
        grouped.assert_not_called()
        expected = _train(fusion.compile_layers(model, enabled=False))
    assert calls == [owner, owner]
    torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-9)
    with patch.object(fusion, "project_radial_group", wraps=fusion.project_radial_group) as grouped:
        _train(fusion.compile_layers(model))
    assert len(grouped.call_args.args[1]) == len(paths)


@pytest.mark.parametrize("variant", ["paper", "nonlinear"])
def test_projection_hooks_restore_individual_calls(variant):
    model, paths = _model(variant)
    fusion.compile_layers(model)
    calls = []

    def shift(module, args, output):
        calls.append(module)
        return output + 0.1

    projection = model.get_submodule(paths[0])
    with projection.register_forward_hook(shift):
        actual = _train(model)
        expected = _train(fusion.compile_layers(model, enabled=False))
    assert calls == [projection, projection]
    torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("variant", ["paper", "nonlinear"])
def test_compiled_native_fallback(variant):
    model, _ = _model(variant)
    expected = _train(model)
    fusion.compile_layers(model)
    actual = _train(torch.compile(model, backend="eager"))
    torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-9)
