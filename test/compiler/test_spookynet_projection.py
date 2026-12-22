"""SpookyNet's graph-order projections and its receiver-sorted MD path."""

from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from enerzyme.models.ff import build_model
from enerzyme.models.mp import fusion
from enerzyme.models.presets import default_params
from enerzyme.models.spookynet import fused, interaction


def _model(use_irreps=True):
    params, layers = default_params("spookynet")
    params.update(dim_embedding=16, num_rbf=6)
    for layer in layers:
        if layer["name"] == "Core":
            layer["params"]["use_irreps"] = use_irreps
        if layer["name"] == "NuclearEmbedding":
            layer["params"]["zero_init"] = False
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(268)
        model = build_model("spookynet", layers, params, verbose=0).double()
        # Default output projections are all zero, hiding the local messages.
        with torch.no_grad():
            for block in model.blocks:
                block.resblock.output.weight.normal_(0, 0.08)
    return model


def _forward(model, n=4):
    i, j = torch.where(~torch.eye(n, dtype=torch.bool))
    order = torch.randperm(len(i), generator=torch.Generator().manual_seed(271))
    pos = torch.tensor([[0, 0, 0], [1.3, 0, 0], [0, 1.1, 0], [0.4, 0.2, 1]], dtype=torch.double)
    z = torch.tensor([1, 6, 8, 7])[:n]
    return model(
        dict(
            Ra=pos[:n].requires_grad_(),
            Za=z,
            idx_i=i[order],
            idx_j=j[order],
            N=[n],
            batch_seg=torch.zeros_like(z),
            Q=pos.new_zeros(1),
            S=pos.new_ones(1),
        )
    )


def _train(model, n=4):
    model.zero_grad(set_to_none=True)
    out = _forward(model, n)
    (out["E"].square().mean() + out["Fa"].square().mean()).backward()
    return out["E"], out["Fa"], out["Qa"], {k: p.grad for k, p in model.named_parameters()}


@pytest.mark.parametrize("use_irreps", (True, False))
def test_spookynet_projection_plan(use_irreps):
    model = _model(use_irreps)
    assert getattr(model, "layer_plan", None) is None
    checkpoint = model.state_dict()
    reference = _train(model)
    isolated = _train(model, 1)
    fusion.compile_layers(model)
    model.load_state_dict(checkpoint, strict=True)
    paths = tuple(f"blocks.{i}.local_interaction.radial_{orb}" for i in range(3) for orb in "spd")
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
    torch.testing.assert_close(actual, reference, rtol=1e-9, atol=1e-9)
    torch.testing.assert_close(_train(model, 1), isolated, rtol=1e-9, atol=1e-9)


def test_spookynet_projection_late_hooks():
    model = fusion.compile_layers(_model())
    calls = []

    def shift_rbf(module, args):
        calls.append(module)
        return (args[0], args[1] + 0.1, *args[2:])

    def shift_p(module, args, output):
        calls.append(module)
        return output + 0.2

    local = model.blocks[0].local_interaction
    radial = model.blocks[1].local_interaction.radial_p
    with local.register_forward_pre_hook(shift_rbf), radial.register_forward_hook(shift_p):
        with patch.object(fusion, "project_radial_group", wraps=fusion.project_radial_group) as grouped:
            actual = _train(model)
        assert len(grouped.call_args.args[1]) == 3
        reference = _train(fusion.compile_layers(model, enabled=False))
    assert calls == [local, radial] * 2
    torch.testing.assert_close(actual, reference, rtol=1e-9, atol=1e-9)


def test_spookynet_md_projects_only_after_sorting(monkeypatch):
    model = _model().eval().requires_grad_(False)
    reference = _forward(model)
    fusion.compile_layers(model)
    # Exercise the CUDA dispatch contract on CPU using its eager CSR reduction.
    monkeypatch.setattr(interaction, "md_cuda_enabled", lambda tensor: True)
    monkeypatch.setattr(fused, "TRITON_AVAILABLE", True)
    with (
        patch.object(fused, "fused_local_message", wraps=fused._eager_messages) as local,
        patch.object(interaction, "_sorted_orbitals", wraps=interaction._sorted_orbitals) as sort,
        patch.object(fusion, "project_radial_group", wraps=fusion.project_radial_group) as grouped,
    ):
        actual = _forward(model)
    grouped.assert_not_called()
    sort.assert_called_once()
    assert local.call_count == 3
    for key in ("E", "Fa", "Qa"):
        torch.testing.assert_close(actual[key], reference[key], rtol=1e-9, atol=1e-9)


def test_spookynet_compiled_projection_fallback():
    model = _model()
    reference = _train(model)
    fusion.compile_layers(model)
    e, f, q, grads = _train(torch.compile(model, backend="eager"))
    grads = {k.removeprefix("_orig_mod."): g for k, g in grads.items()}
    torch.testing.assert_close((e, f, q, grads), reference)
