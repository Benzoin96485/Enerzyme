"""Legacy direct and checkpoint interfaces for pre-Core radial providers."""

from copy import deepcopy

import pytest
import torch

from enerzyme.models.compat import CHECKPOINT_FORMAT, FORMAT_KEY, upgrade_checkpoint
from enerzyme.models.ff import get_ff_core
from enerzyme.diagnostics.harness import build


@pytest.mark.parametrize("name", ["reann", "equireann"])
def test_implicit_width_and_mixed_precision(name):
    from enerzyme.models.ff import build_model
    from enerzyme.models.layers.rbf import BaseRBF

    _, params, layers = deepcopy(get_ff_core(name))
    width = params.pop("num_rbf")
    # Pre-layer configurations can also omit the entire layer list.
    model = build_model(name, build_params=params, verbose=0).double()
    assert model.num_rbf == width
    basis = next(m for m in model.pre_sequence if isinstance(m, BaseRBF))
    d = torch.tensor([1.25, 1.75], requires_grad=True)
    features = basis({"Dij_sr": d, "Za": torch.tensor([6, 8]), "idx_j_sr": torch.tensor([1, 0])})["rbf"]
    assert features.shape == (2, width) and features.dtype == torch.double
    assert torch.autograd.grad(features.sum(), d)[0].abs().max() > 0
    next(layer["params"] for layer in layers if layer["name"] == "Core")["nwave"] = width + 2
    assert build(name, layers, params).num_rbf == width + 2
    params["num_rbf"] = width
    with pytest.raises(ValueError, match="nwave must match"):
        build(name, layers, params)


@pytest.mark.parametrize("name", ["reann", "equireann"])
def test_legacy_orbital_inputs(name):
    _, params, layers = deepcopy(get_ff_core(name))
    width = params.pop("num_rbf")
    layers = [layer for layer in layers if layer["name"] not in ("SpeciesGaussianRBF", "EdgeEnvelope")]
    next(layer["params"] for layer in layers if layer["name"] == "Core")["nwave"] = width
    model = build(name, layers, params).double()
    assert not model.requires.distances
    assert not {"rs", "inta"} & dict(model.embed.named_parameters()).keys()
    assert model.pre_sequence[model._direct_rbf_index].rs is model.embed.rs
    assert not any(key in model.state_dict() for key in ("embed.rs", "embed.inta"))
    args = dict(
        atom_embedding=torch.randn(3, model.dim_embedding, dtype=torch.double),
        Za=torch.tensor([1, 8, 6]),
        idx_i_sr=torch.tensor([0, 1, 2]),
        idx_j_sr=torch.tensor([1, 2, 0]),
        vij_sr=torch.randn(3, 3, dtype=torch.double),
    )
    distances = args["vij_sr"].norm(dim=-1).requires_grad_()
    basis = model.pre_sequence[model._direct_rbf_index]
    window = model.pre_sequence[model._direct_inputs["edge_envelope_weight"]]
    calls = []

    def observe(layer, _, output):
        calls.append((layer, output))

    with basis.register_forward_hook(observe), window.register_forward_hook(observe):
        direct = model.get_output(**args, Dij_sr=distances)
        assert [m for m, _ in calls] == [basis, window]
        features = calls[0][1]["rbf"]
        weights = calls[1][1]["edge_envelope_weight"]
        supplied = model.get_output(**args, rbf=features, edge_envelope_weight=weights)
        assert len(calls) == 2
        torch.testing.assert_close(direct, supplied)
        torch.testing.assert_close(model.get_output(**args, rbf=features, Dij_sr=distances), direct)
        assert [m for m, _ in calls] == [basis, window, window]
    grad = torch.autograd.grad(supplied["atom_feature"].sum(), (distances, features, weights))
    assert all(g.abs().max() > 0 for g in grad)


@pytest.mark.parametrize("name", ["reann", "equireann", "grace", "facto", "dpa3", "dpa4c"])
def test_relocated_training_weights(name):
    model = build(name)
    original = model.state_dict()
    # Save the relocated keys after all the other parameters so positional
    # loading without the name-based permutation cannot pass this check.
    old = original.copy()
    moved = {}
    for key in list(old):
        prefix = f"pre_sequence.{model._direct_rbf_index}."
        if not key.startswith(prefix):
            continue
        suffix = key[len(prefix) :]
        if name == "grace":
            _, index, layer = suffix.split(".", 2)
            legacy = f"blocks.{index}.radial.network.{layer}"
        elif name == "facto":
            legacy = "embed.geometry." + suffix.removeprefix("filters.")
        elif name == "dpa4c":
            legacy = "blocks.0." + suffix
        else:
            legacy = "embed." + suffix
        old[legacy] = old.pop(key)
        moved[legacy] = key
    assert moved
    params = dict(model.named_parameters())
    order = [moved.get(k, k) for k in old if moved.get(k, k) in params]
    assert order != list(params)
    moments = [torch.full_like(params[key], i + 1) for i, key in enumerate(order)]
    optimizer = torch.optim.Adam(model.parameters())
    saved = optimizer.state_dict()
    saved["state"] = {i: {"exp_avg": value} for i, value in enumerate(moments)}
    checkpoint = {
        FORMAT_KEY: CHECKPOINT_FORMAT,
        "model_state_dict": old,
        "ema_state_dict": {"shadow_params": moments, "collected_params": list(moments)},
        "optimizer_state_dict": saved,
    }
    fresh = build(name)
    fresh.load_state_dict(old, strict=True)
    torch.testing.assert_close(fresh.state_dict(), original, atol=0, rtol=0)
    upgraded = upgrade_checkpoint(model, checkpoint, optimizer)
    assert upgrade_checkpoint(model, upgraded, optimizer) is upgraded
    torch.testing.assert_close(upgraded["model_state_dict"], original)
    ema = upgraded["ema_state_dict"]
    for i, key in enumerate(params):
        j = order.index(key)
        assert ema["shadow_params"][i] is moments[j]
        assert ema["collected_params"][i] is moments[j]
        assert upgraded["optimizer_state_dict"]["state"][i]["exp_avg"] is moments[j]


def test_facto_uses_supplied_projections_and_preserves_partial_overrides():
    from enerzyme.models.presets.cartesian_tensor import facto
    from enerzyme.models.facto.geometry import FACTOGeometry

    model = facto(
        preset="custom", max_Za=8, scalar_dim=8, num_groups=2, tensor_channels=(4, 2), num_radial=4,
        num_blocks=2, tensor_transport=True,
    ).double()
    provider = model.pre_sequence[0]
    assert not hasattr(model.embed, "geometry") and len(model.pre_sequence) == 1
    geometry = FACTOGeometry(8, 4, (4, 2), 6.0, 1.0).double()
    geometry.load_state_dict(provider.filters.state_dict())
    ij = torch.tensor([0, 1])
    vec = torch.tensor([[1.2, 0.0, 0.1], [-1.2, 0.0, -0.1]], dtype=torch.double)
    inputs = dict(Za=torch.tensor([1, 6]), vij_sr=vec, idx_i_sr=ij, idx_j_sr=1 - ij)
    r = vec.norm(dim=-1)
    ref = geometry(r, vec)
    fields = provider({"Dij_sr": r})
    torch.testing.assert_close(fields["edge_envelope_weight"], ref.chi)
    torch.testing.assert_close(fields["rbf"], torch.cat((ref.rho, *ref.xi), -1))
    kwargs = dict(rbf=fields["rbf"], edge_envelope_weight=ref.chi)
    torch.testing.assert_close(model.get_output(**inputs, **kwargs), model.get_output(**inputs, Dij_sr=r))
    for name, tensor in kwargs.items():
        changed = {name: torch.zeros_like(tensor)}
        torch.testing.assert_close(
            model.get_output(**inputs, Dij_sr=r, **changed), model.get_output(**inputs, **{**kwargs, **changed})
        )


@pytest.mark.parametrize("preset", ["presto", "mol-flash", "mol-pro"])
def test_hyff_uses_largest_layer_cutoff_and_migrates_grid(preset):
    from enerzyme.models.hyff import VARIANTS
    from enerzyme.models.hyff.common import RadialBasis
    from enerzyme.models.presets.hyff import hyff

    model = hyff(
        preset, cutoff_sr=8.0, max_Za=8, dim_embedding=8, num_rbf=6, mlp_hidden=8,
        tensor_channels=4, edge_channels=4, radial_hidden=8, lmax=2, mmax=1, ffn_channels=8,
    ).double()
    assert not hasattr(model.embed, "basis")
    layer = model.pre_sequence[0]
    reference = RadialBasis(6, max(model.layer_cutoffs), VARIANTS[preset].family).double()
    distance = torch.tensor([0.0, 0.55, 0.86, 0.95, 3.0, 5.0], requires_grad=True, dtype=torch.double)
    value = layer({"Dij_sr": distance})["rbf"]
    expected = reference(distance)
    torch.testing.assert_close(value, expected, rtol=0, atol=0)
    torch.testing.assert_close(
        torch.autograd.grad(value.sum(), distance), torch.autograd.grad(expected.sum(), distance)
    )
    state = model.state_dict()
    state["embed.basis.offset"] = state.pop("pre_sequence.0.basis.offset")
    model.load_state_dict(state, strict=True)
