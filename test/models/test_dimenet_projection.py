"""DimeNet and DimeNet++ share the graph RBF across messages and readout taps."""

from unittest.mock import patch

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from enerzyme.models.dimenet import interaction
from enerzyme.models.mp import fusion
from enerzyme.models.mp.recipe.bind import bind_recipe_blocks
from enerzyme.models.presets import triplet


@pytest.fixture(params=("dimenet", "dimenetpp"))
def preset(request):
    numpy_state = np.random.get_state()
    try:
        with torch.random.fork_rng(devices=[]):
            np.random.seed(337)
            torch.manual_seed(337)
            yield request.param
    finally:
        np.random.set_state(numpy_state)


def _core(preset, mode="feature"):
    options = dict(num_bilinear=3) if preset == "dimenet" else dict(
        out_emb_size=7, int_emb_size=4, basis_emb_size=3
    )
    return getattr(triplet, preset)(
        6, 2, 5.0, num_spherical=2, num_before_skip=0, num_after_skip=0, output_mode=mode, **options
    ).double()


def _train(core, n=4):
    core.zero_grad(set_to_none=True)
    i, j = torch.where(~torch.eye(n, dtype=torch.bool))
    xyz = torch.tensor([[0, 0, 0], [1.3, 0, 0], [0, 1.1, 0], [0.4, 0.2, 1]], dtype=torch.double)
    xyz = xyz[:n].requires_grad_()
    vec = xyz[j] - xyz[i]
    dist = vec.norm(dim=-1)
    rbf = torch.stack((dist.cos(), dist.sin()), dim=-1)
    emb = torch.arange(6 * n, dtype=torch.double).reshape(n, 6) / 24
    features = core.get_output(emb, rbf, dist, vec, i, j)["atom_feature"]
    # The isolated atom has no dependence on the coordinates.
    energy = features.square().mean() + 0.0 * xyz.square().sum()
    force = -torch.autograd.grad(energy, xyz, create_graph=True)[0]
    (energy + force.square().sum()).backward()
    return features, force, {k: p.grad for k, p in core.named_parameters()}


@pytest.mark.parametrize("mode", ("feature", "last"))
@pytest.mark.parametrize("recipe", (False, True))
def test_dimenet_projection_plan(preset, mode, recipe):
    core = _core(preset, mode)
    checkpoint = core.state_dict()
    expected = _train(core)
    if recipe:
        bind_recipe_blocks(core)
    fusion.compile_layers(core)
    core.load_state_dict(checkpoint, strict=True)
    n, name = (6, "dense_rbf") if preset == "dimenet" else (4, "dense_rbf1")
    readouts = range(n + 1) if mode == "feature" else [n]
    blocks = [f"blocks.{i}.interaction.{name}" for i in range(n)]
    heads = [f"head.readouts.{i}.dense_rbf" for i in readouts]
    assert core.layer_plan.projections == (tuple(blocks + heads),)
    with (
        patch.object(fusion, "project_radial_group", wraps=fusion.project_radial_group) as group,
        patch.object(F, "linear", wraps=F.linear) as linear,
    ):
        actual = _train(core)
    group.assert_called_once()
    assert [id(w) for w in group.call_args.args[1]] == [id(core.get_submodule(k).weight) for k in blocks + heads]
    calls = {id(call.args[1]) for call in linear.call_args_list}
    assert all(id(core.get_submodule(k).weight) not in calls for k in blocks + heads)
    if mode == "last":
        assert all(readout.dense_rbf.weight.grad is None for readout in core.head.readouts[:-1])
    torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("n", (1, 2))
def test_dimenet_without_triplets(preset, n):
    core = _core(preset)
    expected = _train(core, n)
    actual = _train(fusion.compile_layers(core), n)
    # On a dimer the readouts consume the group but the interactions have no
    # triplets. A zero gradient here would silently enable weight decay.
    for block in core.blocks:
        assert block.radial_projection().weight.grad is None
    if n == 2:
        assert all(readout.dense_rbf.weight.grad is not None for readout in core.head.readouts)
    torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("recipe", (False, True))
def test_dimenet_grouped_md_and_late_hooks(preset, monkeypatch, recipe):
    core = _core(preset)
    if recipe:
        bind_recipe_blocks(core)
    fusion.compile_layers(core.eval())
    layer = core.blocks[0].radial_projection()
    readout = core.head.readouts[-1].dense_rbf
    calls = []

    def shift(module, args, output):
        calls.append(module)
        return output + 0.1

    with layer.register_forward_hook(shift), readout.register_forward_hook(shift):
        with patch.object(interaction, "grouped_message", wraps=interaction.grouped_message) as grouped:
            monkeypatch.setattr(triplet, "grouped_md_enabled", lambda ctx: True)
            actual = _train(core)
        assert grouped.call_count == len(core.blocks)
        monkeypatch.setattr(triplet, "grouped_md_enabled", lambda ctx: False)
        expected = _train(fusion.compile_layers(core, enabled=False))
    assert calls == [layer, readout] * 2
    torch.testing.assert_close(actual, expected, rtol=1e-8, atol=1e-8)
