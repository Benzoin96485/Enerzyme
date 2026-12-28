"""Native SpinConv weights in exported schedules and measured grid rewrites."""

from contextlib import ExitStack
import json

import pytest
import torch

from enerzyme.models.mp.fusion import compile_layers
from enerzyme.models.mp.fusion_cost import FusionPolicy
from enerzyme.models.mp.recipe import check_recipe, explain_rewrites
from enerzyme.models.presets import default_params
from ..helpers.recipe_basis import assert_basis_search
from ..helpers.recipe_line import binding_pair, images, schema
from enerzyme.diagnostics.harness import build, make_batch, random_molecules, recipe_pipeline
from ..compiler.test_recipe_algebra import step
from ..compiler.test_recipe_spin_fusion import _events, _select
from ..recipe_models.test_recipe_spinconv import CONFIG, _evaluate, _map


def _pair(**options):
    params = dict(dim_embedding=6, num_rbf=9, hidden_channels=8, mid_hidden_channels=12, cutoff_sr=4.3)
    core = dict(sphere_size_lat=4, sphere_size_long=5, max_num_neighbors=2, group_channels=4,
                num_interactions=2, embedding_size=7, num_embedding_basis=3)
    native, bound = binding_pair("spinconv", build_params=params, **{**core, **options})
    assert all(isinstance(block.fn, torch.fx.GraphModule) and not block.fn.state_dict() for block in bound.blocks)
    with torch.no_grad():
        if native.scale_distances:
            native.embed.pair_scale.gain.weight.uniform_(-0.25, 0.25)
            native.embed.pair_scale.offset.weight.uniform_(-0.1, 0.1)
        # Make the ordered left and right contributions visible.
        for block in native.blocks:
            for mix in (block.message.mix_spin, block.message.mix_out):
                mix.mixture.source.weight.uniform_(-0.6, 0.6)
                mix.mixture.target.weight.uniform_(-0.6, 0.6)
    bound.load_state_dict(native.state_dict(), strict=True, assign=True)
    return native, bound


def _export(native, bound):
    spec = json.loads(json.dumps(bound.block_recipe["template"]))
    schema("spinconv")[0].validate(spec)
    check_recipe(spec)
    layers, params = recipe_pipeline(CONFIG / "recipe_spinconv.yaml")
    if not native.scale_distances:
        _, native_layers = default_params("spinconv")
        layers[:3] = native_layers[:3]
        params["basis_width_scalar"] = native.basis_width_scalar
    params.update(recipe=spec, dim_embedding=spec["channels"], num_rbf=spec["num_rbf"], cutoff_sr=spec["cutoff"])
    recipe = build("recipe", layers, params).double()
    return recipe, _map(native, recipe)


def _compare(native, target, data, pairs=None, compiled=False):
    expected = _evaluate(native, data)
    torch.testing.assert_close(_evaluate(target, data, compiled=compiled), expected, atol=1e-10, rtol=1e-10)
    if pairs is None:
        pairs = zip(native.parameters(), target.parameters(), strict=True)
    for p, q in pairs:
        torch.testing.assert_close(q.grad, p.grad, atol=1e-9, rtol=1e-9)


@pytest.mark.parametrize("options", [
    dict(num_interactions=1, scale_distances=False),
    dict(num_interactions=2, residual_first=True, max_num_neighbors=1),
    dict(num_interactions=4, sphere_size_long=6, num_embedding_basis=1),
    dict(num_interactions=2, angular_smoothing=.01),
])
def test_spin_exports(options):
    native, bound = _pair(**options)
    standalone, pairs = _export(native, bound)
    assert len(standalone.blocks) == len(native.blocks) + 2
    assert standalone.embed.spin == native.embed.projection
    for batch in [images(), make_batch(random_molecules(107, [5, 4, 1])), make_batch(random_molecules(83, [1]))]:
        _compare(native, bound, batch)
        _compare(native, standalone, batch, pairs)


def test_spin_compiled_and_native_callbacks(monkeypatch):
    native, bound = _pair()
    batch = make_batch(random_molecules(107, [5, 4, 1]))
    try:
        torch.compiler.reset()
        _compare(native, bound, batch, compiled=True)
    finally:
        torch.compiler.reset()
    first = bound.blocks[0]
    calls = []
    with bound.embed.fn.register_forward_hook(lambda *_: calls.append("seed")):
        _compare(native, bound, batch)
        with bound.embed.init_mix.register_forward_hook(lambda *_: calls.append("native")):
            _compare(native, bound, batch)
    assert calls == ["seed", "native"]
    calls.clear()
    with first.fn.register_forward_hook(lambda *_: calls.append("graph")):
        _compare(native, bound, batch)
        with first.message.mix_spin.register_forward_hook(lambda *_: calls.append("mix")):
            _compare(native, bound, batch)
        # A hook on the native spin expects the complete raw graph signature.
        with first.message.spin.register_forward_hook(lambda _, args, __: calls.append(len(args))):
            _compare(native, bound, batch)
        monkeypatch.setattr("enerzyme.models.mp.recipe.bind_spinconv.md_cuda_enabled", lambda _: True)
        _compare(native, bound, batch)
    assert calls == ["graph", "mix", 7]


def test_spin_preserves_independent_frame_samples(monkeypatch):
    from enerzyme.models.spinconv import geometry

    native, bound = _pair(num_interactions=3, max_num_neighbors=6)
    batch = make_batch(random_molecules(107, [5]))
    sums = torch.eye(3, dtype=torch.double)[:, None].expand(3, 5, 3)
    monkeypatch.setattr(geometry, "_independent_frames", lambda _: True)
    monkeypatch.setattr(geometry, "_frame_sums", lambda *_: sums)
    expected, actual = [], []
    with ExitStack() as stack:
        for block, target in zip(native.blocks, bound.blocks, strict=True):
            stack.enter_context(block.message.spin.register_forward_pre_hook(lambda _, args: expected.append(args[-1])))
            stack.enter_context(target.fn.register_forward_pre_hook(
                lambda _, args, kwargs: actual.append(kwargs["extra"][-1]), with_kwargs=True,
            ))
        _compare(native, bound, batch)
    assert len(expected) == len(actual) == 3
    assert not torch.equal(expected[0][1], expected[1][1])
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize("isolated", [False, True])
def test_spin_replay_uses_filtered_rows(isolated, monkeypatch):
    from enerzyme.models.spinconv import interaction

    native, bound = _pair(max_num_neighbors=1)
    batch = make_batch(random_molecules(107, [1] if isolated else [5, 4, 1]))
    expected, _ = step(native, batch)
    compile_layers(bound, policy=FusionPolicy(algebra=True))
    source = explain_rewrites(bound, algebra=True)
    plan = bound.layer_plan.recipe_search.describe()
    assert_basis_search(plan, source, blocks=[2])
    events = _events(step(bound, batch)[1])
    # With no edge rows the CPU basis kernels cannot run.
    expected_graphs = (source if isolated else plan)["candidates"]
    assert [e["workload"]["graph_id"] for e in events] == [c["graph_id"] for c in expected_graphs]
    rows = []
    pool = interaction.longitude_pool

    def record(spin, grid):
        rows.append(grid.shape[0])
        return pool(spin, grid)

    monkeypatch.setattr(interaction, "longitude_pool", record)
    for event in events:
        workload = event["workload"]
        edges = workload["layout"][0][0]
        assert edges == 0 if isolated else 0 < edges < len(batch["idx_i"])
        assert workload["layout"] == [[edges, 0]] * (len(bound.blocks) + 1)
        if "factor_species_gates" in workload["operations"]:
            assert "seed.gate:factor_species_gates" in workload["sites"]
        _select(bound, event)
        rows.clear()
        actual, trace = step(bound, batch)
        assert [r["workload"] for r in _events(trace) if r["selected"]] == [workload]
        assert rows == ([] if isolated else [edges] * workload["operations"].count("spin_fft"))
        torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-9)


def test_smooth_projection_keeps_live_weights_inside_compiled_coordinate_vjp():
    from dataclasses import replace
    from enerzyme import certify

    native, bound = _pair(angular_smoothing=.01)
    old, _ = _pair()
    assert old.state_dict().keys() == native.state_dict().keys()
    old.load_state_dict(native.state_dict(), strict=True)
    assert certify(old.eval()).evidence["gradient_consistency"] == "conditional"
    standalone, pairs = _export(native, bound)
    batch = make_batch(random_molecules(107, [5, 3]))
    for model in (native, bound, standalone):
        result = certify(model.eval(), symmetry="SE(3)")
        assert result.status == "certified" and result.evidence["gradient_consistency"] == "certified"
        assert certify(model, permutation=True).status != "certified"  # cap ties
        assert certify(model, symmetry="E(3)").status != "certified"  # longitude reversal
    try:
        torch.compiler.reset()
        _compare(native, bound, batch, compiled=True)
        _compare(native, standalone, batch, pairs, compiled=True)
    finally:
        torch.compiler.reset()
    bound.embed.projection = replace(bound.embed.projection, angular_smoothing=0.)
    assert certify(bound.eval()).status != "certified"


@pytest.mark.parametrize("smoothing", [-.1, 1.01, False, 1.e-50, float("nan")])
def test_angular_smoothing_rejects_invalid_width(smoothing):
    with pytest.raises(ValueError, match="angular_smoothing"):
        _pair(angular_smoothing=smoothing)


@pytest.mark.parametrize("scaled", [True, False])
def test_spin_radial_chain_follows_the_selected_basis(scaled):
    from enerzyme import certify

    native, bound = _pair(angular_smoothing=.01, scale_distances=scaled)
    for model in (native, bound):
        assert certify(model.eval(), symmetry="SE(3)").status == "certified"
        if scaled:
            provider = model.embed._scaled_basis
            scale = provider.pair_scale
            original = type(scale).forward
            scale.forward = lambda *args: original(scale, *args).detach()
            assert certify(model, symmetry="SE(3)").status != "certified"
            del scale.forward
            assert certify(model, symmetry="SE(3)").status == "certified"
            model._name_mapping["scaled_rbf"] = "rbf"
        else:
            model.scale_distances = True
        assert certify(model, symmetry="SE(3)").status != "certified"
