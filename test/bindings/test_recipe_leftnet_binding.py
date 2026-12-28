"""Frame construction, message transport and transition parity on borrowed LEFTNet weights."""

from contextlib import ExitStack
import json
from unittest.mock import patch

import pytest
import torch

from enerzyme.models.mp.fusion import compile_layers
from enerzyme.models.mp.fusion_cost import FusionPolicy, trace_fusions
from enerzyme.models.mp.recipe import explain_rewrites
from ..helpers.recipe_basis import assert_basis_search
from ..helpers.recipe_frames import copy_frame_layers
from ..helpers.recipe_line import binding_pair, check_values, schema
from enerzyme.diagnostics.harness import build, recipe_pipeline
from ..compiler.test_recipe_algebra import profile
from ..recipe_models.test_recipe_leftnet import CONFIG, _batch, _evaluate


def _pair(mode="l2", smoothing=0.):
    native, bound = binding_pair(
        "leftnet", build_params=dict(dim_embedding=11, num_rbf=5, cutoff_sr=4.5),
        fte_scalarization=mode, num_layers=2, eps=0.1, projection_smoothing=smoothing,
    )
    # A visibly damped direction distinguishes the frame axis from the unit bond.
    assert bound.block_recipe["template"]["local_frame"]["eps"] == 0.1
    assert all(isinstance(b.fn, torch.fx.GraphModule) and not b.fn.state_dict() for b in bound.blocks)
    with torch.no_grad():
        native.blocks[1].transition.mix[2].bias.add_(0.07)
    bound.load_state_dict(native.state_dict(), strict=True, assign=True)
    return native, bound


def _compare(native, model, batch, pairs=None):
    expected = _evaluate(native, batch)
    torch.testing.assert_close(_evaluate(model, batch), expected, atol=1e-10, rtol=1e-10)
    if pairs is None:
        pairs = zip(native.parameters(), model.parameters(), strict=True)
    for p, q in pairs:
        torch.testing.assert_close(q.grad, p.grad, atol=1e-9, rtol=1e-9)


@pytest.mark.parametrize("mode,smoothing", [("l2", 0.), ("frame", 0.), ("frame", .04)])
def test_frame_weights_shared_across_bound_and_exported_interactions(mode, smoothing):
    native, bound = _pair(mode, smoothing)
    layers, params = recipe_pipeline(CONFIG)
    spec = json.loads(json.dumps(bound.block_recipe["template"]))
    schema("leftnet")[0].validate(spec)
    assert spec["schedule"] == ["environment", "layer0", "layer1"]
    if smoothing:
        axes = {op[1]: op[-1] for block in spec["blocks"].values() for op in block["ops"]
                if op[1] in ("frame_pair", "frame_reduce")}
        assert axes["frame_pair"]["projection_smoothing"] == smoothing
        assert axes["frame_reduce"] == {"projection_smoothing": smoothing}
    params.update(recipe=spec, dim_embedding=spec["channels"], num_rbf=spec["num_rbf"], cutoff_sr=spec["cutoff"])
    recipe = build("recipe", layers, params).double()
    pairs = copy_frame_layers(native, recipe)
    assert {p for p, _ in pairs} == set(native.parameters())
    assert {q for _, q in pairs} == set(recipe.parameters())
    for case in ("sparse", "mirror", "isolated"):
        batch = _batch(case, "cpu")
        for enabled in (False, True):
            _compare(native, compile_layers(bound, enabled=enabled), batch)
            _compare(native, compile_layers(recipe, enabled=enabled), batch, pairs)


def test_projection_cache_native_hooks_and_checkpoint(monkeypatch):
    native, bound = _pair()
    batch = _batch("batch", "cpu")
    compile_layers(bound)
    # Observe the actual FX arguments without registering a projection barrier.
    with ExitStack() as stack:
        calls = [stack.enter_context(patch.object(b.fn, "_call_impl", wraps=b.fn._call_impl)) for b in bound.blocks]
        _compare(native, bound, batch)
    for block, call in zip(bound.blocks, calls, strict=True):
        call.assert_called_once()
        assert ("radial_projection", block.message.embed.rbf_proj) in call.call_args.kwargs["radial_cache"]
    assert calls[0].call_args.kwargs["extra"][0] is calls[1].call_args.kwargs["extra"][0]
    reads = []

    def observe(_, args, kwargs):
        assert kwargs["radial_cache"] is None
        reads.append(kwargs["extra"][0])

    with ExitStack() as stack:
        for block in bound.blocks:
            stack.enter_context(block.fn.register_forward_pre_hook(observe, with_kwargs=True))
        _compare(native, bound, batch)
        assert len(reads) == 2 and reads[0] is reads[1]
        calls = []
        with bound.blocks[0].message.embed.register_forward_hook(lambda *_: calls.append("embed")):
            _compare(native, bound, batch)
        assert calls == ["embed"] and len(reads) == 3
        monkeypatch.setattr("enerzyme.models.mp.message.frame.block._recompute_message", lambda *_: True)
        _compare(native, bound, batch)
        assert len(reads) == 3


@pytest.mark.parametrize("mode,smoothing", [("l2", 0.), ("frame", 0.), ("frame", .04)])
def test_scaled_transport_replay_and_fullgraph(mode, smoothing):
    native, bound = _pair(mode, smoothing)
    batch = _batch("batch", "cpu")
    compile_layers(bound, policy=FusionPolicy(algebra=True))
    assert_basis_search(bound.layer_plan.recipe_search.describe(), explain_rewrites(bound, algebra=True), range(2))
    with trace_fusions() as rows:
        _compare(native, bound, batch)
    selected = next(r for r in rows if r["workload"].get("operations", []).count("scaled_transport_sum") == 2)
    compile_layers(bound, policy=FusionPolicy(profile(selected)))
    with trace_fusions() as rows:
        _compare(native, bound, batch)
    assert any(r["selected"] and r["workload"] == selected["workload"] for r in rows)
    try:
        torch.compiler.reset()
        check_values(native, [(bound, list(zip(native.parameters(), bound.parameters(), strict=True)))],
                     batch, compiled=True)
    finally:
        torch.compiler.reset()


def test_centering_uses_batch_metadata_without_scalar_reads():
    from enerzyme.models.mp.message.frame import subtract_graph_mean

    position = torch.randn(6, 3, dtype=torch.float64, requires_grad=True)
    batch = torch.tensor([2, 0, 2, 0, 0, 2])
    expected = subtract_graph_mean(position, batch)
    center = torch.compile(subtract_graph_mean, fullgraph=True, backend="eager")
    for counts in ([3, 0, 3], torch.tensor([3, 0, 3])):
        result = center(position, batch, counts)
        torch.testing.assert_close(result, expected)
        (grad,) = torch.autograd.grad(result.square().sum(), position)
        torch.testing.assert_close(grad, 2 * expected)
    torch.testing.assert_close(subtract_graph_mean(position, None), position - position.mean(0))
