"""Calibrated path, readout and density programs must execute on the live owner."""

from contextlib import ExitStack

import pytest
import torch

from enerzyme.models.mp.fusion import compile_layers, explain_layers
from enerzyme.models.mp.fusion_cost import FusionPolicy, trace_fusions
from enerzyme.models.mp.recipe import explain_rewrites
from enerzyme.models.mp.recipe.search import search_inputs
from ..helpers.recipe_line import binding_pair, evaluate
from .test_recipe_algebra import profile
from ..recipe_models.test_recipe_materials import _batch
from ..bindings.test_recipe_multibody_binding import _pair
from ..bindings.test_recipe_path_binding import _mixed


def _step(model, batch):
    values = evaluate(model, batch)
    return values, {name: p.grad for name, p in model.named_parameters()}


def _compare(native, bound, batch):
    expected = _step(native, batch)
    with trace_fusions() as rows:
        actual = _step(bound, batch)
    torch.testing.assert_close(actual, expected, atol=1.e-9, rtol=1.e-9)
    return [row for row in rows if row["workload"]["rule"] == "recipe_contractions"]


def _replay(native, bound, batch, event):
    compile_layers(bound, policy=FusionPolicy(profile(event)))
    workload = event["workload"]
    chosen = next(c for c in bound.layer_plan.recipe_search.candidates if c.key["graph_id"] == workload["graph_id"])
    # A positive policy decision alone cannot show whether the live owner
    # actually retrieved the selected graph. Observe the borrowed code itself.
    calls = []
    with ExitStack() as stack:
        for fn in {block.fn for block in chosen.blocks}:
            stack.enter_context(fn.register_forward_pre_hook(lambda _, args: calls.append(args[0])))
        rows = _compare(native, bound, batch)
    assert any(row["selected"] and row["workload"] == workload for row in rows)
    stages = bound.block_recipe["stages"]
    assert len(calls) == len(stages)
    assert set(calls) == {bound.get_submodule(stage["owner"]) for stage in stages.values()}


@pytest.mark.parametrize("name, rule", [("dimenet", "bilinear_sum"), ("dimenet++", "gather_weighted_sum")])
def test_path_stages_replay(name, rule):
    options = dict(num_bilinear=4) if name == "dimenet" else dict(basis_emb_size=3, int_emb_size=9, out_emb_size=14)
    native, bound = binding_pair(
        name, build_params=dict(dim_embedding=12, num_rbf=4), num_blocks=2, num_spherical=3,
        activation_params=dict(dim_feature=1, initial_alpha=.96, initial_beta=1.08, learnable=True), **options
    )
    spec, programs, _ = search_inputs(bound)
    assert spec["schedule"] == list(programs) == ["init", "layer0", "layer1", "read0", "read1", "read2"]
    assert all(op.kind != "tempered" for program in programs.values() for op in program.ops)
    assert not any(op.name.startswith("read_") for op in programs["layer1"].ops)
    assert "next_bond" in {key for op in programs["read2"].ops for key in op.inputs}
    batch = _mixed()
    compile_layers(bound, policy=FusionPolicy(algebra=True))
    rows = _compare(native, bound, batch)
    event = next(row for row in rows if {rule, "endpoint_concat", "radial_projection"} <=
                 set(row["workload"]["operations"]))
    layout = event["workload"]["layout"]
    edges, paths = layout[1]
    assert paths > 0
    assert layout == [[edges, 0], [edges, paths], [edges, paths]] + [[edges, 0]] * 3
    if name == "dimenet":
        pair = next(row for row in rows if row["workload"]["operations"] == [rule, rule])
        assert pair["workspace_bytes"] == 2 * (edges + paths) * 4 * 12 * batch["Ra"].element_size()
        partial = next(row for row in rows if row["workload"]["operations"] == [rule])
        assert partial["workload"]["sites"] == ["layer0.message:bilinear_sum"]
        assert partial["workspace_bytes"] * 2 == pair["workspace_bytes"]
        budget = partial["workspace_bytes"]
        compile_layers(bound, policy=FusionPolicy(profile(partial), workspace_bytes=budget))
        replay = _compare(native, bound, batch)
        assert [e["workload"] for e in replay if e["selected"]] == [partial["workload"]]
        assert next(e for e in replay if e["workload"] == pair["workload"])["reason"] == "workspace budget"
        with torch.no_grad():
            native.blocks[0].interaction.W.add_(0.003)
        bound.load_state_dict(native.state_dict(), strict=True, assign=True)
    _replay(native, bound, batch, event)
    seen = []
    with bound.head.readouts[-1].register_forward_hook(lambda *_: seen.append("tap")):
        assert not any(row["selected"] for row in _compare(native, bound, batch))
    assert seen == ["tap"]
    for case in ("pairs", "empty"):
        rows = _compare(native, bound, _batch(case))
        assert not any(row["selected"] or rule in row["workload"]["operations"] for row in rows)
        assert all(block.radial_projection().weight.grad is None for block in bound.blocks)


def test_last_only_path_stages_exclude_dormant_readouts():
    _, bound = binding_pair("dimenet", num_blocks=2, output_mode="last")
    _, programs, _ = search_inputs(bound)
    assert list(programs) == ["init", "layer0", "layer1", "read2"]
    paths, = explain_layers(bound)["projections"]
    assert [p for p in paths if p.startswith("head.")] == ["head.readouts.2.dense_rbf"]


@pytest.mark.parametrize("depth", [0, 2])
def test_density_embedding_replay_with_shared_mixer(depth):
    native, bound = _pair("custom", dim_embedding=2, num_message_passing=depth, messages="full",
                          shared_channels=True, bchi_layers=2)
    _, programs, _ = search_inputs(bound)
    assert list(programs) == ["density"] + [f"update{i}" for i in range(depth)]
    assert programs["density"].returns == ("initial", "mixed", "edge")
    for i, block in enumerate(bound.blocks):
        assert block.mix is bound.embed.mix and block.symmetrizer is bound.embed.symmetrizer
        assert all(op.kind != "density_product" for op in programs[f"update{i}"].ops)
    assert not explain_rewrites(bound)["candidates"]
    batch = _mixed()
    compile_layers(bound, policy=FusionPolicy(algebra=True))
    rows = _compare(native, bound, batch)
    event = next(row for row in rows if row["workload"]["operations"] == ["density_sum"])
    assert event["workload"]["sites"] == ["density.raw:density_sum"]
    layout = event["workload"]["layout"]
    assert len(layout) == depth + 1 and all(row == [layout[0][0], 0] for row in layout)
    _replay(native, bound, batch, event)
    calls = []
    with bound.embed.mix.register_forward_hook(lambda *_: calls.append("mix")):
        assert not any(row["selected"] for row in _compare(native, bound, batch))
    assert len(calls) == depth + 1
    assert not any(row["selected"] for row in _compare(native, bound, _batch("empty")))
