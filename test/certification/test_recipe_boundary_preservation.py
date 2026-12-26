"""Live providers and adversarial edits at typed recipe boundaries."""

from dataclasses import replace
import json

import pytest
import torch

from enerzyme.models.ff import build_model
from enerzyme.models.mp.recipe import analyze_rewrites, require_rewrites
from enerzyme.models.mp.recipe.lower import _prune_unused_views
from enerzyme.models.presets import default_params


def _bound(name, build=None, **options):
    params, layers = default_params(name)
    params.update(build or {}, block_backend="recipe")
    next(layer for layer in layers if layer["name"] == "Core").setdefault("params", {}).update(options)
    return build_model(name, layers, params, verbose=0).double()


def _steps(core, law):
    report = analyze_rewrites(core)
    require_rewrites(report)
    assert json.loads(json.dumps(report, allow_nan=False)) == report
    assert law in report["laws"]
    return [s for b in report["blocks"].values() for s in b["steps"] if s["law"] == law]


def _reject(core, match=None):
    with pytest.raises(ValueError, match=match):
        require_rewrites(analyze_rewrites(core))


def _edit(fn, kind, **changes):
    target, paths, code = fn.meta["enerzyme_bound_ir"]
    ops = target.ops.copy()
    i = next(i for i, op in enumerate(ops) if op.kind == kind)
    ops[i] = replace(ops[i], **changes)
    fn.meta["enerzyme_bound_ir"] = (replace(target, ops=ops), paths, code)


def test_initial_weighted_lift_retains_its_own_ports_and_live_parameter_binding():
    core = _bound("allegro", dict(avg_num_neighbors=4.0, e3nn_codegen="fx"))
    require_rewrites(analyze_rewrites(core))
    meta = core.embed.fn.meta
    inputs = meta["enerzyme_extra_inputs"]
    meta["enerzyme_extra_inputs"] = tuple(reversed(inputs))
    _reject(core, "embedding inputs")
    meta["enerzyme_extra_inputs"] = inputs
    meta["enerzyme_bound_ir"][1]["initial"] = "sph"
    _reject(core, "parameter paths")


@pytest.mark.parametrize("name", ["allegro", "grace"])
def test_live_embedding_scales_and_reciprocals(name):
    if name == "allegro":
        core = _bound(name, dict(avg_num_neighbors=4.0, e3nn_codegen="fx"))
        scale = core.embed.neighbor_scale
        assert _steps(core, "unused_views")[0]["operations"] == ["transpose", "unflatten", "split_item"]
        assert _steps(core, "concat_many")
    else:
        core = _bound(name, preset="custom-2L", avg_n_neigh=2.75)
        scale = core.embed.avg_n_neigh
    assert scale.item() != 1
    checks = _steps(core, "buffer_scale")
    assert all(s["value"] == scale.item() and s["reciprocal"] == (name == "grace") for s in checks)
    scale.mul_(2)
    _reject(core, "factor differs")
    scale.div_(2)
    _steps(core, "buffer_scale")
    fn = core.blocks[0].fn
    program = fn.meta["enerzyme_bound_ir"][0]
    index = next(i for i, op in enumerate(program.ops) if "_neighbor_scale" in op.inputs)
    program.ops[index] = replace(program.ops[index], inputs=program.ops[index].inputs[::-1])
    _reject(core)


def test_pruning_leaves_used_views_and_unknown_calls_intact():
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    view = graph.call_method("transpose", (x, -1, -2))
    graph.call_method("transpose", (x, 0, 1))
    effect = graph.call_method("zero_", (x,))
    graph.output(view)
    assert _prune_unused_views(graph) == ("transpose",)
    assert view in graph.nodes and effect in graph.nodes
    graph.lint()


def test_dense_activation_checks_live_owner_and_actual_substitution():
    core = _bound("physnet", dict(dim_embedding=12, num_rbf=7), num_blocks=2)
    steps = _steps(core, "dense_activation")
    assert {s["path"] for s in steps} == {"interaction.dense_i", "interaction.dense_j"}
    assert len(steps) == 4
    layer = core.blocks[1].interaction.dense_j
    log2 = layer.activation_fn.log2
    layer.activation_fn.log2 = log2 + 1
    _reject(core, "dense activation")
    layer.activation_fn.log2 = log2
    _steps(core, "dense_activation")
    with layer.register_forward_hook(lambda *args: None):
        _reject(core, "dense activation")
    _edit(core.blocks[1].fn, "gather_weighted_sum", inputs=("g", "central"))
    _reject(core)


def test_cartesian_powers_need_the_correct_rank_and_slot():
    core = _bound("camp", dict(dim_embedding=4), preset="custom", max_v=3, num_layers=2)
    steps = _steps(core, "cached_dyad")
    assert [(s["rank"], s["width"]) for s in steps] == [(1, 3), (2, 9), (3, 27)] * 2
    core.embed.max_rank = 2
    _reject(core, "tensor-power provider")
    core.embed.max_rank = 3
    fn = core.blocks[0].fn
    extras = fn.meta["enerzyme_extra_inputs"]
    fn.meta["enerzyme_extra_inputs"] = extras[::-1]
    _reject(core, "cache slots")
    fn.meta["enerzyme_extra_inputs"] = extras
    target = fn.meta["enerzyme_bound_ir"][0]
    target.ports["d2"] = target.ports["d1"]
    _reject(core, "Changed ports")


def test_smooth_direction_and_triangular_column_order():
    core = _bound("dpa4c", lmax=4)
    assert [s["degree"] for s in _steps(core, "packed_gram")] == [1, 2, 3, 4]
    assert _steps(core, "smooth_direction")[0]["epsilon"] == 1e-7
    readout = core.blocks[0].readout
    fn = core.blocks[0].fn
    target, paths, code = fn.meta["enerzyme_bound_ir"]
    gram = next(op.name for op in target.ops if op.kind == "channel_gram")
    fn.meta["enerzyme_bound_ir"] = (target, {k: v for k, v in paths.items() if k != gram}, code)
    _reject(core, "parameter paths")
    fn.meta["enerzyme_bound_ir"] = (target, paths, code)
    index = readout.gram_index
    index[:2] = index[:2].flip(0)
    _reject(core, "Gram column order")
    index[:2] = index[:2].flip(0)
    readout.gram_offdiag[0].logical_not_()
    _reject(core, "off-diagonal")
    readout.gram_offdiag[0].logical_not_()
    provider = core.pre_sequence[core._direct_rbf_index]
    provider.cache_direction = False
    _reject(core, "displacement")
    provider.cache_direction = True
    _steps(core, "packed_gram")
    _edit(core.blocks[0].fn, "channel_gram", literal=True)
    _reject(core)


def test_wrong_direction_epsilon_is_not_authorized_by_a_provider():
    core = _bound("dpa4c")
    fn = core.blocks[0].fn
    op = next(op for op in fn.meta["enerzyme_bound_ir"][0].ops if op.kind == "cartesian_harmonics")
    _edit(fn, op.kind, literal={**op.literal, "epsilon": 1e-6})
    _reject(core)
