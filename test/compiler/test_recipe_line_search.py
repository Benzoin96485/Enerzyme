"""Profile replay at native line, bond, three-body and attention call sites."""

from contextlib import ExitStack
from dataclasses import replace
from unittest.mock import patch

import pytest

from enerzyme.models.mp import fusion
from enerzyme.models.mp.fusion_cost import FusionPolicy, trace_fusions
from enerzyme.models.mp.recipe import explain_rewrites
from enerzyme.models.mp.recipe.bind import stage_programs
from enerzyme.models.mp.recipe.rules import matches
from .test_recipe_algebra import profile
from ..helpers.recipe_basis import assert_basis_search
from ..bindings.test_recipe_line_binding import _batch, _compare, _pair as line_pair
from ..bindings.test_recipe_multibody_binding import _pair as material_pair


def _models(name):
    if name == "alignn":
        return line_pair(name, dim_embedding=8, hidden_features=12, embedding_features=7, alignn_layers=1,
                         gcn_layers=1, update_order="paper", backtracking=False, multiply_envelope=True)
    if name == "chgnet":
        return line_pair(name, dim_embedding=8, dim_bond=7, dim_angle=6, num_angular=5, num_blocks=2, dropout=0.1)
    options = dict(dim_embedding=12, num_rbf=4, max_l=2, dim_edge_embedding=9, units=7, num_blocks=2,
                   threebody_cutoff=3.6, dropout=0.2)
    if name == "mattersim":
        options.update(num_attn_layers=2, num_heads=3, ffn_dim=19, graphormer_num_basis=8, attention_cutoff=2.2)
    return material_pair(name, **options)


@pytest.mark.parametrize("name,case,rule,expected", [
    ("alignn", "mixed", "gather_weighted_sum", ["seed", "layer0", "gcn0"]),
    # With backtracking disabled, dimers have no oriented line pairs. The
    # native line step handles that case but the atom convolution still runs.
    ("alignn", "pairs", "gather_weighted_sum", ["seed", "gcn0"]),
    ("chgnet", "mixed", "gated_concat", ["seed", "update1", "final"]),
    ("chgnet", "pairs", "gated_concat", ["atom1", "final"]),
    ("m3gnet", "mixed", "windowed_triplet_sum", ["init", "material1", "material2"]),
    ("m3gnet", "pairs", "radial_projection", ["init", "pair1", "pair2"]),
    ("mattersim", "mixed", "sparse_head_dot", ["init", "material1", "attention1", "material2", "attention2"]),
    ("mattersim", "pairs", "sparse_weighted_sum", ["init", "pair1", "attention1", "pair2", "attention2"]),
])
def test_bound_path_replay(name, case, rule, expected):
    native, bound = _models(name)
    data = _batch(case)
    stages = bound.block_recipe["stages"]
    policy = FusionPolicy(algebra=True)
    fusion.compile_layers(bound, policy=policy)
    # The seed projects one radial bank. Material stages use it twice.
    blocks = {"chgnet": [], "alignn": [0], "m3gnet": list(range(5)), "mattersim": [0, 1, 2, 5, 6]}[name]
    assert_basis_search(bound.layer_plan.recipe_search.describe(), explain_rewrites(bound, algebra=True),
                        blocks=blocks, reads=[1 if i == 0 else 2 for i in blocks])
    with trace_fusions() as events:
        _compare(native, bound, data)
    if case == "pairs" and name in ("m3gnet", "mattersim"):
        # No stage executes the three-body path for a batch of dimers.
        assert all("windowed_triplet_sum" not in e["workload"].get("operations", []) for e in events)
    row = next(e for e in events if rule in e["workload"].get("operations", []))
    workload = row["workload"]
    for (edges, angles), stage in zip(workload["layout"], stages.values(), strict=True):
        assert edges == len(data["idx_i"])
        assert (angles > 0) == (case == "mixed" and bool(stage["layout"]))

    # The synthetic profile only selects a graph. Check that it runs at its
    # registered owners, including the interleaved attention schedule.
    fusion.compile_layers(bound, policy=FusionPolicy(profile(row, cap=policy.max_variants)))
    winner = next(c for c in bound.layer_plan.recipe_search.candidates if c.key["graph_id"] == workload["graph_id"])
    calls = []
    with ExitStack() as hooks:
        for key, code in zip(stages, winner.blocks, strict=True):
            assert not code.fn.state_dict()

            def record(_, args, key=key):
                assert args[0] is bound.get_submodule(stages[key]["owner"])
                calls.append(key)

            hooks.enter_context(code.fn.register_forward_pre_hook(record))
        with patch.object(fusion, "project_radial_group", wraps=fusion.project_radial_group) as grouped:
            with trace_fusions() as events:
                _compare(native, bound, data)
            assert grouped.call_count == (len(bound.layer_plan.projections) if winner.grouped else 0)
    assert calls == expected
    assert any(e["selected"] and e["workload"] == workload for e in events)

    # A hook installed after calibration still sees the original graph, even
    # if it is the no-angle specialization of an intermediate interaction.
    stage = stages[expected[1] if expected[0] in ("init", "seed") else expected[0]]
    fn = getattr(bound.get_submodule(stage["owner"]), stage["attr"])
    observed = []
    with fn.register_forward_hook(lambda *_: observed.append(True)):
        _compare(native, bound, data)
    assert observed == [True]
    _compare(native, bound, _batch("empty"))


def test_windowed_triplet_sum_is_private_and_shape_checked():
    _, bound = _models("m3gnet")
    programs = stage_programs(bound.block_recipe)
    full, pair = programs["material1"], programs["pair1"]

    def candidates(program, algebra=True):
        return [edit for rule, edit in matches(program, True, algebra=algebra)
                if rule.name == "windowed_triplet_sum"]

    assert not candidates(full, algebra=False)
    assert not candidates(pair)
    edit, = candidates(full)
    changed = edit.apply(full)
    assert next(op for op in changed.ops if op.name == "weighted").inputs == ("angular", "triplet_window")
    reduced = next(op for op in changed.ops if op.name == "three_body")
    assert reduced.kind == "gather_weighted_sum" and reduced.inputs == ("weighted", "neighbors")
    # Both the name and operand order are choices for a custom program.
    ports = dict(full.ports, mask=full.ports["triplet_window"])
    del ports["triplet_window"]
    ops = [replace(op, inputs=("mask", "oriented")) if op.name == "weighted" else op for op in full.ops]
    renamed = replace(full, ops=ops, ports=ports)
    renamed_edit, = candidates(renamed)
    assert renamed_edit.producers[0].inputs == ("angular", "mask")
    assert not candidates(replace(renamed, ports=dict(ports, mask=ports["angular"])))
    for tap in ("other", "oriented", "weighted"):
        assert not candidates(replace(full, returns=(*full.returns, tap)))
    # A broadcast scalar does not occupy the same channels as the gathered values.
    ports = dict(full.ports, angular=replace(full.ports["angular"], width=1))
    assert not candidates(replace(full, ports=ports))
