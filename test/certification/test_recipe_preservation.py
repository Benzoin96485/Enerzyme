"""IR equivalence is checked on actual operands, independently of the proposed rule labels."""

from dataclasses import replace
import json
from pathlib import Path

import pytest
import torch

from enerzyme.models.mp.recipe import (
    analyze_rewrites, analyze_symmetry, check_recipe, explain_rewrites, load_recipe,
    require_rewrites, require_symmetry, verify_rewrite,
)
from enerzyme.models.mp.recipe.__main__ import main
from enerzyme.models.mp.recipe.optimize import plan
from enerzyme.models.mp.recipe.search import enumerate_rewrites, search_inputs
from enerzyme.models.mp.recipe.preservation import verify_alternative
from enerzyme.models.mp.recipe.symmetry import _source
from .test_model_symmetry import _entry, _model
from ..compiler.test_recipe_algebra import batch, model_for, spec_for, step
from ..recipe_models.test_recipe_tucip import tiny


ATTENTION = Path(__file__).parents[2] / "example/compiler/attention_so2.yaml"


def _edit(program, kind, change):
    index = next(i for i, op in enumerate(program.ops) if op.kind == kind)
    ops = program.ops.copy()
    ops[index] = change(ops[index])
    return replace(program, ops=ops)


def _unknown(src, other):
    with pytest.raises(ValueError, match="preservation unknown"):
        require_rewrites(verify_rewrite(src, other))


@pytest.mark.parametrize("name,expected", [
    ("allegro", {"weighted_channels_sum"}),
    ("grace", {"degree_modulate_sum", "exchange_cg", "shared_cg"}),
    ("grace_fs", {"degree_modulate_sum", "exchange_cg", "shared_cg"}),
])
def test_sparse_rewrites_keep_lift_owner_and_aliases(name, expected):
    _, programs, fuse = search_inputs(_model(name))
    ref, variants, _ = enumerate_rewrites(programs, fuse_edges=fuse, projections=False, algebra=True, max_variants=64)
    seen = set()
    for alt in variants:
        result = verify_alternative(ref, replace(alt, sites=()))
        require_rewrites(result)
        for key, dst in alt.blocks.items():
            src = programs[key]
            for kind in expected.intersection(op.kind for op in dst.ops) - seen:
                seen.add(kind)
                assert kind in result["laws"]
                _unknown(src, _edit(dst, kind, lambda op: replace(op, literal=None)))
                if kind == "weighted_channels_sum":
                    _unknown(src, _edit(dst, kind, lambda op: replace(op, literal=dict(op.literal, name="initial"))))
                elif kind == "shared_cg":
                    _unknown(src, _edit(dst, kind, lambda op: replace(op, literal=dict(op.literal, exchange=1))))
                elif kind == "degree_modulate_sum":
                    _unknown(src, _edit(dst, kind, lambda op: replace(op, inputs=op.inputs[::-1])))
    assert seen == expected


def test_exchange_requires_the_same_value_even_after_combining_rules():
    _, programs, _ = search_inputs(_model("grace"))
    src, = programs.values()
    # Same domain, width and irreps, but two independent input values.
    assert src.ports["mix_pair"] == src.ports["atomic"]
    src = _edit(src, "sparse_cg", lambda op: replace(op, inputs=("mix_pair", "atomic")))
    _unknown(src, _edit(src, "sparse_cg", lambda op: replace(op, kind="exchange_cg")))

    def shared(exchange):
        return _edit(src, "sparse_cg", lambda op: replace(
            op, kind="shared_cg", literal=dict(lmax=op.literal, exchange=exchange)))

    require_rewrites(verify_rewrite(src, shared(False)))
    _unknown(src, shared(True))


def test_static_plans_for_all_inline_and_standalone_programs():
    root = Path(__file__).parents[2] / "enerzyme/config"
    for path in sorted(root.glob("recipe_*.yaml")) + sorted((root / "recipes").glob("*.yaml")):
        if path.stem == "recipe_layers_example":
            continue
        for block, src in check_recipe(_source(load_recipe(path), "FF01"))[1].items():
            for fuse in (False, True):
                dst, edits = plan(src, True, fuse_edges=fuse)
                result = verify_rewrite(src, dst)
                assert result["status"] == "certified", (path, block, fuse, result)
                assert bool(result["steps"]) == bool(edits), path


@pytest.mark.parametrize("name,group,kind", [
    ("indexed_attention", "E(3)", "sparse_head_dot"),
    ("order_attention", "SE(3)", "component_head_dot"),
])
def test_composition_preserves_axis_incidence_and_heads(name, group, kind):
    spec = load_recipe(Path(__file__).parents[2] / f"enerzyme/config/recipes/{name}.yaml")
    report = analyze_symmetry(spec)
    require_symmetry(report, group, "permutation")
    if name == "order_attention":
        require_symmetry(report, "gauge")
        with pytest.raises(ValueError, match="inversion"):
            require_symmetry(report, "E(3)")
    src, = check_recipe(spec)[1].values()
    dst, _ = plan(src, True)
    result = verify_rewrite(src, dst)
    require_rewrites(result)
    assert "contract_kernel" in {step["law"] for step in result["steps"]}
    _unknown(src, _edit(dst, kind, lambda op: replace(op, literal=2)))
    _unknown(src, _edit(dst, "head_mul" if name == "order_attention" else "sparse_head_dot",
                        lambda op: replace(op, inputs=op.inputs[::-1])))


@pytest.mark.parametrize("name,laws", [
    ("equiformer_v2", {"rotated_sum", "activation_head_score", "zonal_inverse", "species_projection"}),
    ("equiformer", {"irreps_weighted_sum"}),
    ("esen", {"rotated_sum", "zonal_inverse"}),
    ("schnet", {"gather_weighted_sum"}),
])
def test_ir_equivalence_is_independent_of_source_symmetry(name, laws):
    model = _model(name)
    rng = torch.get_rng_state()
    report = analyze_rewrites(model)
    assert torch.equal(rng, torch.get_rng_state())
    assert json.loads(json.dumps(report)) == report
    require_rewrites(report)
    assert laws <= report["laws"].keys()
    if name == "equiformer_v2":
        with pytest.raises(ValueError, match="s2_grid"):
            require_symmetry(analyze_symmetry(model), "rotation")
    entry = next(iter(model.recipe_plan["blocks"].values()))
    entry["rewrites"].clear()
    require_rewrites(analyze_rewrites(model))
    entry["program"]["ops"][0]["kind"] = "other"
    with pytest.raises(ValueError, match="Saved block"):
        require_rewrites(analyze_rewrites(model))


@pytest.mark.parametrize("fuse", [True, False])
def test_bond_frame_order_and_reduction_guards(fuse):
    spec = load_recipe(ATTENTION)
    if not fuse:
        spec["sphere"]["mmax"] = 2
    source = check_recipe(spec)[1]["exchange"]
    target, _ = plan(source, True, fuse_edges=fuse)
    result = verify_rewrite(source, target)
    require_rewrites(result)
    law = "rotated_sum" if fuse else "rotate_before_weight"
    assert law in [w["law"] for w in result["steps"]]
    _unknown(source, replace(target, sphere=replace(target.sphere, edge_sign=-1)))
    _unknown(source, replace(target, returns=target.returns[::-1]))
    _unknown(source, _edit(target, "sparse_head_dot", lambda op: replace(op, inputs=op.inputs[::-1])))
    _unknown(source, _edit(target, "sparse_head_dot", lambda op: replace(op, literal=True)))
    if fuse:
        _unknown(source, _edit(target, "rotated_sum", lambda op: replace(op, literal="index_add_receiver")))
        _unknown(source, _edit(target, "rotated_sum", lambda op: replace(op, inputs=("prob", "values"))))
        _unknown(source, _edit(target, "gather_degree_rotate", lambda op: replace(
            op, literal=dict(op.literal, endpoints=["receiver"]))))
    else:
        _unknown(source, _edit(target, "rotate_inv", lambda op: replace(op, inputs=("local",))))


def test_sparse_and_parallel_replay_include_mixed_derivatives():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(8)
        spec = spec_for("sparse_attention")
        model = model_for(spec)
        data = batch()
    proof = analyze_rewrites(model)
    require_rewrites(proof)
    assert {"sparse_head_dot", "sparse_weighted_sum"} <= proof["laws"].keys()
    src = check_recipe(spec)[1]["attention"]
    dst, _ = plan(src, True)
    _unknown(src, _edit(dst, "sparse_weighted_sum", lambda op: replace(op, inputs=("weights", "query"))))
    # Repeated and shuffled edges exercise incidence, including the softmax denominator.
    idx = torch.cat((torch.arange(len(data["idx_i"])).flip(0), torch.tensor([0, 1, 0])))
    data.update(idx_i=data["idx_i"][idx], idx_j=data["idx_j"][idx])
    from enerzyme.models.ff import build_model
    args = dict(recipe=spec, dim_embedding=4, num_rbf=5, cutoff_sr=5., max_Za=94, optimize=False)
    reference = build_model("recipe", build_params=args, verbose=0).double()
    reference.load_state_dict(model.state_dict(), strict=True)
    torch.testing.assert_close(step(reference, data)[0], step(model, data)[0], atol=1e-10, rtol=1e-9)
    model.schedule[1] = 1
    with pytest.raises(ValueError, match="schedule"):
        require_rewrites(analyze_rewrites(model))


@pytest.mark.parametrize("cloud", [False, True])
def test_verify_search_uses_paths_and_graph_identity(cloud):
    model = tiny() if cloud else model_for(spec_for("sparse_attention"))
    _, programs, fuse = search_inputs(model)
    ref, variants, _ = enumerate_rewrites(programs, fuse_edges=fuse, projections=False, algebra=True, max_variants=24)
    variant = next(v for v in variants if any(k == "parallel_linear" for _, k in v.sites))
    result = verify_alternative(ref, replace(variant, sites=()))
    require_rewrites(result)
    assert "parallel_linear" in result["laws"]
    name = next(iter(programs))
    bad = _edit(variant.blocks[name], "parallel_linear", lambda op: replace(op, literal=op.literal[::-1]))
    with pytest.raises(ValueError, match="parameter owner"):
        require_rewrites(verify_alternative(ref, replace(variant, blocks={**variant.blocks, name: bad})))
    with pytest.raises(ValueError, match="grouping"):
        require_rewrites(verify_alternative(ref, variant.group()))
    report = explain_rewrites(model, algebra=True, verify=True, max_variants=24)
    assert any(c["preservation"]["status"] == "certified" and "parallel_linear" in c["operations"]
               for c in report["candidates"])


def test_removed_pairs_have_zero_contribution_and_unchanged_memory():
    model = tiny()
    report = explain_rewrites(model, algebra=True, verify=True)
    assert len(report["candidates"]) == 7
    for variant in report["candidates"]:
        require_rewrites(variant["preservation"])
    compact = next(c for c in report["candidates"] if "compact_cloud_pairs" in c["operations"])
    proof = compact["preservation"]["blocks"]["layer0"]
    facts = next(w for w in proof["steps"] if w["law"] == "compact_cloud_pairs")
    assert {"attn", "gs", "gv", "gq"} <= set(facts["zero"])
    assert facts["restored"] == {"ws": "w", "bs": "b"}
    for source in (tiny(dropout=.1), tiny(max_shift=0.)):
        src = check_recipe(source.recipe_spec)[1]["layer0"]
        _unknown(src, _edit(src, "cloud_pairs", lambda op: replace(op, kind="compact_cloud_pairs")))


@pytest.mark.parametrize("name,kind", [
    ("dimenet", "concat_many"), ("newtonnet_repo", "transport_sum"), ("e2former", "neighbor_degree_sum"),
])
def test_layout_and_direction_sensitive_rewrites(name, kind):
    doc = {"Modelhub": {"internal_FFs": {"FF01": _entry(name)}}}
    programs = check_recipe(_source(doc, "FF01"))[1]
    for src in programs.values():
        dst, _ = plan(src, True)
        if not any(op.kind == kind for op in dst.ops):
            continue
        require_rewrites(verify_rewrite(src, dst))
        _unknown(src, _edit(dst, kind, lambda op: replace(op, inputs=op.inputs[::-1])))
        break
    else:
        pytest.fail(f"missing {kind}")


@pytest.mark.parametrize("name", [
    "so2_transport", "so2_bottleneck", "order_attention", "indexed_attention",
    "equivariant_attention", "sparse_attention",
])
def test_algebraic_search_composes_proofs_on_the_actual_graphs(name):
    model = model_for(spec_for(name))
    report = explain_rewrites(model, algebra=True, max_variants=128, verify=True)
    assert report["candidates"]
    for variant in report["candidates"]:
        require_rewrites(variant["preservation"])


@pytest.mark.parametrize("name,kind", [
    ("alphanet", "scaled_transport_sum"), ("allscaip", "gather_concat_projection"),
])
def test_transport_and_gather_preserve_roles_and_owners(name, kind):
    _, programs, fuse = search_inputs(_model(name))
    ref, variants, _ = enumerate_rewrites(programs, fuse_edges=fuse, projections=False, algebra=True, max_variants=64)
    hits = 0
    for variant in variants:
        if variant.grouped:
            continue
        proof = verify_alternative(ref, replace(variant, sites=()))
        require_rewrites(proof)
        for key, dst in variant.blocks.items():
            if not any(op.kind == kind for op in dst.ops):
                continue
            hits += 1
            assert kind in proof["laws"]
            src = programs[key]
            if kind == "scaled_transport_sum":
                _unknown(src, _edit(dst, kind, lambda op: replace(op, literal=2 * op.literal)))
                _unknown(src, _edit(dst, kind, lambda op: replace(op, inputs=op.inputs[:3])))
                _unknown(src, _edit(dst, kind, lambda op: replace(
                    op, inputs=(op.inputs[0], op.inputs[2], op.inputs[1], op.inputs[3]))))
            else:
                _unknown(src, _edit(dst, kind, lambda op: replace(op, inputs=op.inputs[:2])))
                _unknown(src, _edit(dst, kind, lambda op: replace(op, literal=dict(
                    op.literal, bias=not op.literal["bias"]))))
                _unknown(src, _edit(dst, kind, lambda op: replace(op, literal=dict(
                    op.literal, gathers=op.literal["gathers"][::-1]))))
                _unknown(src, _edit(dst, kind, lambda op: replace(op, inputs=(
                    op.inputs[1], op.inputs[0], op.inputs[2]))))
    assert hits


def test_retyped_frame_values_and_zero_order_bias_are_checked():
    programs = check_recipe(spec_for("so2_bottleneck"))[1]
    _, variants, _ = enumerate_rewrites(programs, fuse_edges=True, projections=False, algebra=True, max_variants=128)
    dst = next(v.blocks["transport"] for v in variants
               if {"map_before_inverse", "rotate_before_map", "so2_gauss"} <= set(v.describe()["operations"]))
    src = programs["transport"]
    proof = verify_rewrite(src, dst)
    require_rewrites(proof)
    assert {"map_before_inverse", "rotate_before_map", "so2_contraction"} <= {s["law"] for s in proof["steps"]}
    _unknown(src, replace(dst, ports={**dst.ports, "wide": src.ports["wide"]}))
    _unknown(src, _edit(dst, "local_so3_linear", lambda op: replace(op, literal=dict(op.literal, bias=False))))
    _unknown(src, _edit(dst, "so2_linear", lambda op: replace(op, literal=dict(op.literal, contraction="other"))))
    _unknown(src, _edit(dst, "so2_linear", lambda op: replace(op, literal=dict(op.literal, extra=[1]))))


def test_cannot_factor_a_different_row_or_index():
    programs = check_recipe(spec_for("indexed_attention"))[1]
    _, variants, _ = enumerate_rewrites(programs, fuse_edges=True, projections=False, algebra=True, max_variants=128)
    dst = next(v.blocks["update"] for v in variants if "factor_contraction" in v.describe()["operations"])
    src = programs["update"]
    require_rewrites(verify_rewrite(src, dst))
    _unknown(src, _edit(dst, "factored_contraction", lambda op: replace(
        op, literal=dict(op.literal, position=1 - op.literal["position"]))))
    _unknown(src, _edit(dst, "factored_contraction", lambda op: replace(
        op, literal=dict(op.literal, reduce="sum_sender"))))


def test_cli_verification(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["recipe", str(ATTENTION), "--require-rewrites"])
    main()
    report = json.loads(capsys.readouterr().out)
    require_rewrites(report)
    assert "rotated_sum" in report["laws"]
    monkeypatch.setattr("sys.argv", ["recipe", str(ATTENTION), "--variants", "--verify-rewrites", "--algebra"])
    main()
    report = json.loads(capsys.readouterr().out)
    assert all("preservation" in c for c in report["candidates"])


@pytest.mark.parametrize("name,frontier", [("coordination_attention", False), ("equivariant_attention", True)])
def test_two_step_audit_tracks_frontier_and_unique_graphs(name, frontier):
    from enerzyme.diagnostics.audit.rewrites import audit

    rows = list(audit("standalone", None, [name], pairs=True))
    assert rows[0]["kind"] == "static" and all(r["status"] == "certified" for r in rows)
    candidates = {r["graph_id"]: r for r in rows[1:]}
    assert len(candidates) == len(rows) - 1 > 0
    for row in candidates.values():
        assert row["reverse"] == row["regions"]
        assert row["truncated"] == frontier == bool(row["open_witness"])
        assert row["open_witness"] not in candidates
        if row["depth"] == 2:
            assert candidates[row["parent"]]["depth"] == 1
        assert row["edits"]
    if not frontier:
        complete = list(audit("standalone", 128, [name], strategy="breadth_first"))
        assert all(not r["truncated"] for r in complete)
        assert set(candidates) == {r["graph_id"] for r in complete[1:]}


@pytest.mark.parametrize("name", ["e2former_v3_flash", "allegro", "tensornet", "mattersim", "facto"])
def test_closed_block_product_includes_uncapped_grouped_search(name):
    from enerzyme.models.mp.fusion import plan_layers
    from enerzyme.models.mp.recipe import analyze_search_space
    from enerzyme.models.mp.recipe.search import _coverage, _endpoints

    core = _model(name)
    result = analyze_search_space(core, count_reachable=True)
    require_rewrites(result)
    assert all(b["states"] == b["reverse"] for b in result["blocks"].values())
    _, programs, edges = search_inputs(core)
    layers = plan_layers(core)
    projections = bool(layers.projections) and not layers.boundary_projection
    ref, default = _endpoints(programs, edges, projections)
    roots = [ref, default] if default.sites else [ref]
    queue = roots.copy()
    seen = {a.identity() for a in queue}
    for parent in queue:
        for child in parent.successors(edges, projections, True, root=any(parent is root for root in roots)):
            if child.identity() not in seen:
                queue.append(child)
                seen.add(child.identity())
    seen.update(a.identity() for a in _coverage(roots, default, edges, True))
    count = len(seen) - 1
    assert result["reachable"]["graphs"] == count
    assert result["lower"] <= count <= result["upper"]
    if name in ("allegro", "mattersim", "facto"):
        assert any(b["grouped"] for b in result["blocks"].values())
    else:
        assert result["lower"] == result["upper"] == count > 128
        assert result["projection"] == (name == "tensornet")
    capped = analyze_search_space(core, max_states_per_block=1, count_reachable=True)
    assert capped["reachable"]["status"] == "unknown"
    assert capped["upper"] is None
    with pytest.raises(ValueError, match="limit reached"):
        require_rewrites(capped)


def test_overlapping_products_and_prefix_budgets():
    from itertools import product
    from enerzyme.models.mp.recipe.search_counts import _prefix, _union_size

    a, b = frozenset("abc"), frozenset("bcd")
    boxes = [(a, b), (b, a), (a, a), (a, b)]
    assert _union_size(boxes) == len({key for box in boxes for key in product(*box)}) == 15
    with pytest.raises(ValueError, match="partition limit"):
        list(_prefix((a, a), [dict(a="a", b="c", c="c")] * 2, 3))


def test_block_closure_requires_proofs_even_for_partial_group_edits(monkeypatch):
    from enerzyme.models.mp.recipe import analyze_search_space, search_preservation
    from enerzyme.models.mp.recipe.rules import Edit

    core = _model("allegro")

    def broken(program, *args, **kwargs):
        op = program.ops[0]
        yield None, Edit(replace(op, literal="unreviewed"), group_by_rule=True)

    monkeypatch.setattr(search_preservation, "matches", broken)
    result = analyze_search_space(core)
    assert any(b["states"] > b["reverse"] for b in result["blocks"].values())
    with pytest.raises(ValueError, match="preservation unknown"):
        require_rewrites(result)
    with pytest.raises(ValueError, match="positive"):
        analyze_search_space(core, max_states_per_block=0)


def _apply_one(program, kind, output):
    from enerzyme.models.mp.recipe.rules import matches

    return next(edit.apply(program) for rule, edit in matches(program, True, algebra=True)
                if rule.name == kind and edit.replacement.name == output)


def test_partial_density_before_compression_checks_live_ports_and_slots():
    _, programs, _ = search_inputs(_model("equireann"))
    source = programs["orbital"]
    density = _apply_one(source, "power_density", "density0")
    packed = _apply_one(density, "symmetric_powers", "powers")
    assert packed.ports["mixed0"] == source.ports["mixed0"]
    assert packed.ports["mixed1"] != source.ports["mixed1"]
    require_rewrites(verify_rewrite(source, packed))
    _unknown(source, _edit(packed, "power_density", lambda op: replace(op, literal=1)))
    _unknown(source, replace(packed, ports={**packed.ports, "mixed1": source.ports["mixed1"]}))
    _unknown(source, replace(packed, ports={**packed.ports, "mixed0": source.ports["x"]}))


def test_direct_contract_to_sparse_reduction_checks_equation_and_sender():
    src, = check_recipe(spec_for("indexed_attention"))[1].values()
    weighted = _apply_one(src, "contract_kernel", "weighted")
    dst = _apply_one(weighted, "sparse_weighted_sum", "message")
    steps = verify_rewrite(src, dst)["steps"]
    assert {"contract_kernel", "sparse_weighted_sum"} == {s["law"] for s in steps}
    _unknown(src, _edit(dst, "sparse_weighted_sum", lambda op: replace(op, inputs=("weight", "query"))))
    _unknown(src, _edit(dst, "sparse_weighted_sum", lambda op: replace(op, inputs=("prob", "value"))))
