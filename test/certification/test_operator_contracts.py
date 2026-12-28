"""Coverage, data/control dependence and witnesses in the public source checks."""

from dataclasses import FrozenInstanceError
import json

import pytest
import yaml

from enerzyme import certify
from enerzyme.certification import load_model
from enerzyme.models.mp.recipe import (
    analyze_dependencies, analyze_symmetry, contract_coverage, operator_contract, proof_obligations,
    require_gradient_consistency, require_symmetry, symmetry_obligations,
)
from enerzyme.models.mp.recipe import cloud_symmetry, contracts, model_symmetry, symmetry, v2

from .test_recipe_symmetry import CONFIG, _grid_recipe, _recipe


def _build(tmp_path, ops, **settings):
    path = tmp_path / "case.yaml"
    path.write_text(yaml.safe_dump(_recipe(ops, channels=8, cutoff=5., **settings)))
    return load_model(path, init_seed=9)


def test_all_parsed_ops_have_explicit_symmetry_and_derivative_rules(monkeypatch):
    for family, result in contract_coverage().items():
        assert result["total"] > 0
        assert result["missing"] == result["stale"] == result["unreviewed"] == [], family
    assert {item.symmetry for item in contracts.RECIPE.values()} <= symmetry._RULES.keys() | {"grid"}
    assert {item.symmetry for item in contracts.CLOUD.values()} <= cloud_symmetry._RULES.keys()
    assert {cls.__name__ for cls in model_symmetry._LAYER_CONTRACTS} == contracts.LAYERS.keys()
    assert operator_contract("contract").symmetry == "contract"
    assert operator_contract("contract", family="cloud").symmetry == "cartesian"
    assert operator_contract("attention").derivative == "attention"
    with pytest.raises(FrozenInstanceError):
        operator_contract("attention").derivative = "chain"
    # Exercise the independent parser inventory, including a name in the other grammar.
    monkeypatch.setitem(v2._PLAIN, "cloud_norm", 1)
    assert contract_coverage()["recipe"]["missing"] == ["cloud_norm"]
    with pytest.raises(KeyError):
        operator_contract("cloud_norm")


def test_open_branch_gradient_retains_coordinate_predicate_and_path(tmp_path):
    model = _build(tmp_path, [
        ["s", "sum_receiver", "window"],
        ["n", "scale", "s", -1.],
        ["neg", "scale", "x", -1.],
        ["branch", "where_lt", "n", "x", "neg", 0.],
        ["g", "mul", "s", "x"],
        ["out", "add", "branch", "g"],
    ])
    r = analyze_symmetry(model)
    require_symmetry(r, "E(3)", "permutation")
    require_gradient_consistency(r)
    assert not symmetry_obligations(r)
    flow = analyze_dependencies(r, output="E")
    key = "0.demo.branch"
    assert flow[key]["controls"] == ["0.demo.n"]
    assert flow[key]["data"] == ["initial.x", "0.demo.neg"]
    assert flow[key]["activity"] == "fixed"
    assert flow[key]["control_activity"] == "tracked"
    assert flow[key]["predicate_activity"] == "tracked"
    assert flow["0.demo.s"]["controls"] == ["pre_sequence[1].idx_i_sr", "pre_sequence[1].idx_j_sr"]
    assert flow["0.demo.out"]["control_activity"] == "tracked"
    assert flow["pre_sequence[1].idx_i_sr"]["activity"] == "discrete"
    assert key in r["derivatives"]["continuity"]["sites"]
    obligations = proof_obligations(json.loads(json.dumps(r)), output="E")
    switch, = [o for o in obligations if o["kind"] == "predicate"]
    assert switch["status"] == "assumed" and switch["property"] == "branch"
    assert switch["predicate"] == "0.demo.n" and switch["predicate_activity"] == "tracked"
    assert switch["comparison"] == "lt" and switch["threshold"] == 0.
    assert switch["trace"] == [key, "0.demo.out", "Core.atom_feature", "post_sequence[0].Ea",
                               r["outputs"]["E"]["inputs"][0]]
    report = certify(model, gradient_consistency=True)
    assert report.status == "certified"
    assert switch in json.loads(report.to_json())["evidence"]["obligations"]
    assert set(r["derivatives"]["assumptions"]) <= set(report.assumptions)


def test_species_routing_differs_from_a_geometric_predicate():
    r = analyze_symmetry(load_model(CONFIG / "recipes" / "pair_response.yaml", init_seed=1))
    route, = [o for o in proof_obligations(r, output="E") if o["kind"] == "predicate"]
    # The radial values vary but the comparison is fixed for this atom pair.
    assert route["predicate_activity"] == "fixed" and route["activity"] == "tracked"


@pytest.mark.parametrize("data_use", [False, True])
def test_detached_maximum_on_predicate_and_shared_numerical_route(tmp_path, data_use):
    model = _build(tmp_path, [
        ["score", "softmax_receiver", "bond_length", {"eps": .2, "detach_max": True}],
        ["pos", "sender", "x"],
        ["neg", "scale", "pos", -1.],
        ["choice", "where_lt", "score", "pos", "neg", .5],
        ["msg", "mul", "choice", "score" if data_use else "window"],
        ["out", "sum_receiver", "msg"],
    ])
    report = analyze_symmetry(model)
    items = proof_obligations(report, output="Fa")
    assert any(row["kind"] == "predicate" for row in items)
    ad = [row for row in items if row["property"] == "gradient_consistency"]
    if data_use:
        problem, = ad
        assert problem["kind"] == "detached_max" and problem["status"] == "conditional"
        assert problem["trace"][:2] == ["0.demo.score", "0.demo.msg"]
        assert problem["trace"][-1] == report["outputs"]["Fa"]["inputs"][0]
        with pytest.raises(ValueError, match="conditional"):
            require_gradient_consistency(report)
    else:
        assert not ad
        require_gradient_consistency(report)


def test_domain_conditions_are_live_per_call_and_include_the_actual_operand(tmp_path):
    model = _build(tmp_path, [
        ["neg", "scale", "bond_length", -1.],
        ["gain", "rsqrt_offset", "neg", 5.],
        ["msg", "mul", "window", "gain"],
        ["s", "sum_receiver", "msg"],
        ["out", "mul", "s", "x"],
    ], schedule=["demo", "demo"])
    report = analyze_symmetry(model)
    domains = [o for o in proof_obligations(report, output="E") if o["property"] == "domain"]
    assert [o["operand"] for o in domains] == ["0.demo.neg", "1.demo.neg"]
    assert all(o["offset"] == 5. and o["kind"] == "positive_shift" for o in domains)
    assert domains[0]["trace"].count("1.demo.out") == 1


def test_composite_proof_keeps_real_operands_and_filters_actions():
    spec = _grid_recipe(["activated", "silu", "grid"])
    r = analyze_symmetry(spec, assume_spherical_activation=True)
    f = "atom_sphere_feature"
    flow = analyze_dependencies(r, output=f)
    assert flow["0.demo.coeff"]["premises"] == ["initial.s"]
    assert flow["0.demo.coeff"]["data"] == ["0.demo.activated"]
    assert "0.demo.activated" in flow
    assert "0.demo.activated" not in analyze_dependencies(r, output="atom_feature")
    item, = proof_obligations(r, output=f, actions=["rotation"])
    assert item["status"] == "assumed" and item["actions"] == ["rotation"]
    assert not proof_obligations(r, output=f, actions=["translation"])
    with pytest.raises(ValueError, match="no checked outputs"):
        proof_obligations({"outputs": {}})
    with pytest.raises(ValueError, match="unknown output"):
        analyze_dependencies(r, output="missing")


def test_inner_radial_clamp_is_an_explicit_premise(tmp_path):
    from copy import deepcopy

    from enerzyme.models.presets.recipe import DEFAULT_LAYER_PARAMS

    body = _recipe([
        ["project", "linear_no_bias", "rbf", "C"],
        ["pool", "sum_receiver", "project"],
        ["out", "add", "pool", "x"],
    ], channels=8, cutoff=5.)
    layers = deepcopy(DEFAULT_LAYER_PARAMS)
    layers[1] = dict(name="SphericalBesselRBF", params=dict(max_l=1, cutoff_sr=3.))
    params = dict(dim_embedding=8, num_rbf=4, max_Za=94, cutoff_sr=5., recipe=body)
    ff = dict(architecture="recipe", layers=layers, build_params=params)
    path = tmp_path / "case.yaml"
    path.write_text(yaml.safe_dump({"Modelhub": {"internal_FFs": {"FF01": ff}}}))
    result = certify(path, init_seed=9, observables=("E",))
    assert result.status == "certified"
    clip, = [o for o in result.evidence["obligations"] if o["kind"] == "radial_clip"]
    assert clip["parameters"]["cutoff"] == 3.
    assert clip["operation"] == "SphericalBesselRBFLayer" and clip["output"] == "E"
    flow = analyze_dependencies(analyze_symmetry(load_model(path, init_seed=9)), output="E")
    assert flow[clip["value"]]["controls"] == ["pre_sequence[1].Dij_sr"]
    assert flow[clip["value"]]["controls"] == flow[clip["value"]]["data"]


def test_missing_derivative_contract_cannot_inherit_a_symmetry_lemma(monkeypatch):
    from dataclasses import replace

    from enerzyme.models.mp.recipe.derivatives import analyze_derivatives

    report = analyze_symmetry(load_model(CONFIG / "recipes" / "vector.yaml", init_seed=7))
    old = operator_contract("sum_receiver")
    registry = {**contracts.RECIPE, "sum_receiver": replace(old, derivative="unreviewed")}
    monkeypatch.setitem(contracts._FAMILIES, "recipe", registry)
    assert contract_coverage()["recipe"]["unreviewed"] == ["sum_receiver"]
    ad = analyze_derivatives(report)
    assert ad["gradient_consistency"] == "unknown"
    assert {d["operation"] for d in ad["diagnostics"]} == {"sum_receiver"}
    require_symmetry(report, "E(3)")


def test_unknown_force_binding_does_not_gain_a_gradient_witness():
    model = load_model(CONFIG / "recipes" / "vector.yaml", init_seed=9)
    model.post_sequence[-1].reset_field_name(Ra="vij_lr")
    report = analyze_symmetry(model)
    issues = [item for item in proof_obligations(report, output="Fa")
              if item["property"] == "gradient_consistency"]
    assert len(issues) == 1 and issues[0]["kind"] == "binding"
    assert issues[0]["status"] == "unknown"
    assert issues[0]["trace"] == report["outputs"]["Fa"]["inputs"]


def test_shape_only_use_preserves_row_correspondence_without_a_pullback(tmp_path):
    model = _build(tmp_path, [
        ["p", "softmax_receiver", "bond_length", {"eps": .1, "detach_max": True}],
        ["unit", "ones_like", "p"],
        ["pool", "sum_receiver", "unit"],
        ["out", "mul", "x", "pool"],
    ])
    report = analyze_symmetry(model)
    require_gradient_consistency(report)
    unit = analyze_dependencies(report, output="E")["0.demo.unit"]
    assert unit["layout"] == unit["premises"] == ["0.demo.p"]
    assert unit["data"] == [] and unit["activity"] == "fixed"
    assert unit["control_activity"] == "tracked"


def test_symmetry_counterexample_keeps_its_own_trace_and_actions(tmp_path):
    model = _build(tmp_path, [
        ["length", "norm", "direction", "l1"],
        ["pool", "sum_receiver", "length"],
        ["out", "mul", "pool", "x"],
    ])
    result = certify(model, symmetry="E(3)", observables=("E",))
    issues = [o for o in result.evidence["obligations"] if o["property"] == "symmetry"]
    assert result.status == "undetermined"
    issue, = issues
    assert issue["actions"] == ["rotation"] and issue["status"] == "violated"
    assert issue["trace"][:2] == ["0.demo.length", "0.demo.pool"]
    assert issue["output"] == "E"
