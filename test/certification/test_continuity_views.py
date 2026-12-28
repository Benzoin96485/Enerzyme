"""Positive and negative controls for the row/radius boundaries of the source program."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from enerzyme.models.mp.recipe import calibrate_continuity, check_recipe, explain_continuity, load_recipe
from enerzyme.models.mp.recipe.ir import load_model_document
from enerzyme.models.presets.recipe import resolve_recipe
from scripts.audits.contacts.audit_topology_boundaries import (
    CONFIG,
    STANDALONE,
    build,
    crossing,
    default_entry,
    rank_control,
)


def entry(name):
    return load_model_document(CONFIG / f"recipe_{name}.yaml")[1]


def stage(model, spec):
    return SimpleNamespace(
        recipe_spec=spec, pre_sequence=model.pre_sequence, post_sequence=model.post_sequence
    )


def moves(radius):
    return np.array(
        [
            [[0.0, 0.0, 0.0], [radius + d, 0.0, 0.0], [1.3, 1.2, 0.35], [radius - 1.14, -0.8, 0.38]]
            for d in (-0.01, 0.01)
        ]
    )


@pytest.mark.parametrize("name", STANDALONE)
def test_external_input_and_real_default_are_distinct(name):
    spec = load_recipe(CONFIG / "recipes" / f"{name}.yaml")
    snapshot = deepcopy(spec)
    report = explain_continuity(spec, suggest=True)
    assert spec == snapshot and report["status"] == "unknown"
    need = report["design"]["input_contract"]
    assert need == dict(
        field="rbf", min_power=2, cutoff=5.0, requires_external_radius_graph=False, verified=False
    )
    assert explain_continuity(spec, order=0, suggest=True)["design"]["input_contract"]["min_power"] == 1
    hessian = explain_continuity(spec, order=2, suggest=True)
    if name in {"channel_mixing", "weighted_paths"}:
        # A separate cosine window on the projected weights is only C1.
        assert hessian["status"] == "risk" and hessian["design"]["input_contract"] is None
        assert any(row["reason"] == "insufficient_order" for row in hessian["checks"])
    else:
        assert hessian["design"]["input_contract"]["min_power"] == 3
    base = default_entry(spec)
    model = build(base)
    assert explain_continuity(model)["status"] == "risk"
    assert abs(crossing(model, 5.0)[-1]["work_residual"]) > 1e-8
    proposal = report["design"]["candidate"]
    assert proposal["requires_retraining"] and not proposal["applied"]
    base["layers"][1]["params"].update(apply_cutoff_fn=True, cutoff_fn="cosine")
    for config in (base, default_entry(proposal["recipe"])):
        trial = build(config, model)
        assert explain_continuity(trial)["status"] == "guarded"
        assert abs(crossing(trial, 5.0)[-1]["work_residual"]) < 1e-10


def test_external_radius_requires_two_assumptions():
    params = entry("xpainn")["build_params"]
    spec = resolve_recipe(**{k: params[k] for k in ("dim_embedding", "num_rbf", "cutoff_sr", "recipe")})
    report = explain_continuity(spec, suggest=True)
    assert report["status"] == "unknown" and report["design"]["candidate"] is None
    need = report["design"]["input_contract"]
    assert need["field"] == "edge_envelope_weight" and need["min_power"] == 2
    assert need["requires_external_radius_graph"] and not need["verified"]
    declared = explain_continuity(spec, external_cutoff=4.5, suggest=True)
    assert declared["status"] == "unknown" and declared["external_cutoff"] == 4.5
    assert all(c["graph"] == "long" and c["cutoff"] == 4.5 for c in declared["checks"])
    assert not declared["design"]["input_contract"]["requires_external_radius_graph"]
    for radius in (True, 0.0, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="external_cutoff"):
            explain_continuity(spec, external_cutoff=radius)
    assert explain_continuity(spec, max_neighbors=8, suggest=True)["design"]["input_contract"] is None


@pytest.mark.parametrize(
    "name,power", [("geodite", 3), ("facto", 4), ("reann", 4), ("equireann", 4), ("penne", 2)]
)
def test_window_sources(name, power):
    model = build(entry(name))
    report = explain_continuity(model)
    assert report["status"] == "guarded" and min(c["power"] for c in report["checks"]) == power
    if name == "penne":
        assert {c["cutoff"] for c in report["checks"] if c["graph"] != "scalar"} == {4.0, 6.0}
        # A displaced site's scalar distance need not equal the atom distance.
        scalar, = [c for c in report["checks"] if c["graph"] == "scalar"]
        assert scalar["cutoff"] is None and scalar["operation"] == "windowed_sine"
        assert explain_continuity(model, order=2)["status"] == "risk"


def test_independent_columns_for_edge_and_angle_gates():
    model = build(entry("dpa3"))
    report = explain_continuity(model, order=2)
    # The two list boundaries are smooth. The floor on the product
    # of two lengths is a different, non-radial switching surface.
    assert report["status"] == "risk"
    assert explain_continuity(model, order=0)["status"] == "guarded"
    assert any(c["operation"] == "clamp" and c["threshold"] == 1.e-12 for c in report["checks"])
    for c in report["checks"]:
        if c["graph"] == "scalar":
            assert c["cutoff"] is None and c["operation"] == "clamp"
            continue
        assert c["power"] in (3, 6)
        assert ("edge_switch" if c["cutoff"] == 6 else "angle_switch") in c["path"]
    # Substitute the 6 Å edge gate on just one of the two 4 Å legs.
    spec = deepcopy(model.recipe_spec)
    op = next(o for o in spec["blocks"]["init"]["ops"] if o[0] == "g2")
    op[2] = "sw"
    result = explain_continuity(stage(model, spec))
    risks = [c for c in result["checks"] if c["status"] == "risk" and c["graph"] != "scalar"]
    assert risks and all(c["leg"] == "incoming" and c["reason"] == "window_too_wide" for c in risks)
    config = entry("dpa3")
    next(layer for layer in config["layers"] if layer["name"] == "DPA3Radial")["params"]["switch"] = (
        "exponential"
    )
    assert explain_continuity(build(config), order=0)["status"] == "risk"


def test_biased_paths_need_a_gate_after_the_projection():
    config = entry("camp")
    raw = build(config)
    report = explain_continuity(raw, suggest=True)
    assert report["status"] == "risk"
    assert all(c["reason"] == "affine_bias" for c in report["checks"])
    config["build_params"]["recipe"] = report["design"]["candidate"]["recipe"]
    trial = build(config, raw)
    assert explain_continuity(trial)["status"] == "guarded"
    a, b = crossing(raw, 5.0)
    assert abs(b["work_residual"]) > 1e-7
    assert a["work_residual"] == pytest.approx(b["work_residual"], rel=1e-4)
    assert abs(crossing(trial, 5.0)[-1]["work_residual"]) < 1e-10


@pytest.mark.parametrize(
    "name,graph,radius,legs",
    [
        ("gemnet_q", "torsions:quad", 10.0, {"center"}),
        ("chgnet", "bond_angle", 3.0, {"left", "right"}),
        ("dpa3", "triplet", 4.0, {"incoming", "outgoing"}),
    ],
)
def test_replay_complete_parent_at_subgraph_boundary(name, graph, radius, legs):
    model = build(entry(name))
    report = calibrate_continuity(model, moves(radius), atomic_numbers=[6, 8, 1, 1], cutoff=radius)
    replay = report["calibration"]
    assert replay["coverage"] == "complete" and replay["events"] == 1 and replay["graph"] == graph
    assert {report["checks"][i]["leg"] for i in replay["checks"]} == legs
    assert replay["summary"][-1]["max_jump"] < 1e-9
    assert replay["summary"][-1]["max_dF"] < 0.01 * replay["summary"][0]["max_dF"]


@pytest.mark.parametrize("name", ["gemnet_q", "chgnet"])
def test_smaller_view_does_not_inherit_a_wider_window(name):
    model = build(entry(name))
    assert explain_continuity(model, order=2)["status"] == "guarded"
    spec = deepcopy(model.recipe_spec)
    if name == "gemnet_q":
        spec["edge_views"]["bridge"]["cutoff"] = 8.0
        expected = {"center"}
    else:
        spec["bond_graph"]["cutoff"] = 2.75
        expected = {"left", "right"}
    result = explain_continuity(stage(model, spec))
    risks = [c for c in result["checks"] if c["status"] == "risk"]
    assert {c["leg"] for c in risks} == expected
    assert all(c["reason"] == "window_too_wide" for c in risks)


def test_rank_exchange_inside_a_guarded_radius():
    config = entry("gemnet_oc")
    model = build(config)
    report = explain_continuity(model, suggest=True)
    assert report["status"] == "risk" and report["design"]["candidate"] is None
    caps = {c["graph"]: c["max_neighbors"] for c in report["checks"] if c["reason"] == "neighbor_cap"}
    assert caps == {"edges:main": 30, "edges:aux": 20, "edges:bridge": 8, "edges:pair": 1000}
    assert all(c["status"] == "guarded" for c in report["checks"] if c["reason"] != "neighbor_cap")
    test = rank_control(config, model)
    coarse, fine = test["capped"]
    assert abs(fine["work_residual"]) > 1e-8
    assert coarse["work_residual"] == pytest.approx(fine["work_residual"], rel=1e-3)
    assert abs(test["bridge_uncapped"][-1]["work_residual"]) < 1e-10


def test_optional_unclamped_gate_needs_matching_radius():
    pytest.importorskip("xequinet.nn.xpainn")
    from scripts.audits.contacts.audit_topology_boundaries import external_list_control

    results = external_list_control()
    assert results["5.0"]["status"] == "guarded"
    assert abs(results["5.0"]["probes"][-1]["jump"]) < 1e-10
    for r in ("4.5", "5.5"):
        assert results[r]["status"] == "risk"
        assert abs(results[r]["probes"][-1]["jump"]) > 1e-8


def test_moving_centers_and_anchor_mass():
    model = build(entry("tucip"))
    result = explain_continuity(model, order=2)
    assert result["status"] == "guarded"
    assert result["checks"][0]["operation"] == "cloud_lift"
    clouds = result["checks"][1:]
    assert {r["role"] for r in clouds} == {"message", "memory_increment", "denominator"}
    assert all(r["power"] == 4 and r["graph"] == "cloud" for r in clouds)
    assert all(r["positive_null_mass"] for r in clouds if r["role"] == "denominator")
    for owner, field in ((model.blocks[0], "r_max"), (model.blocks[0], "max_shift"),
                         (model.pre_sequence[-1].initializer.rbf, "d_eff_max")):
        value = getattr(owner, field)
        setattr(owner, field, value + 0.5)
        failed = explain_continuity(model, order=2)
        assert failed["status"] == "unknown" and failed["checks"][0]["reason"] == "live_recipe_mismatch"
        setattr(owner, field, value)
    del model.pre_sequence[-1]
    assert explain_continuity(model)["status"] == "unknown"


@pytest.mark.parametrize("name", ["e2former_v3", "e2former_v3_flash"])
def test_empty_role_branch_checks_the_last_map(name):
    model = build(entry(name))
    result = explain_continuity(model)
    assert result["status"] == "risk" and explain_continuity(model, order=0)["status"] == "guarded"
    floors = [r for r in result["checks"] if r["status"] == "risk"]
    assert floors and all(r["condition"]["kind"] == "receiver_floor" for r in floors)
    branch = next(row for row in result["checks"] if row.get("role") == "empty_graph")
    assert branch["status"] == "guarded" and branch["row_guard"]
    spec = deepcopy(model.recipe_spec)
    _, programs = check_recipe(spec)
    assert any(op.name == "out" for op in programs[branch["block"]].ops)
    for block in spec["blocks"].values():
        for sequence in block["ops"]:
            for op in sequence["sequence"] if isinstance(sequence, dict) else [sequence]:
                if op[0] == "out" and op[1] == "so3_linear":
                    op[-1]["bias"] = True
    report = explain_continuity(stage(model, spec))
    assert any(c["reason"] == "affine_bias" and c.get("role") == "empty_graph" for c in report["checks"])
    if name.endswith("flash"):
        result = calibrate_continuity(model, moves(5.0), atomic_numbers=[6, 8, 1, 1], hoh_o_mask=[0, 0, 0, 0])
        assert result["calibration"]["summary"][-1]["max_jump"] < 1e-10
        with pytest.raises(ValueError, match="oxygen"):
            calibrate_continuity(model, moves(5.0), atomic_numbers=[6, 8, 1, 1], hoh_o_mask=[1, 0, 0, 0])


@pytest.mark.parametrize("backend", ["native", "recipe"])
@pytest.mark.parametrize("name", ["chgnet", "gemnet-q", "geodite"])
def test_live_view_providers_and_inactive_dropout(name, backend):
    from enerzyme.certification.inputs import load_model

    model = load_model(name, init_seed=921, block_backend=backend)
    report = explain_continuity(model, order=2)
    assert report["status"] == "guarded"
    assert min(c["power"] for c in report["checks"]) == 3
    if name == "chgnet":
        provider = next(m for m in model.pre_sequence if m._name_mapping.get("rbf") == "rbf_bg")
        with provider.register_forward_hook(lambda *_: None):
            assert explain_continuity(model)["status"] == "unknown"
        provider.basis_cutoff = 4.0  # The angle list still ends at 3 Å.
        risks = [c for c in explain_continuity(model)["checks"] if c["status"] == "risk"]
        assert {c["leg"] for c in risks} == {"left", "right"}
        assert all(c["reason"] == "window_too_wide" for c in risks)
    elif name == "gemnet-q":
        provider = next(m for m in model.pre_sequence if getattr(m, "field", None) == "central_rbf")
        with provider.basis.register_forward_hook(lambda *_: None):
            assert explain_continuity(model)["status"] == "unknown"
        provider.basis.cutoff = 8.0  # A different strict subgraph is not a narrower full-row gate.
        assert explain_continuity(model)["status"] == "unknown"
    else:
        model.blocks[0].message.train()
        assert explain_continuity(model)["status"] == "unknown"
        assert explain_continuity(model.train())["status"] == "unknown"


def test_recipe_dropout_needs_an_inactive_mask():
    from enerzyme.models.mp.recipe import build_recipe

    op = ["d", "dropout", "m", 0.2]
    ops = [["m", "mul", "window", "rbf"], op, ["h", "linear_no_bias", "d", "C"],
           ["y", "sum_receiver", "h"], ["out", "add", "x", "y"]]
    spec = dict(schema=2, channels=8, num_rbf=4, cutoff=5., edge_convention="receiver_i", vectors=False,
                blocks={"message": dict(ops=ops, returns=["out"])}, schedule=["message"])
    model = build_recipe(spec)
    assert explain_continuity(spec)["status"] == "unknown"
    assert explain_continuity(model.train())["status"] == "unknown"
    assert explain_continuity(model.eval())["checks"][0]["power"] == 2
    op[-1] = 0.
    assert explain_continuity(spec)["status"] == "guarded"
