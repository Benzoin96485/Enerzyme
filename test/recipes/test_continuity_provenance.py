"""A vanishing factor must protect the actual radius and the actual active rows."""

import numpy as np
import pytest
import torch

from enerzyme.diagnostics import assess
from enerzyme.models.ff import build_model
from enerzyme.models.mp.ops import segment_softmax
from enerzyme.models.mp.recipe import calibrate_continuity, explain_continuity


def _pipeline(ops, returns, *, edge_convention="receiver_i", **options):
    spec = dict(schema=2, vectors=len(returns) == 2, edge_convention=edge_convention, schedule=["exchange"],
                blocks={"exchange": dict(ops=ops, returns=returns)}, **options)
    params = dict(dim_embedding=8, num_rbf=4, max_Za=94, cutoff_sr=5., recipe=spec)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(2026)
        return build_model("recipe", build_params=params, verbose=0).double().eval()


def _model(ops, **options):
    ops = [*ops, ["neighbor", "sender", "x"], ["message", "mul", "weight", "neighbor"],
           ["total", "sum_receiver", "message"], ["next_x", "add", "x", "total"]]
    return _pipeline(ops, ["next_x"], **options)


def _cross(model, radius, *, survivor=False, external=None):
    extra = [[-1.2, 0., 0.]] if survivor else []
    path = [[[0., 0., 0.], [radius + d, 0., 0.], *extra] for d in (-.5, .5)]
    report = calibrate_continuity(model, path, cutoff=radius, atomic_numbers=[6, 8, 1][:len(path[0])],
                                  external_cutoff=external)
    assert report["calibration"]["isolated"] == 1
    return report["calibration"]["summary"]


def test_exp_normal_requires_the_geometric_distance():
    def expansion(distance):
        return ["weight", "exp_normal", distance, dict(cutoff=5., width=8, trainable=False)]

    raw = _model([expansion("bond_length")])
    assert explain_continuity(raw)["status"] == "guarded"
    assert _cross(raw, 5.)[-1]["max_jump"] < 1.e-10
    scaled = _model([["d", "scale", "bond_length", .5], expansion("d")])
    result = assess(scaled)
    assert result["status"] == "review" and "continuity" in result["review"]
    assert result["continuity"]["issues"][0]["witness"]["reason"] == "unverified_distance"
    coarse, fine = _cross(scaled, 5.)
    assert fine["max_jump"] > 1.e-3
    assert fine["max_jump"] == pytest.approx(coarse["max_jump"], rel=1.e-5)


@pytest.mark.parametrize("kind,options", [
    ("switch_window", dict(cutoff=5., width=1., order=2)),
    ("power_window", dict(cutoff=5., power=2)),
    ("windowed_sine", dict(cutoff=5., modes=1)),
    ("exp_normal", dict(cutoff=5., width=8, trainable=True)),
])
def test_user_binding_cannot_impersonate_a_geometry_port(kind, options):
    # Optional geometry names are reserved only on a free reference.
    local = [["bond_length", "linear", "rbf", 1], ["basis", kind, "bond_length", options]]
    assert explain_continuity(_model([*local, ["weight", "silu", "basis"]]))["status"] == "unknown"
    assert explain_continuity(_model([*local, ["weight", "mul", "window", "basis"]]))["status"] == "guarded"


def test_fragment_distance_has_its_own_radius():
    opts = dict(mode="precomputed", center="geometric", cutoff=9., min_nodes=2, seed=0)
    model = _pipeline([
        ["basis", "exp_normal", "fragment_distance", dict(cutoff=9., width=8, trainable=True)],
        ["total", "sum_fragment_edges", "basis"],
        ["updated", "add", "x", "total"],
    ], ["updated"], fragments=opts)
    row, = explain_continuity(model)["checks"]
    assert (row["status"], row["graph"], row["cutoff"], row["power"]) == ("guarded", "fragment", 9., 2)


def _attention(post, *, mass=None, eps=1.e-8, gate=None):
    options = dict(normalization="softmax", eps=eps)
    if mass is not None:
        options["null_mass"] = mass
    return _model([
        ["logits", "linear", "rbf", 1],
        *(gate or []),
        ["alpha", "attention", "logits", "gate" if gate else "window", options],
        ["post", "power_window", "bond_length", dict(cutoff=post, power=2)],
        ["weight", "mul", "alpha", "post"],
    ], window_cutoff=3.)


def test_last_active_row_leaves_before_the_graph_edge():
    model = _attention(5.)
    report = explain_continuity(model)
    issues = [row for row in report["checks"] if row["status"] != "guarded"]
    assert [(row["cutoff"], row["reason"]) for row in issues] == [(3., "window_too_wide")]
    coarse, fine = _cross(model, 3.)
    assert fine["max_jump"] > 1.e-3
    assert fine["max_jump"] == pytest.approx(coarse["max_jump"], rel=1.e-5)
    for safe in (_attention(3.), _attention(5., mass=1., eps=0.), _attention(5., mass=1.)):
        assert explain_continuity(safe)["status"] == "guarded"
        assert _cross(safe, 3.)[-1]["max_jump"] < 1.e-10


def test_only_the_affected_rows_need_the_inner_gate():
    model = _pipeline([
        ["logits", "linear", "rbf", 1],
        ["alpha", "attention", "logits", "window", dict(normalization="softmax", eps=1.e-8)],
        ["value", "sender", "x"],
        ["weighted", "mul", "alpha", "value"],
        ["first", "sum_receiver", "weighted"],
        ["updated", "add", "first", "x"],
        ["next_value", "sender", "updated"],
        ["outer", "power_window", "bond_length", dict(cutoff=5., power=2)],
        ["messages", "mul", "outer", "next_value"],
        ["total", "sum_receiver", "messages"],
    ], ["total"], window_cutoff=3.)
    issue, = [r for r in explain_continuity(model)["checks"] if r["status"] != "guarded"]
    assert (issue["output"], issue["cutoff"], issue["reason"]) == ("first", 3., "last_neighbor")


def test_a_matching_post_gate_cannot_protect_a_survivors_denominator():
    model = _attention(3., gate=[["gate", "power_window", "bond_length", dict(cutoff=3., power=1)]])
    assert explain_continuity(model, order=0)["status"] == "guarded"
    issue, = [x for x in explain_continuity(model)["checks"] if x["status"] == "risk"]
    assert (issue["role"], issue["cutoff"], issue["power"]) == ("denominator", 3., 1)
    assert _cross(model, 3.)[-1]["max_dF"] < 1.e-5
    coarse, fine = _cross(model, 3., survivor=True)
    assert fine["max_dF"] > 1.e-3 and fine["max_dF"] == pytest.approx(coarse["max_dF"], rel=.02)


@pytest.mark.parametrize("eps", [0., .25])
def test_epsilon_after_max_subtraction_is_not_null_mass(eps):
    logits = torch.tensor([0.], dtype=torch.double)
    rows = torch.tensor([0])

    def weight(gate, null):
        return segment_softmax(logits, rows, 1, eps=eps, envelope=logits.new_tensor([gate]),
                               null_logit=logits if null else None).item()

    assert weight(1.e-20, False) == pytest.approx(1. / (1. + eps))
    assert weight(0., False) == 0.
    assert weight(1.e-20, True) == pytest.approx(1.e-20 / (1. + eps), abs=1.e-30)


def test_outer_zero_does_not_establish_a_signed_masks_support():
    model = _attention(3., gate=[["gate", "mul", "window", "logits"]])
    report = explain_continuity(model)
    assert report["status"] == "unknown"
    assert any(row["reason"] == "unknown_attention_support" for row in report["checks"])


def _field(width, backend="auto", convention="receiver_i"):
    return _pipeline([
        [["dipole", "potential"], "multipole_field", "v", "x", "field_operator"],
        ["updated", "add", "x", "potential"],
    ], ["updated", "dipole"], edge_convention=convention,
        multipoles=dict(cutoff=8., charges=True, backend=backend, switch_width=width))


@pytest.mark.parametrize("backend,convention", [("dense", "receiver_i"), ("sparse", "swap")])
def test_periodic_field_switch_and_truncated_input(backend, convention):
    def contact(model, external):
        radius = min(external or 8., 8.)
        # The physical contact is across a face, never the zero image.
        path = [[[0., 0., 0.], [24. - radius + h, 0., 0.]] for h in (.5, -.5)]
        result = calibrate_continuity(model, path, atomic_numbers=[6, 8], cell=24. * np.eye(3),
                                      stress=True, order=2, external_cutoff=external)
        obs = result["calibration"]
        assert obs["graph"] == "long" and obs["isolated"] == 1
        assert any(obs["measurements"][0]["shift"])
        assert obs["input_pairs"] == (external or 8.)
        row, = result["checks"]
        assert row["cutoff"] == radius
        return row, obs["summary"][-1]

    model = _field(1., backend, convention)
    for external in (None, 8., 9.):
        row, fine = contact(model, external)
        assert row["status"] == "guarded" and row["power"] == 3
        assert fine["max_jump"] < 1.e-12 and fine["max_dF"] < 1.e-9 and fine["max_dstress"] < 1.e-12
    row, fine = contact(model, 7.5)
    assert row["status"] == "risk" and row["reason"] == "truncated_pair_term"
    assert fine["max_jump"] > 1.e-3 and fine["max_dF"] > 1.e-2 and fine["max_dstress"] > 1.e-6
    row, fine = contact(_field(0., backend, convention), 8.)
    assert row["reason"] == "hard_multipole_cutoff" and fine["max_jump"] > 1.e-3


def test_field_coverage_and_live_kernel_are_required():
    model = _field(1.)
    sample = dict(Ra=[[0., 0., 0.], [5.2, 0., 0.], [0., 6., 0.]], Za=[6, 8, 1])
    assert assess(model, dataset=sample, graph_radius=8.)["status"] == "pass"
    assert assess(model, dataset=sample, graph_radius=7.)["status"] == "review"
    partial = assess(model, dataset=dict(sample, idx_i=[0, 1], idx_j=[1, 0]))
    assert "input_pair_coverage" in partial["missing"]
    assert explain_continuity(model, max_neighbors=1)["status"] == "risk"
    model.embed.geometry.multipoles["switch_width"] = 0.
    row, = explain_continuity(model)["checks"]
    assert row["status"] == "unknown" and row["reason"] == "unverified_multipole_kernel"


def test_input_can_cover_the_field_but_truncate_the_local_graph():
    model = _pipeline([
        [["dipole", "potential"], "multipole_field", "v", "x", "field_operator"],
        ["neighbor", "sender", "x"],
        ["message", "mul", "window", "neighbor"],
        ["total", "sum_receiver", "message"],
        ["combined", "add", "potential", "total"],
        ["updated", "add", "x", "combined"],
    ], ["updated", "dipole"], multipoles=dict(cutoff=3., charges=True, switch_width=1.))
    assert explain_continuity(model)["status"] == "guarded"
    report = explain_continuity(model, external_cutoff=4.)
    issue, = [r for r in report["checks"] if r["status"] != "guarded"]
    assert (issue["graph"], issue["cutoff"], issue["reason"]) == ("short", 4., "window_too_wide")
    assert _cross(model, 4., external=4.)[-1]["max_jump"] > 1.e-3


def test_switched_kernel_has_a_triple_zero_at_the_field_radius():
    from enerzyme.models.mp.nonlocal_.pima import multipole_kernel

    r = torch.tensor([8. - 1.e-3, 8. - 1.e-4, 8., 8. + 1.e-4], dtype=torch.double, requires_grad=True)
    kernel = multipole_kernel(r[:, None] * r.new_tensor([1., 0., 0.]), 8., charges=True, switch_width=1.)
    # Charge, charge–dipole and transverse dipole blocks share the switch.
    for value in (kernel[:, 0, 0], kernel[:, 0, 1], kernel[:, -1, -1]):
        slope, = torch.autograd.grad(value.sum(), r, create_graph=True)
        curvature, = torch.autograd.grad(slope.sum(), r, retain_graph=True)
        for tensor, ratio in zip((value, slope, curvature), (1000., 100., 10.)):
            assert (tensor[2:] == 0.).all()
            assert (tensor[0] / tensor[1]).item() == pytest.approx(ratio, rel=.005)


def test_native_dipole_taper_cannot_clear_short_range_issues():
    params = dict(dim_embedding=16, num_rbf=8, max_Za=100, cutoff_sr=5., cutoff_fn="cosine",
                  cutoff_lr=15., pima_switch_width=1.)
    with torch.random.fork_rng(devices=[]):
        model = build_model("visnet_pima", build_params=params, verbose=0)
    report = explain_continuity(model, order=2)
    long = [r for r in report["checks"] if r["graph"] == "long"]
    assert long and all(r["status"] == "guarded" and r["power"] == 3 for r in long)
    assert any(r["status"] == "risk" and r["graph"] == "short" for r in report["checks"])
