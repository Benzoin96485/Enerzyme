"""A vanishing factor must protect the actual radius and the actual active rows."""

from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from enerzyme.certification import load_model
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


def _layers(name):
    path = Path(__file__).resolve().parents[2] / "enerzyme" / "config" / f"{name}_layers_example.yaml"
    raw = yaml.safe_load(path.read_text())
    return raw, raw["Modelhub"]["internal_FFs"]["FF01"]


@pytest.mark.parametrize("backend", ["native", "recipe"])
def test_named_vector_gate_follows_the_range_layer(backend):
    raw, ff = _layers("painn")
    params = ff["build_params"]
    radius = params["cutoff_sr"]
    params.update(cuton=radius - .1, cutoff_fn="exponential")
    model = load_model(raw, init_seed=112, dtype=torch.double, block_backend=backend)
    report = explain_continuity(model)
    assert report["status"] == "risk"
    assert any(c["reason"] == "nonzero_window" for c in report["checks"])
    assert "continuity" in assess(model)["review"]
    assert _cross(model, radius)[-1]["max_dF"] > 1.e-4


@pytest.mark.parametrize("backend", ["native", "recipe"])
def test_absent_upstream_window_does_not_create_a_standalone_taper(backend):
    raw, ff = _layers("tace")
    ff["build_params"]["cutoff_fn"] = None
    for layer in ff["layers"]:
        if layer["name"] == "BesselRBF":
            layer.setdefault("params", {})["apply_cutoff_fn"] = False
        if layer["name"] == "Core":
            layer.setdefault("params", {})["radial_bias"] = True
    model = load_model(raw, init_seed=112, dtype=torch.double, block_backend=backend)
    assert explain_continuity(model)["status"] == "risk"
    assert "continuity" in assess(model)["review"]
    assert _cross(model, ff["build_params"]["cutoff_sr"])[-1]["max_jump"] > 1.e-6


@pytest.mark.parametrize("backend", ["native", "recipe"])
def test_same_module_class_cannot_hide_a_changed_boundary(backend):
    model = load_model("schnet", init_seed=112, dtype=torch.double, block_backend=backend)
    assert explain_continuity(model)["status"] == "guarded"
    radius = model.embed.envelope.cutoff
    if backend == "native":
        model.blocks[0].message.edge_envelope = False
    else:
        model.embed.envelope.cutoff *= 2
    report = explain_continuity(model, suggest=True)
    assert report["status"] == "unknown" and report["design"]["candidate"] is None
    assert report["checks"][0]["reason"] == "live_recipe_mismatch"
    assert report["checks"][0]["cutoff"] == radius
    assert "continuity" in assess(model)["review"]
    assert _cross(model, radius)[-1]["max_jump"] > 1.e-4


@pytest.mark.parametrize("name", ["m3gnet_mp", "equflashv2", "dpa4c", "nequip"])
def test_named_checks_read_live_projections_activations_and_inner_radii(name):
    raw, ff = _layers(name)
    model = load_model(raw, init_seed=112, dtype=torch.double)
    assert explain_continuity(model)["status"] == "guarded"
    if name == "m3gnet_mp":
        layer = model.blocks[0].node_weight
        assert layer.bias is None
        layer.bias = torch.nn.Parameter(layer.weight.new_ones(layer.out_features))
    elif name == "equflashv2":
        model.blocks[0].interaction.conv.radial.net[0].act.f = torch.sigmoid
    elif name == "dpa4c":
        radial = next(m.radial_basis for m in model.pre_sequence if hasattr(m, "radial_basis"))
        radial.envelope.rcut *= 2
    else:
        layer = next(m for m in model.pre_sequence if getattr(m, "flavor", None) == "nequip")
        layer.envelope.cutoff *= 2
    report = explain_continuity(model)
    assert "continuity" in assess(model)["review"]
    fine = _cross(model, ff["build_params"]["cutoff_sr"])[-1]
    if name == "nequip":
        assert any(c["reason"] == "window_too_wide" for c in report["checks"])
        assert fine["max_dF"] > 1.e-4
    else:
        assert report["status"] == "unknown"
        assert fine["max_jump"] > 1.e-5


def test_trainable_even_scalar_offset_reopens_a_closed_gate():
    def case(bias):
        return _model([["packed", "irreps_linear", "window", dict(out="8x0e", bias=bias)],
                       ["weight", "irreps_unpack", "packed"]])

    assert explain_continuity(case(False))["status"] == "guarded"
    model = case(True)
    bias = model.blocks[0].fn.op_packed.bias
    assert not bias.count_nonzero()
    report = assess(model)
    assert "continuity" in report["review"]
    assert report["continuity"]["issues"][0]["witness"]["reason"] == "affine_bias"
    with torch.no_grad():
        bias.fill_(.2)
    coarse, fine = _cross(model, 5., survivor=True)
    assert fine["max_jump"] > 1.e-4
    assert fine["max_jump"] == pytest.approx(coarse["max_jump"], rel=1.e-5)


def test_skipped_divisor_needs_a_vanishing_input_when_the_last_edge_leaves():
    def case(key, skip):
        residual = [["state", "add", "x", "pooled"]] if key == "state" else []
        return _pipeline([
            ["weight", "linear", "rbf", 8], ["edge", "mul", "weight", "window"],
            ["pooled", "sum_receiver", "edge"], *residual,
            ["normalized", "divide", key, dict(value=2., trainable=False, skip_empty=skip)],
        ], ["normalized"])

    changed = case("state", True)
    issue = assess(changed)["continuity"]["issues"][0]
    assert issue["witness"]["reason"] == "empty_graph_branch"
    assert _cross(changed, 5.)[-1]["max_jump"] > 1.e-4
    for smooth in (case("pooled", True), case("state", False)):
        assert explain_continuity(smooth)["status"] == "guarded"
        assert _cross(smooth, 5.)[-1]["max_jump"] < 1.e-9


def test_reused_block_must_match_the_assumed_window_and_schedule():
    from enerzyme.models.mp.basis.envelope import Envelope

    ops = [["raw", "linear", "rbf", 8], ["weight", "mul", "raw", "window"]]
    model = _model(ops)
    assert explain_continuity(model)["status"] == "guarded"
    other = _model(ops)
    other.blocks[0].window = Envelope("cosine", 7.)
    model.blocks[0] = other.blocks[0]
    report = explain_continuity(model, suggest=True)
    assert report["status"] == "unknown" and report["design"]["candidate"] is None
    assert report["checks"][0]["reason"] == "live_recipe_mismatch"
    assert "continuity" in assess(model)["review"]
    assert _cross(model, 5., survivor=True)[-1]["max_jump"] > 1.e-4
    model.blocks[0].window = Envelope("cosine", 5.)
    assert explain_continuity(model)["status"] == "guarded"
    model.blocks[0].cutoff = 4.
    assert explain_continuity(model)["status"] == "unknown"


def test_edited_source_or_block_cannot_certify_a_different_reduction():
    safe = _model([["raw", "linear", "rbf", 8], ["weight", "mul", "raw", "window"]])
    unsafe = _model([["weight", "linear", "rbf", 8]])
    unsafe.recipe_spec = safe.recipe_spec
    safe.blocks[0] = unsafe.blocks[0]
    for model in (unsafe, safe):
        report = explain_continuity(model)
        assert report["status"] == "unknown" and report["checks"][0]["path"] == ["exchange", "program"]
        assert _cross(model, 5., survivor=True)[-1]["max_jump"] > 1.e-4


def test_clipped_input_inside_an_unchanged_list_has_its_own_probe_radius():
    from enerzyme.models.presets.recipe import pipeline_layers

    source = Path(__file__).resolve().parents[2] / "example/compiler/first_network.yaml"
    spec = dict(yaml.safe_load(source.read_text()), schema=2, window_input="edge_envelope_weight")
    params = dict(dim_embedding=8, num_rbf=4, max_Za=94, cutoff_sr=5., recipe=spec)

    def build(kind):
        layers = pipeline_layers(params)
        layers.insert(1, dict(name="EdgeEnvelope", params=dict(kind=kind, cutoff_sr=3., cuton=2.9)))
        ff = dict(architecture="recipe", layers=layers, build_params=params)
        return load_model({"Modelhub": {"internal_FFs": {"FF01": ff}}}, init_seed=11, dtype=torch.double).eval()

    hard, smooth = build("exponential"), build("cosine")
    issue, = assess(hard)["continuity"]["issues"]
    assert issue["action"] == "inspect_window" and "outer list fixed" in issue["advice"]
    witness = issue["witness"]
    assert (witness["role"], witness["reason"], witness["cutoff"]) == ("inner_window", "nonzero_window", 3.)
    assert witness["path"] == ["window", "weight", "message", "total"]
    assert explain_continuity(hard, order=0)["status"] == "risk"
    assert explain_continuity(smooth)["status"] == "guarded"
    assert explain_continuity(smooth, order=2)["status"] == "risk"
    assert _cross(hard, 3., survivor=True)[-1]["max_jump"] > .01
    assert _cross(hard, 5., survivor=True)[-1]["max_jump"] < 1.e-10
    assert _cross(smooth, 3., survivor=True)[-1]["max_jump"] < 1.e-9


def test_only_live_clips_contribute_to_the_inner_message_order():
    clip = ["gate", "power_window", "bond_length", dict(cutoff=3., power=1)]
    risk = _model([clip, ["weight", "mul", "gate", "window"]])
    assert explain_continuity(risk, order=0)["status"] == "guarded"
    issue, = [r for r in explain_continuity(risk)["checks"] if r["status"] == "risk"]
    assert (issue["role"], issue["cutoff"], issue["power"]) == ("inner_window", 3., 1)
    assert _cross(risk, 3.)[-1]["max_dF"] > 1.e-4
    protected = _model([clip, ["weight", "mul", "gate", "gate"]])
    assert explain_continuity(protected)["status"] == "guarded"
    assert explain_continuity(protected, order=2)["status"] == "risk"
    assert _cross(protected, 3.)[-1]["max_dF"] < 1.e-5
    dead = _model([["weight", "power_window", "bond_length", dict(cutoff=5., power=2)]], window_cutoff=3.)
    assert {row["cutoff"] for row in explain_continuity(dead)["checks"]} == {5.}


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


@pytest.mark.parametrize("radius", [7., 9.])
def test_fragment_distance_has_its_own_radius(radius):
    opts = dict(mode="precomputed", center="geometric", cutoff=9., min_nodes=2, seed=0)
    model = _pipeline([
        ["basis", "exp_normal", "fragment_distance", dict(cutoff=radius, width=8, trainable=True)],
        ["total", "sum_fragment_edges", "basis"],
        ["updated", "add", "x", "total"],
    ], ["updated"], fragments=opts)
    checks = explain_continuity(model)["checks"]
    assert {r["cutoff"] for r in checks} == {9., radius}
    assert all(r["status"] == "guarded" and r["graph"] == "fragment" for r in checks)
    issue, = [r for r in explain_continuity(model, order=2)["checks"] if r["status"] == "risk"]
    assert (issue["graph"], issue["cutoff"], issue["power"]) == ("fragment", radius, 2)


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


@pytest.mark.parametrize("basis, params", [
    ("PairGaussianRBFLayer", dict(max_Za=94)),
    ("SpeciesGaussianRBFLayer", dict(max_Za=94)),
    ("BesselRBFLayer", dict(flavor="painn")),
])
def test_last_active_radial_writer_owns_the_gate(basis, params):
    from enerzyme.models import layers as L

    model = _model([["weight", "linear_no_bias", "rbf", 8]])
    model.pre_sequence[2] = L.GaussianRBFLayer(4, 5., cutoff_fn="cosine").double()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(11)
        raw = getattr(L, basis)(num_rbf=4, cutoff_sr=5., **params).double().eval()
    model.pre_sequence.insert(3, raw)
    report = assess(model)
    assert "continuity" in report["review"]
    coarse, fine = _cross(model, 5., survivor=True)
    if basis == "BesselRBFLayer":
        assert report["continuity"]["status"] == "unknown"
        assert fine["max_dF"] > 1.e-4
    else:
        assert report["continuity"]["issues"][0]["witness"]["reason"] == "nonzero_radial"
        assert fine["max_jump"] > 1.e-4
        assert fine["max_jump"] == pytest.approx(coarse["max_jump"], rel=1.e-4)

    raw.train_only = True
    assert explain_continuity(model)["status"] == "guarded"
    raw.train_only = False
    raw.reset_field_name(rbf="raw")
    assert explain_continuity(model)["status"] == "guarded"
    model._name_mapping["rbf"] = "raw"
    assert explain_continuity(model)["status"] == report["continuity"]["status"]
    window = L.RadialWindowLayer(5.).double()
    window.reset_field_name(rbf="raw")
    model.pre_sequence.insert(4, window)
    assert explain_continuity(model)["status"] == "guarded"
    assert _cross(model, 5., survivor=True)[-1]["max_jump"] < 1.e-9


def test_radial_cutoff_binding_uses_the_selected_field():
    from enerzyme.models.layers import GaussianRBFLayer
    from enerzyme.models.mp.basis.envelope import cosine_transition

    model = _model([["weight", "linear_no_bias", "rbf", 8]])
    model.pre_sequence[1].cutoff_fn = cosine_transition
    basis = GaussianRBFLayer(4, 8., cutoff_fn="cosine").double()
    model.pre_sequence[2] = basis
    assert explain_continuity(model)["status"] == "guarded"
    basis.reset_field_name(cutoff_values_sr="other")
    assert explain_continuity(model)["checks"][0]["reason"] == "window_too_wide"
    assert _cross(model, 5., survivor=True)[-1]["max_jump"] > 1.e-4


def _periodic_input(side, radius, **sample):
    from enerzyme.data.neighbor_list import cutoff_neighbor_list

    cell = np.eye(3) * side
    i, j, offsets = cutoff_neighbor_list(sample["Ra"], radius, cell, True)
    return dict(sample, idx_i=i, idx_j=j, offsets=offsets, cell=cell)


@pytest.mark.parametrize("stress", [False, True])
def test_periodic_pair_coverage_survives_independent_embedding(stress):
    from enerzyme.certification import molecular_graph
    from enerzyme.models.mp.fusion import direct_range

    model = _model([["raw", "linear", "rbf", 8], ["weight", "mul", "raw", "window"]])
    # Only move the atom embedding. Rewrites must still require the original order.
    pre = model.pre_sequence
    pre.insert(1, pre.pop(3))
    assert direct_range(model) is None
    sample = dict(Za=[8, 1, 1], Ra=[[0., 0., 0.], [1., 0., 0.], [.25, .75, 0.]])
    raw = dict(sample, cell=5. * np.eye(3))
    assert assess(model, dataset=raw, graph_radius=5., stress=stress)["status"] == "pass"
    good = _periodic_input(5., 5.1, **sample)
    bad = dict(molecular_graph(sample), cell=good["cell"])
    report = assess(model, dataset=[good, bad], all_frames=True, control_indices=[0], stress=stress)
    assert report["sample"]["short_pair_issue"]["frame"] == 1
    assert "input_pair_coverage" in report["missing"]
    if not stress:
        with pytest.raises(ValueError, match="graph_radius"):
            assess(model, dataset=raw)
        good.pop("cell")
        report = assess(model, dataset=good)
        assert "input_pair_coverage" in report["missing"] and "symmetry_E" in report["metrics"]


@pytest.mark.parametrize("backend", ["dense", "sparse"])
def test_periodic_multipole_mask_and_multiplicity(backend):
    from enerzyme.certification import molecular_graph

    model = _field(1., backend)
    sample = dict(Za=[8, 1, 1], Ra=[[0., 0., 0.], [1., 0., 0.], [.25, .75, 0.]])
    good = _periodic_input(7., 8.5, **sample)  # includes skin, exactly 8 and self images
    short = dict(molecular_graph(sample), cell=good["cell"])
    one = np.flatnonzero(good["idx_i"] == good["idx_j"])[0]
    wrong = good["offsets"].copy()
    wrong[one] *= -1   # same endpoints and count, duplicate one real interaction
    for bad in (short, dict(good, offsets=wrong)):
        report = assess(model, dataset=bad, stress=True)
        assert "input_pair_coverage" in report["missing"]
        assert report["sample"]["short_pair_issue"]["cutoff"] == 8.
    # Zero displacements and exact-boundary rows vanish. Keep one direction at 8.
    i, j, shifts = (good[key] for key in ("idx_i", "idx_j", "offsets"))
    x = np.asarray(sample["Ra"])
    keep = np.linalg.norm(x[j] - x[i] + shifts, axis=1) != 8.
    keep[np.flatnonzero(~keep)[0]] = True
    padded = dict(good, idx_i=np.r_[i[keep], 1], idx_j=np.r_[j[keep], 1],
                  offsets=np.vstack([shifts[keep], [0., 0., 0.]]))
    assert assess(model, dataset=padded, stress=True)["status"] == "pass"
    raw = dict(sample, cell=good["cell"])
    for radius in (5., 7.99, 8.):
        report = assess(model, dataset=raw, graph_radius=radius)
        assert ("input_pair_coverage" in report["missing"]) == (radius < 8.)


def test_periodic_metadata_protects_ef_comparisons():
    from enerzyme.diagnostics import compare_assessments

    model = _field(1.)
    sample = dict(Za=[8, 1, 1], Ra=[[0., 0., 0.], [1., 0., 0.], [.25, .75, 0.]])
    graph = _periodic_input(16., 8., **sample)
    first = assess(model, dataset=graph)
    for change in (dict(cell=np.eye(3) * 20.), dict(pbc=[True, False, True])):
        second = assess(model, dataset=dict(graph, **change))
        assert second["sample"]["graphs_sha256"] == first["sample"]["graphs_sha256"]
        with pytest.raises(ValueError, match="periodic_cells_sha256"):
            compare_assessments(first, second)


def test_periodic_ewald_real_space_only():
    from example.compiler.verify_periodic import model_with_ewald, periodic_batch

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(105)
        model = model_with_ewald(False).eval()
    graph = periodic_batch()
    full = assess(model, dataset=graph, stress=True)
    assert "input_pair_coverage" not in full["missing"] and "continuity" in full["review"]
    v = graph["Ra"][graph["idx_j"]] - graph["Ra"][graph["idx_i"]] + graph["offsets"]
    keep = v.norm(dim=1) < 3.15
    short = dict(graph, **{key: graph[key][keep] for key in ("idx_i", "idx_j", "offsets")})
    report = assess(model, dataset=short, stress=True)
    assert report["sample"]["short_pair_issue"]["cutoff"] == 4.4


def test_molecular_all_pairs_do_not_prove_unbounded_periodic_coverage():
    from enerzyme.certification import load_model, molecular_graph

    net = load_model("schnet", block_backend="recipe", init_seed=105, dtype=torch.double)
    graph = molecular_graph(dict(Za=[8, 1, 1], Ra=[[0., 0., 0.], [1., 0., 0.], [.25, .75, 0.]]))
    full = dict(graph, cell=np.eye(3) * 17.)
    report = assess(net, dataset=full)
    assert "input_pair_coverage" in report["missing"]
    assert report["sample"]["short_pair_issue"]["cutoff"] is None
    assert "input_pair_coverage" not in assess(net, dataset=dict(full, pbc=False))["missing"]


@pytest.mark.parametrize("stress", [True, False])
def test_reimaged_triclinic_pairs_keep_multiplicity(stress):
    from enerzyme.data.neighbor_list import cutoff_neighbor_list

    model = _field(1., "sparse")
    cell = np.array([[3.31, 0., 0.], [1.05, 3.72, 0.], [.29, -.53, 3.45]])
    if not stress:
        cell[2] = 0.  # a slab with no third lattice vector
    pbc = [True, True, stress]
    xyz = np.array([[.11, .17, .09], [.36, .3, .08], [.71, .41, .64]]) @ cell
    i, j, shifts = cutoff_neighbor_list(xyz, 8., cell, pbc)
    shift = cell[0] + cell[1]
    xyz[1] += shift
    incident = (i == 1).astype(int) - (j == 1).astype(int)
    shifts += incident[:, None] * shift
    sample = dict(Za=[8, 1, 6], Ra=xyz, cell=cell, pbc=pbc, idx_i=i, idx_j=j, offsets=shifts)
    assert assess(model, dataset=sample, stress=stress)["status"] == "pass"
    shifts[0, 0] += 1e-10  # a real Cartesian error, not roundoff from the two sums
    assert "input_pair_coverage" in assess(model, dataset=sample, stress=stress)["missing"]
