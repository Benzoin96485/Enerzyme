"""Compare static continuity claims to independent two-sided energy and force limits."""

from copy import deepcopy
from pathlib import Path

import pytest
import torch

from enerzyme.certification import certify, load_model
from enerzyme.models.mp.recipe import explain_continuity, load_recipe
from enerzyme.models.presets.recipe import DEFAULT_LAYER_PARAMS


def _recipe(ops, **settings):
    return dict(schema=2, channels=8, num_rbf=4, cutoff=5., edge_convention="receiver_i",
                vectors=False, blocks={"exchange": dict(ops=ops, returns=["out"])},
                schedule=["exchange"]) | settings


def _model(spec):
    return load_model(spec, init_seed=9, dtype=torch.float64).eval()


def _edge(*ops):
    return _model(_recipe([*ops, ["s", "sum_receiver", "weight"],
                           ["g", "mul", "s", "x"], ["out", "add", "x", "g"]]))


def _evaluate(model, radius, survivor):
    # The pair at 1.25 Å keeps the graph nonempty when the third atom leaves.
    x = [0., 1.25, 1.25 + radius] if survivor else [0., radius]
    n = len(x)
    positions = torch.tensor([[a, 0., 0.] for a in x], dtype=torch.float64, requires_grad=True)
    i, j = torch.where(~torch.eye(n, dtype=torch.bool))
    out = model(dict(Ra=positions, Za=torch.tensor([8, 6, 1][:n]), idx_i=i, idx_j=j,
                     N=[n], batch_seg=torch.zeros(n, dtype=torch.long)))
    return out["E"].item(), out["Fa"].detach()


def _gaps(model, radius, *, survivor=False):
    def gap(h):
        left, fl = _evaluate(model, radius - h, survivor)
        right, fr = _evaluate(model, radius + h, survivor)
        return abs(right - left), (fr - fl).abs().max().item()

    # These two spacings still resolve a positive interior cosine in FP64.
    return gap(1.e-3), gap(1.e-5)


def _jump(coarse, fine):
    assert fine > 1.e-6
    assert fine == pytest.approx(coarse, rel=.02)


def _closes(coarse, fine):
    assert fine <= .025 * coarse + 1.e-11


@pytest.mark.parametrize("memory,identical", [(False, False), (True, False), (False, True)])
def test_selector_after_reduction_and_through_tied_calls(memory, identical):
    ops = [["s", "sum_receiver", "window"], ["n", "scale", "previous" if memory else "s", -1.]]
    if not identical:
        ops.append(["neg", "scale", "x", -1.])
    spec = _recipe([*ops,
                    ["choice", "where_lt", "n", "x", "x" if identical else "neg", 0.],
                    ["g", "mul", "s", "x"], ["out", "add", "choice", "g"]])
    if memory:
        # The first predicate is constant. Only the second call reads a live sum.
        spec["state"] = {"previous": dict(domain="node", irrep="0e", width=1)}
        spec["blocks"]["exchange"]["returns"] = dict(x="out", previous="s")
        assert explain_continuity(_model(spec))["status"] == "guarded"
        spec["schedule"].append("exchange")
    model = _model(spec)
    proof = certify(model, symmetry="E(3)", permutation=True, gradient_consistency=True, verify_rewrites=True)
    assert proof.status == "certified"
    (e0, f0), (e1, f1) = _gaps(model, 5., survivor=True)
    if identical:
        _closes(e0, e1)
        _closes(f0, f1)
        assert explain_continuity(model)["status"] == "guarded"
    else:
        _jump(e0, e1)
        assert explain_continuity(model, order=0)["status"] == "risk"
        assert explain_continuity(model)["status"] == "risk"


def test_distinct_arms_match_through_force_but_not_hessian():
    model = _model(_recipe([
        ["s", "sum_receiver", "window"], ["n", "scale", "s", -1.],
        ["g", "mul", "s", "x"], ["inside", "add", "x", "g"],
        ["out", "where_lt", "n", "inside", "x", 0.],
    ]))
    (e0, f0), (e1, f1) = _gaps(model, 5.)
    _closes(e0, e1)
    _closes(f0, f1)
    # The dimer is force-free outside. The inner force divided by its
    # distance to the switch tends to a nonzero one-sided curvature.
    _jump(f0 / 1.e-3, f1 / 1.e-5)
    assert explain_continuity(model, order=0)["status"] == "guarded"
    assert explain_continuity(model, order=1)["status"] == "guarded"
    assert explain_continuity(model, order=2)["status"] == "risk"


def test_chemical_routing_does_not_change_with_positions():
    spec = load_recipe(Path(__file__).resolve().parents[2] / "enerzyme/config/recipes/pair_response.yaml")
    # The shipped unwindowed Gaussian survives the edge deletion. Protect the
    # message alone and keep the same routing and the two distinct branches.
    assert explain_continuity(_model(spec))["status"] == "risk"
    ops = spec["blocks"]["exchange"]["ops"]
    pos = next(i for i, op in enumerate(ops) if op[0] == "message")
    ops[pos][0] = "ungated"
    ops.insert(pos + 1, ["message", "mul", "ungated", "window"])
    model = _model(spec)
    (e0, f0), (e1, f1) = _gaps(model, 5., survivor=True)
    _closes(e0, e1)
    _closes(f0, f1)
    assert explain_continuity(model)["status"] == "guarded"


@pytest.mark.parametrize("offset,power,order", [(5., 2, -1), (5., 3, 0), (5., 4, 1), (6., 2, 1)])
def test_inverse_powers_spend_the_window_order(offset, power, order):
    # The weight is (1-r/5)^power / (offset-r)^2. At offset=5 and
    # power=2 it is exactly 1/25 on all interior rows. At 6 the denominator
    # has a uniform positive lower bound and preserves the full order.
    model = _edge(
        ["neg", "scale", "bond_length", -1.],
        ["inverse", "rsqrt_offset", "neg", offset],
        ["square", "mul", "inverse", "inverse"],
        ["fourth", "mul", "square", "square"],
        ["gate", "power_window", "bond_length", dict(cutoff=5., power=power)],
        ["weight", "mul", "gate", "fourth"],
    )
    (e0, f0), (e1, f1) = _gaps(model, 5., survivor=True)
    if order < 0:
        _jump(e0, e1)
    else:
        _closes(e0, e1)
        (_jump if order == 0 else _closes)(f0, f1)
    for k in (0, 1, 2):
        assert explain_continuity(model, order=k)["status"] == ("guarded" if k <= order else "risk")


@pytest.mark.parametrize("kind", ["distance_divide", "divide_offset"])
def test_interior_pole_is_reachable_even_with_a_positive_offset(kind):
    model = _edge(["neg", "scale", "bond_length", -1.], ["weight", kind, "window", "neg", 3.])
    (coarse, _), (fine, _) = _gaps(model, 3.)
    assert fine > 10 * coarse
    assert explain_continuity(model, order=0)["status"] == "risk"


def _bessel():
    spec = _recipe([["project", "linear_no_bias", "rbf", "C"],
                    ["s", "sum_receiver", "project"], ["out", "add", "s", "x"]])
    layers = deepcopy(DEFAULT_LAYER_PARAMS)
    layers[1] = dict(name="SphericalBesselRBF", params=dict(max_l=1, cutoff_sr=3.))
    params = dict(dim_embedding=8, num_rbf=4, max_Za=94, cutoff_sr=5., recipe=spec)
    ff = dict(architecture="recipe", layers=layers, build_params=params)
    return _model({"Modelhub": {"internal_FFs": {"FF01": ff}}})


@pytest.mark.parametrize("basis", ["bessel", "power_window", "windowed_sine"])
def test_inner_radial_clip_inside_an_unchanged_graph(basis):
    if basis == "bessel":
        model = _bessel()
    else:
        options = {"modes": 1} if basis == "windowed_sine" else {"power": 1}
        model = _edge(["weight", basis, "bond_length", dict(cutoff=3., **options)])
    (e0, f0), (e1, f1) = _gaps(model, 3., survivor=True)
    _closes(e0, e1)
    if basis == "windowed_sine":
        _closes(f0, f1)
        assert explain_continuity(model, order=2)["status"] == "guarded"
    else:
        _jump(f0, f1)
    for order in (0, 1):
        result = explain_continuity(model, order=order)
        expected = "guarded" if order == 0 or basis == "windowed_sine" else "risk"
        assert result["status"] == expected
        assert any(row["cutoff"] == 3. and row["status"] == expected for row in result["checks"])


def test_receiver_floor_is_a_scalar_threshold():
    # Only for a single incoming cosine is the threshold 0.5 reached at 2.5 Å.
    model = _edge(["weight", "normalize_receiver", "window", .5])
    (e0, f0), (e1, f1) = _gaps(model, 2.5)
    _closes(e0, e1)
    _jump(f0, f1)
    assert explain_continuity(model, order=0)["status"] == "guarded"
    result = explain_continuity(model, order=1)
    assert result["status"] == "risk"
    assert not any(item["cutoff"] == .5 for item in result["checks"])


@pytest.mark.parametrize("skip", [True, False])
def test_divide_guard_reads_the_whole_call_row_count(skip):
    model = _model(_recipe([
        ["s", "sum_receiver", "window"], ["g", "mul", "s", "x"], ["state", "add", "x", "g"],
        ["out", "divide", "state", dict(value=2., trainable=False, skip_empty=skip)],
    ]))
    (e0, _), (e1, _) = _gaps(model, 5., survivor=True)
    _closes(e0, e1)  # One receiver loses its last neighbor, but a pair remains.
    (e0, _), (e1, _) = _gaps(model, 5.)
    (_jump if skip else _closes)(e0, e1)
    assert explain_continuity(model)["status"] == ("risk" if skip else "guarded")


@pytest.mark.parametrize("null_mass", [False, True])
def test_last_softmax_neighbor_requires_a_true_null_mass(null_mass):
    options = dict(normalization="softmax", eps=0. if null_mass else 1.e-8)
    if null_mass:
        options["null_mass"] = 1.
    model = _edge(["weight", "attention", "bond_length", "window", options])
    (e0, _), (e1, _) = _gaps(model, 5., survivor=True)
    (_closes if null_mass else _jump)(e0, e1)
    assert explain_continuity(model)["status"] == ("guarded" if null_mass else "risk")


@pytest.mark.parametrize("learned", [False, True])
def test_matching_empty_branch_does_not_discharge_a_learned_denominator(learned):
    model = _model(_recipe([
        ["src", "sender", "x"], ["message", "mul", "window", "src"],
        ["g", "sum_receiver", "message"],
        ["out", "divide", "g", dict(value=2., trainable=learned, skip_empty=True)],
    ]))
    # This initialization has a positive denominator and matching limits. A
    # learned unconstrained scalar has no structural nonzero bound, though.
    (e0, f0), (e1, f1) = _gaps(model, 5.)
    _closes(e0, e1)
    _closes(f0, f1)
    assert explain_continuity(model)["status"] == ("unknown" if learned else "guarded")


def test_predicate_gap_through_post_gate_and_energy_readout():
    # The gate is applied *after* the discontinuous selection. It is zero
    # specifically where the receiver loses its last active neighbor.
    model = _model(_recipe([
        ["s", "sum_receiver", "window"],
        ["n", "scale", "s", -1.],
        ["neg", "scale", "x", -1.],
        ["choice", "where_lt", "n", "x", "neg", 0.],
        ["delta", "mul", "choice", "s"],
        ["out", "add", "x", "delta"],
    ]))
    first = explain_continuity(model)
    assert first["status"] == "guarded"
    second = explain_continuity(model, order=2)
    row, = [item for item in second["checks"] if item.get("operation") == "where_lt"]
    assert row["status"] == "risk"
    assert row["condition"]["kind"] == "predicate" and row["power"] == 2
    assert row["trace"][:3] == ["0.exchange.choice", "0.exchange.delta", "0.exchange.out"]
    assert row["trace"][-1].endswith(".E")
    assert row["target"] == "E" and second["boundary_scope"] == "E"


def test_comparison_at_inner_radius_and_fixed_selector():
    spec = _recipe([
        ["src", "sender", "x"],
        ["neg", "scale", "src", -1.],
        ["choice", "where_lt", "bond_length", "src", "neg", 3.],
        ["msg", "mul", "window", "choice"],
        ["node", "sum_receiver", "msg"],
        ["out", "add", "x", "node"],
    ])
    model = _model(spec)
    a, b = _gaps(model, 3.)
    _jump(a[0], b[0])
    row, = [r for r in explain_continuity(model, order=0)["checks"] if r["status"] == "risk"]
    assert row["cutoff"] == 3. and row["condition"]["threshold"] == 3.
    spec["blocks"]["exchange"]["ops"][2][-1] = 6.
    assert explain_continuity(_model(spec))["status"] == "guarded"


def test_only_layout_uses_the_unwindowed_sum():
    model = _model(_recipe([
        ["unit", "ones_like", "bond_length"],
        ["degree", "sum_receiver", "unit"],
        ["template", "ones_like", "degree"],
        ["s", "sum_receiver", "window"],
        ["node", "add", "template", "s"],
        ["out", "mul", "node", "x"],
    ]))
    result = explain_continuity(model)
    assert result["status"] == "guarded"
    assert all(r.get("output") != "degree" for r in result["checks"])


@pytest.mark.parametrize("kind", ["abs", "relu"])
def test_nonsmooth_node_update_is_an_open_force_condition(kind):
    model = _model(_recipe([
        ["s", "sum_receiver", "window"],
        ["f", "linear", "s", "C"],
        ["out", kind, "f"],
    ]))
    assert explain_continuity(model, order=0)["status"] == "guarded"
    assert explain_continuity(model)["status"] == "unknown"



@pytest.mark.parametrize("offset", [5., 6.])
def test_positive_null_mass_still_needs_bounded_logits(offset):
    # exp(1/sqrt(t)) t^2 diverges. Its normalized weight tends to 1
    # independently of the finite positive null mass.
    model = _edge(
        ["neg", "scale", "bond_length", -1.],
        ["score", "rsqrt_offset", "neg", offset],
        ["weight", "attention", "score", "window", dict(normalization="softmax", null_mass=1., eps=0.)],
    )
    report = explain_continuity(model)
    if offset == 5.:
        assert report["status"] == "unknown"
        assert any(c["reason"] == "unbounded_logit" for c in report["checks"])
    else:
        assert report["status"] == "guarded"
    (e0, _), (e1, _) = _gaps(model, 5.)
    (_jump if offset == 5. else _closes)(e0, e1)


@pytest.mark.parametrize(("name", "kind", "operation"), [
    ("grace_fs", "fractional", "GRACEEnergyReadout"),
    ("tensornet2", "fallback", "equilibrate_charge"),
])
def test_energy_reachable_switches_outside_the_edge_sum(name, kind, operation):
    path = Path(__file__).resolve().parents[2] / "enerzyme/config" / f"recipe_{name}.yaml"
    result = explain_continuity(load_model(path, init_seed=105).eval(), order=0)
    witness = next(r for r in result["checks"] if r.get("condition", {}).get("kind") == kind)
    assert result["status"] == witness["status"] == "risk"
    assert witness["operation"] == operation and witness["power"] == 0
    assert witness["graph"] == "scalar" and witness["cutoff"] is None
    assert witness["trace"][-1].endswith(".E")
    if kind == "fractional":
        assert witness["value"].startswith("post_sequence[")
        assert witness["floor"] > 0 and min(witness["exponents"]) < 1
    else:
        assert "Core.charge_channels" in witness["trace"]
        assert any(v.endswith(".E_coul_a") for v in witness["trace"])


@pytest.mark.parametrize(("name", "condition"), [
    ("alignment_attention", "extremum"),
    ("moment_normalization", "kink"),
])
def test_unresolved_derivatives_do_not_invalidate_value_matching(name, condition):
    path = Path(__file__).resolve().parents[2] / "enerzyme/config/recipes" / f"{name}.yaml"
    spec = load_recipe(path)
    assert explain_continuity(spec, order=0)["status"] == "guarded"
    force = explain_continuity(spec)
    assert force["status"] == "unknown"
    assert any(c.get("condition", {}).get("kind") == condition and c["status"] == "unknown"
               for c in force["checks"])


@pytest.mark.parametrize("order", [2, 3])
def test_shifted_smoothstep_inside_a_larger_list(order):
    model = _edge(["weight", "switch_window", "bond_length", dict(width=1., cutoff=3., order=order)])
    report = explain_continuity(model, order=2)
    assert report["status"] == "guarded"
    inner, = [c for c in report["checks"] if c["cutoff"] == 3.]
    assert inner["power"] == order + 1 and inner["clip"]["operation"] == "switch_window"
    for radius in (2., 3.):
        (e0, f0), (e1, f1) = _gaps(model, radius)
        _closes(e0, e1)
        _closes(f0, f1)
