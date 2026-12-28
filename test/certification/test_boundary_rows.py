"""A zero on the switching atom is not a zero on all adjacent atoms."""

import pytest

from enerzyme import assess
from enerzyme.models.mp.recipe import explain_continuity
from .test_boundary_limits import _closes, _gaps, _jump, _model, _recipe


def _selector():
    return [
        ["short", "power_window", "bond_length", dict(cutoff=3., power=2)],
        ["s", "sum_receiver", "short"], ["test", "scale", "s", -1.],
        ["neg", "scale", "x", -1.], ["choice", "where_lt", "test", "x", "neg", 0.],
    ]


def _check(model, matched):
    report = explain_continuity(model)
    branch, = [c for c in report["checks"] if c.get("operation") == "where_lt"]
    assert branch["cutoff"] == 3. and branch["trace"][-1].endswith(".E")
    assert branch["power"] == (2 if matched else 0)
    expected = "guarded" if matched else "risk"
    assert branch["status"] == report["status"] == expected
    assert explain_continuity(model, order=0)["status"] == expected
    assert explain_continuity(model, order=2)["status"] == "risk"
    assert assess(model)["status"] == ("pass" if matched else "review")
    # The carbon still sees its 1.25 Å neighbor when hydrogen loses its
    # last short-range neighbor. The 5 Å graph stays unchanged.
    (e0, f0), (e1, f1) = _gaps(model, 3., survivor=True)
    check = _closes if matched else _jump
    check(e0, e1)
    check(f0, f1)
    return branch


@pytest.mark.parametrize("read,pool,reverse,matched", [
    ("sender", "sum_receiver", False, False),
    ("receiver", "sum_receiver", False, True),
    ("sender", "sum_sender", False, True),
    ("receiver", "sum_sender", False, False),
    ("sender", "sum_receiver", True, True),
    ("receiver", "sum_receiver", True, False),
    ("sender", "index_add_receiver", False, False),
])
def test_gate_after_aggregation(read, pool, reverse, matched):
    ops = _selector() + [["src", read, "choice"]]
    if reverse:
        ops += [["rev", "edge_reverse", "src"]]
    model = _model(_recipe(ops + [
        ["msg", "mul", ops[-1][0], "window"], ["total", pool, "msg"],
        ["g", "mul", "total", "s"], ["out", "add", "x", "g"],
    ]))
    branch = _check(model, matched)
    gate, = branch["row_gates"]
    assert gate["change_row"] == ("same" if matched else "mixed")
    assert gate["credit"] == (2 if matched else 0)


@pytest.mark.parametrize("read,reverse,matched", [
    ("receiver", False, False), ("sender", False, True),
    ("receiver", True, True), ("sender", True, False),
])
def test_gate_on_an_edge_needs_the_same_endpoint(read, reverse, matched):
    ops = _selector() + [["src", "sender", "choice"], ["scale", read, "s"]]
    if reverse:
        ops += [["rev", "edge_reverse", "scale"]]
    model = _model(_recipe(ops + [
        ["g", "mul", "src", ops[-1][0]], ["msg", "mul", "g", "window"],
        ["pool", "sum_receiver", "msg"], ["out", "add", "x", "pool"],
    ]))
    gate, = _check(model, matched)["row_gates"]
    assert gate["change_row"] == "sender"
    assert gate["zero_rows"] == (["sender"] if matched else ["receiver"])


def test_gating_before_gather_protects_every_later_receiver():
    model = _model(_recipe(_selector() + [
        ["g", "mul", "choice", "s"], ["src", "sender", "g"], ["msg", "mul", "src", "window"],
        ["pool", "sum_receiver", "msg"], ["out", "add", "x", "pool"],
    ]))
    _check(model, True)


def test_shared_selection_used_at_both_endpoints_keeps_both_paths():
    model = _model(_recipe(_selector() + [
        ["left", "sender", "choice"], ["right", "receiver", "choice"],
        ["mix", "add", "left", "right"], ["msg", "mul", "mix", "window"],
        ["pool", "sum_receiver", "msg"], ["g", "mul", "pool", "s"], ["out", "add", "x", "g"],
    ]))
    branch = _check(model, False)
    assert {gate["credit"] for gate in branch["row_gates"]} == {0, 2}


@pytest.mark.parametrize("endpoint", ["sender", "receiver"])
def test_switching_row_survives_state_bindings(endpoint):
    spec = _recipe([], state={"mass": dict(domain="node", irrep="0e", width=1)},
                   schedule=["decide", "exchange"])
    spec["blocks"]["decide"] = dict(ops=_selector(), returns={"x": "choice", "mass": "s"})
    spec["blocks"]["exchange"] = dict(ops=[
        ["src", endpoint, "x"], ["msg", "mul", "src", "window"], ["pool", "sum_receiver", "msg"],
        ["g", "mul", "pool", "mass"],
    ], returns={"x": "g", "mass": "mass"})
    _check(_model(spec), endpoint == "receiver")


def test_unreviewed_correspondence_cannot_claim_same_row_from_shape():
    model = _model(_recipe(_selector() + [
        ["mixed", "graph_softmax", "choice"], ["g", "mul", "s", "mixed"], ["out", "add", "x", "g"],
    ]))
    result = explain_continuity(model)
    assert result["status"] == "unknown"
    assert any(r["reason"] == "unproved_row_mapping" for r in result["checks"])


@pytest.mark.parametrize("read", ["receiver", "sender"])
def test_attention_retains_only_the_common_receiver_of_a_segment(read):
    model = _model(_recipe(_selector() + [
        ["score", read, "choice"],
        ["alpha", "attention", "score", "window", dict(normalization="softmax", eps=0., null_mass=1.)],
        ["pool", "sum_receiver", "alpha"], ["g", "mul", "s", "pool"], ["out", "add", "x", "g"],
    ]))
    _check(model, read == "receiver")


def test_initial_node_term_is_not_part_of_the_edge_reduction():
    model = _model(_recipe(_selector() + [
        ["src", "sender", "x"], ["msg", "mul", "src", "window"],
        ["pool", "index_add_receiver", "msg", "choice"],
        ["g", "mul", "pool", "s"], ["out", "add", "x", "g"],
    ]))
    _check(model, True)
